"""Agent 08 — On-Demand Executive Report Generator service.

Reads strictly from an already-persisted evaluation in SQLite (plus optional
Agent 07 Advisor session data passed in the request body). Never reruns
Agents 01-07, never initiates Tavily searches, enforces strict canonical
citation guardrails, and includes a deterministic local fallback.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import urlparse

from app.agents.report_generator.prompts import REPORT_GENERATOR_SYSTEM_PROMPT
from app.agents.report_generator.schemas import (
    ExecutiveReportResponse,
    ExecutiveReportSection,
    ReportEvidenceSource,
    ReportKeyMetric,
    ReportVerdict,
    _LLMExecutiveReportOutput,
)
from app.pipeline.store import RunStore
from app.providers.llm_router import LLMFallbackService

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s<>()\"'\]]+", re.IGNORECASE)
_HASH_REF_RE = re.compile(r"\s*\((?:csrc|esrc|src|ev|clm)_[a-zA-Z0-9_-]+\)\s*", re.IGNORECASE)
_MARKDOWN_RE = re.compile(r"[*_`~]+")

ORDERED_SECTION_SPECS: tuple[tuple[str, str, str], ...] = (
    ("concept_problem", "01", "Concept & Problem"),
    ("market_opportunity", "02", "Market Opportunity & TAM/SAM/SOM"),
    ("competitive_landscape", "03", "Competitive Landscape"),
    ("swot_analysis", "04", "SWOT Analysis"),
    ("risk_register", "05", "Risk Register"),
    ("mvp_roadmap", "06", "MVP Roadmap"),
    ("go_to_market", "07", "Go-To-Market Strategy"),
    ("advisor_verdict_plan", "08", "Advisor Verdict & 4-Week Plan"),
    ("limitations_assumptions", "09", "Key Limitations & Assumptions"),
)


def _safe_str(value: Any, limit: int = 0) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = _HASH_REF_RE.sub(" ", value)
    cleaned = _MARKDOWN_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if limit > 0 and len(cleaned) > limit:
        return f"{cleaned[: limit - 1].rstrip()}…"
    return cleaned


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _extract_domain(url: str | None) -> str | None:
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return None
        host = parsed.netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except ValueError:
        return None


def _valid_http_url(url: Any) -> str | None:
    if not isinstance(url, str) or not url.strip():
        return None
    cleaned = url.strip()
    try:
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return None
        return cleaned
    except ValueError:
        return None


def _strip_unverified_urls(text: str, allowed_urls: frozenset[str]) -> str:
    if not text:
        return ""

    def _replace(match: re.Match[str]) -> str:
        raw_url = match.group(0).rstrip(".,;:)")
        if raw_url in allowed_urls:
            return match.group(0)
        return "[unverified link removed]"

    return _URL_RE.sub(_replace, text).strip()


def _extract_canonical_sources(
    evaluation_payload: dict[str, Any],
) -> tuple[list[ReportEvidenceSource], dict[str, ReportEvidenceSource], frozenset[str]]:
    """Extract verified canonical sources strictly from the saved Evidence Library."""
    ec = evaluation_payload.get("evidence_and_confidence") or {}
    raw_sources = _safe_list(ec.get("canonical_sources"))
    sources: list[ReportEvidenceSource] = []
    by_id: dict[str, ReportEvidenceSource] = {}
    seen_urls: set[str] = set()

    for raw in raw_sources:
        if not isinstance(raw, dict):
            continue
        sid = _safe_str(raw.get("canonical_source_id") or raw.get("source_id"))
        if not sid or sid in by_id:
            continue
        url = _valid_http_url(raw.get("url"))
        if url:
            norm_url = url.rstrip("/").lower()
            if norm_url in seen_urls:
                continue
            seen_urls.add(norm_url)
        domain = _extract_domain(url)
        title = (
            _safe_str(raw.get("title"), 260)
            or _safe_str(raw.get("publisher"), 200)
            or domain
            or "Verified Source"
        )
        reliability = _safe_str(raw.get("reliability"), 64) or None
        item = ReportEvidenceSource(
            source_id=sid,
            title=title,
            url=url,
            domain=domain,
            reliability=reliability,
        )
        sources.append(item)
        by_id[sid] = item

    allowed_urls = frozenset(s.url for s in sources if s.url)
    return sources, by_id, allowed_urls


def _format_market_estimate(estimate: Any, fallback_currency: str) -> str:
    if not isinstance(estimate, dict):
        return "Unavailable"
    val = estimate.get("value")
    if not isinstance(val, (int, float)):
        return "Unavailable"
    curr = _safe_str(estimate.get("currency") or fallback_currency).upper()
    unit = _safe_str(estimate.get("unit"))
    val_str = f"{val:,.2f}".rstrip("0").rstrip(".")
    parts = [p for p in (curr, val_str, unit if unit.upper() != curr else "") if p]
    return " ".join(parts) or "Unavailable"


def _extract_advisor_verdict(advisor_session: dict[str, Any] | None) -> ReportVerdict | None:
    if not isinstance(advisor_session, dict):
        return None
    init = advisor_session.get("initial_assessment")
    raw = (
        init.get("verdict")
        if isinstance(init, dict)
        else advisor_session.get("verdict")
    )
    if isinstance(raw, str):
        upper = raw.strip().upper()
        if upper in {"GO", "VALIDATE", "PIVOT"}:
            return upper  # type: ignore[return-value]
    return None


def _build_compact_prompt_digest(
    evaluation_id: str,
    payload: dict[str, Any],
    advisor_session: dict[str, Any] | None,
    sources: list[ReportEvidenceSource],
) -> dict[str, Any]:
    """Build a bounded, token-efficient JSON digest for Agent 08 LLM synthesis."""
    meta = payload.get("metadata") or {}
    exec_sum = payload.get("executive_summary") or {}
    idea = payload.get("idea_research") or {}
    brief = idea.get("interpreted_idea") or {}
    market = payload.get("market_assessment") or {}
    comp = payload.get("competitive_assessment") or {}
    swot = payload.get("swot_risk_assessment") or {}
    mvp = payload.get("mvp_recommendation") or {}
    gtm = payload.get("gtm_strategy") or {}

    currency = _safe_str(market.get("market_size_currency")) or "USD"

    def _titles(items: Any, limit: int = 4) -> list[str]:
        out: list[str] = []
        for entry in _safe_list(items)[:limit]:
            if isinstance(entry, dict):
                txt = _safe_str(entry.get("title") or entry.get("statement"), 180)
                if txt:
                    out.append(txt)
            elif isinstance(entry, str) and entry.strip():
                out.append(_safe_str(entry, 180))
        return out

    all_risks: list[dict[str, Any]] = []
    for r in _safe_list(swot.get("prioritized_risks"))[:6]:
        if isinstance(r, dict):
            all_risks.append(
                {
                    "title": _safe_str(r.get("title"), 140),
                    "severity": r.get("severity"),
                    "likelihood": r.get("likelihood"),
                    "basis": _safe_str(r.get("prioritization_basis"), 160),
                }
            )
    if not all_risks:
        for rk in (
            "technical_risks",
            "market_risks",
            "financial_risks",
            "operational_risks",
            "regulatory_risks",
        ):
            for r in _safe_list(swot.get(rk))[:2]:
                if isinstance(r, dict):
                    all_risks.append(
                        {
                            "title": _safe_str(r.get("title"), 140),
                            "severity": r.get("severity"),
                            "likelihood": r.get("likelihood"),
                        }
                    )

    advisor_digest: dict[str, Any] | None = None
    if isinstance(advisor_session, dict):
        init = advisor_session.get("initial_assessment")
        if isinstance(init, dict):
            advisor_digest = {
                "verdict": init.get("verdict"),
                "summary": _safe_str(init.get("summary"), 500),
                "top_risks": _safe_list(init.get("top_risks"))[:3],
                "recommended_mvp_focus": _safe_str(init.get("recommended_mvp_focus"), 350),
                "action_plan": _safe_list(init.get("action_plan"))[:4],
                "confidence": init.get("confidence"),
            }
        elif advisor_session.get("verdict") or advisor_session.get("summary"):
            advisor_digest = {
                "verdict": advisor_session.get("verdict"),
                "summary": _safe_str(advisor_session.get("summary"), 500),
                "top_risks": _safe_list(advisor_session.get("top_risks"))[:3],
                "recommended_mvp_focus": _safe_str(
                    advisor_session.get("recommended_mvp_focus"), 350
                ),
                "action_plan": _safe_list(advisor_session.get("action_plan"))[:4],
            }

    return {
        "evaluation_id": evaluation_id,
        "completeness": meta.get("completeness"),
        "overall_status": meta.get("overall_workflow_status"),
        "executive_summary": {
            "startup_proposal": _safe_str(exec_sum.get("startup_proposal"), 350),
            "main_customer_problem": _safe_str(exec_sum.get("main_customer_problem"), 300),
            "market_opportunity": _safe_str(exec_sum.get("market_opportunity"), 300),
            "competitive_context": _safe_str(exec_sum.get("competitive_context"), 300),
            "strategic_direction": _safe_str(exec_sum.get("strategic_direction"), 300),
            "key_uncertainties": _titles(exec_sum.get("key_uncertainties"), 5),
        },
        "concept_brief": {
            "industry": _safe_str(brief.get("industry"), 120),
            "geography": _safe_str(brief.get("target_geography"), 160),
            "business_model": _safe_str(brief.get("business_model"), 120),
            "problem": _safe_str(brief.get("problem"), 300),
            "solution": _safe_str(brief.get("solution"), 300),
            "target_customers": _titles(brief.get("target_customers"), 5),
            "assumptions": _titles(brief.get("assumptions"), 5),
            "missing_information": _titles(brief.get("missing_information"), 5),
        },
        "market_opportunity": {
            "currency": currency,
            "tam": _format_market_estimate(market.get("tam"), currency),
            "sam": _format_market_estimate(market.get("sam"), currency),
            "som": _format_market_estimate(market.get("som"), currency),
            "tam_geography": _safe_str((market.get("tam") or {}).get("geography"), 100),
            "tam_year": (market.get("tam") or {}).get("year"),
            "limitations": _titles(market.get("assumptions_and_limitations"), 4),
        },
        "competitive_landscape": {
            "summary": _safe_str(comp.get("competitive_positioning_summary"), 350),
            "verified_competitors": [
                {
                    "name": _safe_str(c.get("name"), 100),
                    "type": c.get("classification") or c.get("competitor_type"),
                    "description": _safe_str(c.get("description"), 180),
                }
                for c in _safe_list(comp.get("competitors"))[:6]
                if isinstance(c, dict)
            ],
            "unverified_alternatives": [
                _safe_str(a.get("name"), 100)
                for a in _safe_list(comp.get("candidate_alternatives"))[:6]
                if isinstance(a, dict) and a.get("name")
            ],
        },
        "swot_and_risks": {
            "strengths": _titles(swot.get("strengths"), 4),
            "weaknesses": _titles(swot.get("weaknesses"), 4),
            "opportunities": _titles(swot.get("opportunities"), 4),
            "threats": _titles(swot.get("threats"), 4),
            "top_risks": all_risks[:6],
        },
        "mvp_roadmap": {
            "objective": _safe_str((mvp.get("mvp_scope") or {}).get("mvp_objective"), 300),
            "summary": _safe_str(mvp.get("summary"), 300),
            "features": [
                {
                    "name": _safe_str(f.get("name"), 120),
                    "priority": f.get("priority"),
                    "rationale": _safe_str(f.get("rationale"), 140),
                }
                for f in _safe_list(mvp.get("core_features"))[:8]
                if isinstance(f, dict)
            ],
        },
        "go_to_market": {
            "initial_market": _safe_str(
                (gtm.get("market_entry_strategy") or {}).get("recommended_initial_market"), 220
            ),
            "launch_geography": _safe_str(
                (gtm.get("market_entry_strategy") or {}).get("launch_geography"), 120
            ),
            "value_proposition": _safe_str(
                (gtm.get("positioning_messaging") or {}).get("core_value_proposition"), 240
            ),
            "channels": [
                _safe_str(c.get("channel"), 120)
                for c in _safe_list(gtm.get("acquisition_channels"))[:5]
                if isinstance(c, dict)
            ],
            "pricing": [
                _safe_str(
                    f"{p.get('revenue_model') or ''} / {p.get('pricing_model') or ''}: "
                    f"{p.get('price_point_hypothesis') or ''}",
                    160,
                )
                for p in _safe_list(gtm.get("pricing_monetization"))[:3]
                if isinstance(p, dict)
            ],
        },
        "advisor_session": advisor_digest,
        "evidence_library": [
            {"source_id": s.source_id, "title": s.title, "domain": s.domain}
            for s in sources[:20]
        ],
    }


def build_deterministic_report_fallback(
    evaluation_id: str,
    payload: dict[str, Any],
    *,
    advisor_session: dict[str, Any] | None = None,
    provider: str = "deterministic_fallback",
    model: str = "local-report-fallback-v1",
) -> ExecutiveReportResponse:
    """Assemble a clean 9-section ExecutiveReportResponse directly from saved JSON."""
    sources, _, allowed_urls = _extract_canonical_sources(payload)
    digest = _build_compact_prompt_digest(evaluation_id, payload, advisor_session, sources)
    cb = digest["concept_brief"]
    mo = digest["market_opportunity"]
    cl = digest["competitive_landscape"]
    sr = digest["swot_and_risks"]
    mv = digest["mvp_roadmap"]
    gt = digest["go_to_market"]
    adv = digest["advisor_session"]
    ex = digest["executive_summary"]

    title = cb["solution"] or ex["startup_proposal"] or "Startup Opportunity Evaluation Report"
    if len(title) > 140:
        title = f"{title[:137].rstrip()}…"
    subtitle_parts = [
        cb["industry"] or None,
        cb["geography"] or None,
        f"Completeness: {digest['completeness']}" if digest["completeness"] else None,
    ]
    subtitle = " · ".join(p for p in subtitle_parts if p) or "Evidence-grounded startup evaluation"
    verdict = _extract_advisor_verdict(advisor_session)

    exec_summary_text = " ".join(
        p
        for p in (
            ex["startup_proposal"],
            ex["market_opportunity"],
            ex["strategic_direction"],
        )
        if p
    ) or "Consolidated evaluation synthesized from persisted PitchCheck research and strategy."

    default_sids = [s.source_id for s in sources[:5]]

    # 1. Concept & Problem
    s1 = ExecutiveReportSection(
        key="concept_problem",
        number="01",
        title="Concept & Problem",
        summary=cb["problem"] or ex["main_customer_problem"] or "Problem framing from evaluation.",
        bullets=[
            b
            for b in [
                f"Proposed solution: {cb['solution']}" if cb["solution"] else "",
                (
                    f"Target segments: {', '.join(cb['target_customers'])}"
                    if cb["target_customers"]
                    else ""
                ),
            ]
            if b
        ],
        metrics=[
            ReportKeyMetric(label="Industry", value=cb["industry"] or "Not specified"),
            ReportKeyMetric(label="Geography", value=cb["geography"] or "Not specified"),
            ReportKeyMetric(label="Business Model", value=cb["business_model"] or "Not specified"),
        ],
        supporting_source_ids=default_sids[:3],
    )

    # 2. Market Opportunity & TAM/SAM/SOM
    s2 = ExecutiveReportSection(
        key="market_opportunity",
        number="02",
        title="Market Opportunity & TAM/SAM/SOM",
        summary=(
            ex["market_opportunity"]
            or f"TAM baseline: {mo['tam']}. SAM: {mo['sam']}. SOM: {mo['som']}."
        ),
        bullets=mo["limitations"] or ["Sizing figures reflect retrieved public market sources."],
        metrics=[
            ReportKeyMetric(label="TAM", value=mo["tam"]),
            ReportKeyMetric(label="SAM", value=mo["sam"]),
            ReportKeyMetric(label="SOM", value=mo["som"]),
            ReportKeyMetric(label="Currency", value=mo["currency"]),
        ],
        supporting_source_ids=default_sids[:4],
    )

    # 3. Competitive Landscape
    comp_bullets = [
        f"{c['name']} ({c['type'] or 'competitor'}): {c['description'] or 'Verified profile'}"
        for c in cl["verified_competitors"]
    ]
    if cl["unverified_alternatives"]:
        comp_bullets.append(
            "Unverified alternatives noted: " + ", ".join(cl["unverified_alternatives"])
        )
    s3 = ExecutiveReportSection(
        key="competitive_landscape",
        number="03",
        title="Competitive Landscape",
        summary=(
            cl["summary"]
            or ex["competitive_context"]
            or "Competitive positioning derived from retrieved market sources."
        ),
        bullets=comp_bullets or ["No verified competitor profiles met full offering attribution."],
        metrics=[
            ReportKeyMetric(
                label="Verified Competitors", value=str(len(cl["verified_competitors"]))
            ),
            ReportKeyMetric(
                label="Unverified Leads", value=str(len(cl["unverified_alternatives"]))
            ),
        ],
        supporting_source_ids=default_sids[:3],
    )

    # 4. SWOT Analysis
    swot_bullets: list[str] = []
    if sr["strengths"]:
        swot_bullets.append("Strengths: " + "; ".join(sr["strengths"][:3]))
    if sr["weaknesses"]:
        swot_bullets.append("Weaknesses: " + "; ".join(sr["weaknesses"][:3]))
    if sr["opportunities"]:
        swot_bullets.append("Opportunities: " + "; ".join(sr["opportunities"][:3]))
    if sr["threats"]:
        swot_bullets.append("Threats: " + "; ".join(sr["threats"][:3]))
    s4 = ExecutiveReportSection(
        key="swot_analysis",
        number="04",
        title="SWOT Analysis",
        summary="Structured four-quadrant SWOT synthesis grounded in consolidated Phase 1 research.",
        bullets=swot_bullets or ["SWOT findings were limited by available research evidence."],
        metrics=[
            ReportKeyMetric(label="Strengths", value=str(len(sr["strengths"]))),
            ReportKeyMetric(label="Weaknesses", value=str(len(sr["weaknesses"]))),
            ReportKeyMetric(label="Opportunities", value=str(len(sr["opportunities"]))),
            ReportKeyMetric(label="Threats", value=str(len(sr["threats"]))),
        ],
    )

    # 5. Risk Register
    risk_bullets = [
        f"{r['title']} (Severity: {r.get('severity') or 'unspecified'}, "
        f"Likelihood: {r.get('likelihood') or 'unspecified'})"
        for r in sr["top_risks"]
        if r.get("title")
    ]
    s5 = ExecutiveReportSection(
        key="risk_register",
        number="05",
        title="Risk Register",
        summary=(
            f"Identified {len(risk_bullets)} prioritized strategic and operational risk(s)."
            if risk_bullets
            else "No structured risk register entries were populated for this evaluation."
        ),
        bullets=risk_bullets,
    )

    # 6. MVP Roadmap
    mvp_bullets = [
        f"[{f.get('priority') or 'core'}] {f['name']}"
        + (f" — {f['rationale']}" if f.get("rationale") else "")
        for f in mv["features"]
        if f.get("name")
    ]
    s6 = ExecutiveReportSection(
        key="mvp_roadmap",
        number="06",
        title="MVP Roadmap",
        summary=mv["objective"] or mv["summary"] or "Recommended initial MVP scope and priorities.",
        bullets=mvp_bullets or ["Define a focused single-workflow pilot before scaling."],
    )

    # 7. Go-To-Market Strategy
    gtm_bullets: list[str] = []
    if gt["channels"]:
        gtm_bullets.append("Primary channels: " + ", ".join(gt["channels"]))
    if gt["pricing"]:
        gtm_bullets.append("Pricing hypotheses: " + "; ".join(gt["pricing"]))
    s7 = ExecutiveReportSection(
        key="go_to_market",
        number="07",
        title="Go-To-Market Strategy",
        summary=(
            gt["value_proposition"]
            or gt["initial_market"]
            or "Initial market-entry and acquisition direction."
        ),
        bullets=gtm_bullets or ["Start with founder-led pilot acquisition in the target region."],
        metrics=[
            ReportKeyMetric(
                label="Launch Geography", value=gt["launch_geography"] or cb["geography"] or "N/A"
            ),
        ],
    )

    # 8. Advisor Verdict & 4-Week Plan
    if adv:
        adv_bullets = [
            f"{wk.get('week', 'Week')}: {wk.get('focus', '')} — "
            + "; ".join(_safe_list(wk.get("actions"))[:2])
            for wk in _safe_list(adv.get("action_plan"))
            if isinstance(wk, dict)
        ]
        adv_summary = adv.get("summary") or "AI Startup Advisor assessment included."
    else:
        adv_bullets = []
        adv_summary = "No AI Advisor session was recorded for this run."
    s8 = ExecutiveReportSection(
        key="advisor_verdict_plan",
        number="08",
        title="Advisor Verdict & 4-Week Plan",
        summary=adv_summary,
        bullets=adv_bullets,
        metrics=([ReportKeyMetric(label="Verdict", value=verdict)] if verdict else []),
    )

    # 9. Key Limitations & Assumptions
    lim_bullets = list(
        dict.fromkeys(
            cb["assumptions"][:4] + cb["missing_information"][:3] + ex["key_uncertainties"][:3]
        )
    )
    s9 = ExecutiveReportSection(
        key="limitations_assumptions",
        number="09",
        title="Key Limitations & Assumptions",
        summary=(
            "Key unverified assumptions, information gaps, and evidence boundaries that should "
            "be validated directly with target customers."
        ),
        bullets=lim_bullets or ["Independently verify market and pricing assumptions in pilots."],
    )

    sections = [s1, s2, s3, s4, s5, s6, s7, s8, s9]
    for sec in sections:
        sec.summary = _strip_unverified_urls(sec.summary, allowed_urls)
        sec.bullets = [_strip_unverified_urls(b, allowed_urls) for b in sec.bullets]

    return ExecutiveReportResponse(
        evaluation_id=evaluation_id,
        generated_at=datetime.now(UTC).isoformat(),
        report_status="fallback",
        provider=provider,
        model=model,
        title=_strip_unverified_urls(title, allowed_urls),
        subtitle=_strip_unverified_urls(subtitle, allowed_urls),
        verdict=verdict,
        executive_summary=_strip_unverified_urls(exec_summary_text, allowed_urls),
        sections=sections,
        evidence_sources=sources,
    )


def load_evaluation_payload(
    run_store: RunStore,
    evaluation_id: str,
) -> dict[str, Any] | None:
    """Load a persisted completed evaluation dict from SQLite without rerunning agents."""
    cleaned = _safe_str(evaluation_id)
    if not cleaned or not hasattr(run_store, "get_evaluation"):
        return None
    record = run_store.get_evaluation(cleaned)
    if not isinstance(record, dict):
        return None
    payload = record.get("payload")
    return payload if isinstance(payload, dict) else record


class ReportGeneratorService:
    """Agent 08 service reusing PitchCheck's shared Gemini/Groq LLMFallbackService."""

    def __init__(
        self,
        *,
        mode: Literal["demo", "live"] = "demo",
        llm_service: LLMFallbackService | None = None,
        timeout_seconds: float = 35.0,
    ) -> None:
        self._mode = mode
        self._llm_service = llm_service
        self._timeout_seconds = timeout_seconds

    async def generate_report(
        self,
        evaluation_id: str,
        evaluation_payload: dict[str, Any],
        *,
        advisor_session: dict[str, Any] | None = None,
    ) -> ExecutiveReportResponse:
        if self._mode == "demo" or self._llm_service is None:
            return build_deterministic_report_fallback(
                evaluation_id,
                evaluation_payload,
                advisor_session=advisor_session,
                provider="demo" if self._mode == "demo" else "deterministic_fallback",
            )

        sources, sources_by_id, allowed_urls = _extract_canonical_sources(evaluation_payload)
        digest = _build_compact_prompt_digest(
            evaluation_id, evaluation_payload, advisor_session, sources
        )
        serialized = json.dumps(digest, ensure_ascii=False, separators=(",", ":"))
        user_prompt = (
            "Generate the 9-section Executive Report JSON from this persisted PitchCheck "
            "evaluation:\n\n"
            "<<<PERSISTED_EVALUATION_START>>>\n"
            f"{serialized}\n"
            "<<<PERSISTED_EVALUATION_END>>>"
        )

        try:
            async with asyncio.timeout(self._timeout_seconds):
                gen_result = await self._llm_service.agenerate_structured(
                    prompt=user_prompt,
                    system_instruction=REPORT_GENERATOR_SYSTEM_PROMPT,
                    response_schema=_LLMExecutiveReportOutput,
                    temperature=0.2,
                    allow_repair=True,
                    allow_partial_recovery=False,
                    operation="report_generator",
                )
            data: _LLMExecutiveReportOutput = gen_result.data
            meta = gen_result.metadata

            # Map LLM sections onto the 9 canonical ordered slots with strict source filtering
            by_key = {sec.key: sec for sec in data.sections}
            ordered_sections: list[ExecutiveReportSection] = []
            for idx, (sec_key, sec_num, default_title) in enumerate(ORDERED_SECTION_SPECS):
                raw_sec = by_key.get(sec_key) or (
                    data.sections[idx] if idx < len(data.sections) else None
                )
                if raw_sec is None:
                    continue
                valid_sids = [
                    sid.strip()
                    for sid in raw_sec.supporting_source_ids
                    if isinstance(sid, str) and sid.strip() in sources_by_id
                ]
                ordered_sections.append(
                    ExecutiveReportSection(
                        key=sec_key,
                        number=sec_num,
                        title=_safe_str(raw_sec.title, 160) or default_title,
                        summary=_strip_unverified_urls(
                            _safe_str(raw_sec.summary, 2400), allowed_urls
                        ),
                        bullets=[
                            _strip_unverified_urls(_safe_str(b, 400), allowed_urls)
                            for b in raw_sec.bullets
                            if _safe_str(b)
                        ],
                        metrics=raw_sec.metrics[:6],
                        supporting_source_ids=list(dict.fromkeys(valid_sids)),
                    )
                )

            # Enforce verdict integrity: only allow verdict when Advisor session was supplied
            advisor_verdict = _extract_advisor_verdict(advisor_session)
            final_verdict: ReportVerdict | None = (
                data.verdict if advisor_verdict is not None else None
            )

            return ExecutiveReportResponse(
                evaluation_id=evaluation_id,
                generated_at=datetime.now(UTC).isoformat(),
                report_status="completed",
                provider=meta.provider,
                model=meta.model,
                title=_strip_unverified_urls(_safe_str(data.title, 240), allowed_urls),
                subtitle=_strip_unverified_urls(_safe_str(data.subtitle, 400), allowed_urls),
                verdict=final_verdict,
                executive_summary=_strip_unverified_urls(
                    _safe_str(data.executive_summary, 3000), allowed_urls
                ),
                sections=ordered_sections,
                evidence_sources=sources,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "ReportGeneratorService.generate_report failed (%s); using deterministic fallback.",
                type(exc).__name__,
            )
            return build_deterministic_report_fallback(
                evaluation_id,
                evaluation_payload,
                advisor_session=advisor_session,
            )
