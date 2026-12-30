"""Agent 07 — Startup Advisor evaluation-context builder (read-only over persisted evaluations).

Loads a completed FinalEvaluationResponse payload from persistence by `evaluation_id`,
extracts canonical Evidence Library sources and compact structured summaries from
Agents 01–06 + Composer without ever rerunning any agent, initiating Tavily searches,
or fabricating missing data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.pipeline.store import RunStore


@dataclass(frozen=True)
class AdvisorCanonicalSource:
    """Verified canonical source entry from the evaluation's Evidence Library."""

    source_id: str
    title: str
    url: str | None
    domain: str | None = None
    publisher: str | None = None
    published_date: str | None = None
    reliability: str | None = None
    snippet: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "title": self.title,
            "url": self.url,
            "domain": self.domain,
            "publisher": self.publisher,
            "published_date": self.published_date,
            "reliability": self.reliability,
        }


@dataclass(frozen=True)
class AdvisorEvaluationContext:
    """Compact, evidence-grounded snapshot of one persisted evaluation for Agent 07."""

    evaluation_id: str
    run_id: str
    idea: str
    target_geography: str
    target_customer: str
    overall_status: str
    completeness: str
    executive_summary: str
    market_snapshot: dict[str, Any]
    competitor_snapshot: dict[str, Any]
    swot_snapshot: dict[str, Any]
    mvp_snapshot: dict[str, Any]
    gtm_snapshot: dict[str, Any]
    pricing_snapshot: dict[str, Any]
    uncertainties_and_gaps: list[str]
    evidence_sources: list[AdvisorCanonicalSource] = field(default_factory=list)
    sources_by_id: dict[str, AdvisorCanonicalSource] = field(default_factory=dict)
    allowed_urls: frozenset[str] = frozenset()

    def to_prompt_dict(self) -> dict[str, Any]:
        """Return a bounded, JSON-serializable prompt context for Gemini/Groq."""
        return {
            "evaluation_id": self.evaluation_id,
            "startup": {
                "idea": self.idea[:800],
                "target_geography": self.target_geography,
                "target_customer": self.target_customer,
            },
            "evaluation_status": {
                "overall_status": self.overall_status,
                "completeness": self.completeness,
            },
            "executive_summary": self.executive_summary[:800],
            "market": self.market_snapshot,
            "competitors": self.competitor_snapshot,
            "swot_and_risks": self.swot_snapshot,
            "mvp": self.mvp_snapshot,
            "gtm": self.gtm_snapshot,
            "pricing": self.pricing_snapshot,
            "uncertainties_and_gaps": self.uncertainties_and_gaps[:10],
            "evidence_library": [
                {
                    "source_id": src.source_id,
                    "title": src.title[:160],
                    "domain": src.domain,
                    "reliability": src.reliability,
                    "snippet": (src.snippet or "")[:180],
                }
                for src in self.evidence_sources[:18]
            ],
        }


def _safe_str(val: object, default: str = "") -> str:
    if isinstance(val, str):
        cleaned = val.strip()
        return cleaned if cleaned else default
    return default


def _safe_list(val: object) -> list[Any]:
    return list(val) if isinstance(val, list) else []


def _dedupe_strs(items: list[str], limit: int = 12) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = _safe_str(item)
        if cleaned and cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            out.append(cleaned)
            if len(out) >= limit:
                break
    return out


def _extract_canonical_sources(payload: dict[str, Any]) -> list[AdvisorCanonicalSource]:
    ec = payload.get("evidence_and_confidence") or {}
    raw_sources = _safe_list(ec.get("canonical_sources"))
    sources: list[AdvisorCanonicalSource] = []
    seen: set[str] = set()
    for raw in raw_sources:
        if not isinstance(raw, dict):
            continue
        sid = _safe_str(raw.get("canonical_source_id") or raw.get("source_id"))
        if not sid or sid in seen:
            continue
        seen.add(sid)
        url = _safe_str(raw.get("url") or raw.get("canonical_url")) or None
        if url and not url.lower().startswith(("http://", "https://")):
            url = None
        domain = _safe_str(raw.get("domain")) or None
        publisher = _safe_str(raw.get("publisher")) or None
        title = _safe_str(raw.get("title")) or publisher or domain or "Verified Source"
        snippet = _safe_str(raw.get("snippet") or raw.get("content_snippet"))
        if not snippet:
            snippets = _safe_list(raw.get("snippets"))
            if snippets and isinstance(snippets[0], dict):
                snippet = _safe_str(snippets[0].get("text"))
        sources.append(
            AdvisorCanonicalSource(
                source_id=sid,
                title=title,
                url=url,
                domain=domain,
                publisher=publisher,
                published_date=_safe_str(raw.get("published_date")) or None,
                reliability=_safe_str(raw.get("reliability")) or None,
                snippet=snippet or None,
            )
        )
    return sources


def _format_sizing_tier(est: Any) -> dict[str, Any]:
    if not isinstance(est, dict):
        return {"status": "unavailable"}
    if est.get("value") is not None:
        return {
            "value": est.get("value"),
            "unit": est.get("unit"),
            "currency": est.get("currency"),
            "geography": est.get("geography"),
            "method": est.get("method"),
            "assumptions": _safe_list(est.get("assumptions"))[:2],
        }
    return {
        "status": "unavailable",
        "reason": _safe_str(est.get("unavailable_reason"), "Unavailable in saved evaluation."),
    }


def build_advisor_context(evaluation_payload: dict[str, Any]) -> AdvisorEvaluationContext:
    """Build a compact, provenance-preserving AdvisorEvaluationContext from a saved evaluation."""
    meta = evaluation_payload.get("metadata") or {}
    exec_sum = evaluation_payload.get("executive_summary") or {}
    idea_sec = evaluation_payload.get("idea_research") or {}
    market_sec = evaluation_payload.get("market_assessment") or {}
    comp_sec = evaluation_payload.get("competitive_assessment") or {}
    swot_sec = evaluation_payload.get("swot_risk_assessment") or {}
    mvp_sec = evaluation_payload.get("mvp_recommendation") or {}
    gtm_sec = evaluation_payload.get("gtm_strategy") or {}
    ec_sec = evaluation_payload.get("evidence_and_confidence") or {}

    evaluation_id = _safe_str(meta.get("evaluation_id") or meta.get("run_id"), "unknown")
    run_id = _safe_str(meta.get("run_id"), evaluation_id)
    idea = _safe_str(meta.get("idea") or idea_sec.get("normalized_idea"), "Unavailable")
    target_geo = _safe_str(meta.get("target_geography"), "Unspecified")
    target_cust = _safe_str(meta.get("target_customer"), "Unspecified")
    overall_status = _safe_str(meta.get("overall_workflow_status"), "unknown")
    completeness = _safe_str(meta.get("completeness"), "unknown")

    exec_parts = [
        _safe_str(exec_sum.get(k))
        for k in ("strategic_direction", "market_opportunity", "startup_proposal")
        if _safe_str(exec_sum.get(k))
    ]
    summary_text = (
        " ".join(exec_parts)[:800]
        if exec_parts
        else _safe_str(
            swot_sec.get("summary") or mvp_sec.get("summary"),
            "No executive summary was recorded in the persisted evaluation.",
        )
    )

    # Market snapshot
    market_snapshot: dict[str, Any] = {
        "availability": _safe_str(market_sec.get("availability"), "unavailable"),
        "tam": _format_sizing_tier(market_sec.get("tam")),
        "sam": _format_sizing_tier(market_sec.get("sam")),
        "som": _format_sizing_tier(market_sec.get("som")),
        "customer_segments": [
            _safe_str(s.get("name"))
            for s in _safe_list(market_sec.get("customer_segments"))[:5]
            if isinstance(s, dict) and _safe_str(s.get("name"))
        ],
        "pain_points": [
            _safe_str(p.get("pain_point"))
            for p in _safe_list(market_sec.get("pain_points"))[:5]
            if isinstance(p, dict) and _safe_str(p.get("pain_point"))
        ],
    }

    # Competitor snapshot
    verified_comps = [
        {
            "name": _safe_str(c.get("name")),
            "type": _safe_str(c.get("competitor_type") or c.get("classification"), "unknown"),
            "website": _safe_str(c.get("official_url") or c.get("url")) or None,
        }
        for c in _safe_list(comp_sec.get("competitors"))[:6]
        if isinstance(c, dict) and _safe_str(c.get("name"))
    ]
    potential_alts = [
        {
            "name": _safe_str(a.get("name")),
            "category": _safe_str(a.get("candidate_category"), "potential"),
            "basis": _safe_str(a.get("classification_basis"))[:140],
        }
        for a in _safe_list(comp_sec.get("candidate_alternatives"))[:6]
        if isinstance(a, dict) and _safe_str(a.get("name"))
    ]
    competitor_snapshot = {
        "availability": _safe_str(comp_sec.get("availability"), "unavailable"),
        "verified_competitors": verified_comps,
        "potential_and_adjacent": potential_alts,
        "market_gaps": [
            _safe_str(g)[:180] for g in _safe_list(comp_sec.get("market_gaps"))[:4] if _safe_str(g)
        ],
    }

    # SWOT & Risks snapshot
    def _extract_findings(key: str, limit: int = 4) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for f in _safe_list(swot_sec.get(key))[:limit]:
            if isinstance(f, dict):
                refs = f.get("evidence_refs") or {}
                items.append(
                    {
                        "title": _safe_str(f.get("title") or f.get("statement"))[:120],
                        "statement": _safe_str(f.get("statement"))[:220],
                        "epistemic_type": _safe_str(f.get("epistemic_type")),
                        "source_ids": _safe_list(refs.get("canonical_source_ids"))[:3],
                    }
                )
        return items

    prioritized_risks: list[dict[str, Any]] = []
    for r in _safe_list(swot_sec.get("prioritized_risks"))[:6]:
        if isinstance(r, dict):
            refs = r.get("evidence_refs") or {}
            prioritized_risks.append(
                {
                    "title": _safe_str(r.get("title"))[:120],
                    "category": _safe_str(r.get("category"), "market"),
                    "severity": _safe_str(r.get("severity") or r.get("priority_tier"), "unknown"),
                    "description": _safe_str(r.get("description") or r.get("statement"))[:220],
                    "source_ids": _safe_list(refs.get("canonical_source_ids"))[:3],
                }
            )
    if not prioritized_risks:
        for bucket in (
            "market_risks",
            "technical_risks",
            "financial_risks",
            "operational_risks",
            "regulatory_risks",
        ):
            for r in _safe_list(swot_sec.get(bucket))[:2]:
                if isinstance(r, dict):
                    refs = r.get("evidence_refs") or {}
                    prioritized_risks.append(
                        {
                            "title": _safe_str(r.get("title"))[:120],
                            "category": _safe_str(r.get("category"), bucket.replace("_risks", "")),
                            "severity": _safe_str(r.get("severity"), "unknown"),
                            "description": _safe_str(r.get("description"))[:220],
                            "source_ids": _safe_list(refs.get("canonical_source_ids"))[:3],
                        }
                    )

    swot_snapshot = {
        "availability": _safe_str(swot_sec.get("availability"), "unavailable"),
        "strengths": _extract_findings("strengths"),
        "weaknesses": _extract_findings("weaknesses"),
        "opportunities": _extract_findings("opportunities"),
        "threats": _extract_findings("threats"),
        "top_risks": prioritized_risks[:5],
    }

    # MVP snapshot (reads MVPRecommendationSection fields with raw_output fallback)
    mvp_scope = mvp_sec.get("mvp_scope") or {}
    raw_mvp_features = (
        _safe_list(mvp_sec.get("prioritized_features"))
        + _safe_list(mvp_sec.get("deferred_features"))
    ) or _safe_list(mvp_sec.get("core_features"))
    core_features = [
        {
            "name": _safe_str(f.get("name")),
            "priority": _safe_str(f.get("priority"), "must_have"),
            "rationale": _safe_str(f.get("rationale") or f.get("description"))[:160],
        }
        for f in raw_mvp_features[:6]
        if isinstance(f, dict) and _safe_str(f.get("name"))
    ]
    raw_mvp_experiments = (
        _safe_list(mvp_sec.get("experiments"))
        or _safe_list(mvp_sec.get("validation_experiments"))
    )
    mvp_experiments = [
        {
            "name": _safe_str(e.get("name")),
            "method": _safe_str(e.get("method"))[:160],
            "success_criteria": _safe_str(e.get("success_criteria"))[:140],
        }
        for e in raw_mvp_experiments[:4]
        if isinstance(e, dict) and _safe_str(e.get("name"))
    ]
    mvp_snapshot = {
        "availability": _safe_str(mvp_sec.get("availability"), "unavailable"),
        "objective": _safe_str(mvp_scope.get("mvp_objective") or mvp_sec.get("summary"))[:240],
        "core_features": core_features,
        "validation_experiments": mvp_experiments,
    }

    # GTM & Pricing snapshot
    channels = [
        {
            "channel": _safe_str(c.get("channel")),
            "rationale": _safe_str(c.get("rationale"))[:150],
        }
        for c in _safe_list(gtm_sec.get("acquisition_channels"))[:4]
        if isinstance(c, dict) and _safe_str(c.get("channel"))
    ]
    pricing_hyps = [
        {
            "revenue_model": _safe_str(p.get("revenue_model")),
            "pricing_model": _safe_str(p.get("pricing_model")),
            "price_point": _safe_str(p.get("price_point_hypothesis")) or "unspecified",
            "classification": _safe_str(p.get("pricing_evidence_classification")),
        }
        for p in _safe_list(gtm_sec.get("pricing_hypotheses"))[:4]
        if isinstance(p, dict)
    ]
    raw_launch_phases = (
        _safe_list(gtm_sec.get("launch_phases"))
        or _safe_list(gtm_sec.get("launch_strategy"))
    )
    launch_phases = [
        {
            "stage": _safe_str(ph.get("stage")),
            "phase": _safe_str(ph.get("phase")),
            "objective": _safe_str(ph.get("objective"))[:150],
        }
        for ph in raw_launch_phases[:4]
        if isinstance(ph, dict)
    ]
    gtm_snapshot = {
        "availability": _safe_str(gtm_sec.get("availability"), "unavailable"),
        "summary": _safe_str(gtm_sec.get("summary"))[:220],
        "channels": channels,
        "launch_phases": launch_phases,
    }

    market_pricing = market_sec.get("pricing_and_affordability") or {}
    observed_benchmarks = _dedupe_strs(
        [
            *[str(b) for b in _safe_list(gtm_sec.get("verified_pricing_benchmarks"))],
            *[str(b) for b in _safe_list(market_pricing.get("pricing_benchmarks"))],
        ],
        limit=6,
    )
    pricing_snapshot = {
        "gtm_pricing_hypotheses": pricing_hyps,
        "observed_benchmarks": observed_benchmarks,
        "monthly_prices": _safe_list(market_pricing.get("monthly_prices"))[:4],
        "annual_prices": _safe_list(market_pricing.get("annual_prices"))[:4],
    }

    # Uncertainties & gaps
    raw_gaps: list[str] = []
    for sec in (exec_sum, market_sec, comp_sec, swot_sec, mvp_sec, gtm_sec):
        for field_name in (
            "key_uncertainties",
            "assumptions_and_limitations",
            "limitations",
            "missing_information",
        ):
            for entry in _safe_list(sec.get(field_name)):
                if isinstance(entry, str):
                    raw_gaps.append(entry)
    qc = ec_sec.get("qualitative_confidence") or {}
    for lim in _safe_list(qc.get("key_limitations")):
        if isinstance(lim, str):
            raw_gaps.append(lim)

    sources = _extract_canonical_sources(evaluation_payload)
    sources_by_id = {s.source_id: s for s in sources}
    allowed_urls = frozenset(s.url for s in sources if s.url)

    return AdvisorEvaluationContext(
        evaluation_id=evaluation_id,
        run_id=run_id,
        idea=idea,
        target_geography=target_geo,
        target_customer=target_cust,
        overall_status=overall_status,
        completeness=completeness,
        executive_summary=summary_text,
        market_snapshot=market_snapshot,
        competitor_snapshot=competitor_snapshot,
        swot_snapshot=swot_snapshot,
        mvp_snapshot=mvp_snapshot,
        gtm_snapshot=gtm_snapshot,
        pricing_snapshot=pricing_snapshot,
        uncertainties_and_gaps=_dedupe_strs(raw_gaps, limit=10),
        evidence_sources=sources,
        sources_by_id=sources_by_id,
        allowed_urls=allowed_urls,
    )


def load_advisor_context(
    run_store: RunStore,
    evaluation_id: str,
) -> AdvisorEvaluationContext | None:
    """Load a persisted v2 evaluation by evaluation_id and build AdvisorEvaluationContext."""
    cleaned_id = _safe_str(evaluation_id)
    if not cleaned_id:
        return None
    payload = run_store.get_evaluation(cleaned_id)
    if payload is None:
        return None
    return build_advisor_context(payload)
