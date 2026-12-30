"""Conservative, deterministic, LLM-free cross-agent consistency and contradiction detection.

Compares structured outputs across all six agents without fabricating evidence or
upgrading normal strategic tensions into direct contradictions. When a reliable
comparison cannot be made (e.g., missing agent output or unpopulated optional
fields), records an explicit `UndeterminedComparison` entry.
"""

from __future__ import annotations

import re
from collections import Counter

from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.final_evaluation.schemas import (
    ConsistencyIssue,
    CrossAgentConsistencyAssessment,
    UndeterminedComparison,
)
from app.agents.gtm_strategy.schemas import GTMStrategyResponse
from app.agents.market_analysis.schemas import MarketAnalysisResponse, NumericMetricType
from app.agents.mvp_recommendation.schemas import MVPRecommendationResponse
from app.agents.swot_risk._phase2_schemas import SWOTRiskAnalysisResponse
from app.graph.contracts import AggregatedResearchBundle
from app.schemas.agent1 import Agent1RunResponse

_WORD_RE = re.compile(r"[a-z0-9]+")

_GENERIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "more",
        "not",
        "of",
        "on",
        "or",
        "our",
        "per",
        "that",
        "the",
        "their",
        "this",
        "to",
        "using",
        "via",
        "with",
        "will",
        "can",
        "could",
        "should",
        "would",
        "need",
        "needs",
        "new",
        "initial",
        "primary",
        "target",
        "early",
        "adopter",
        "adopters",
        "customer",
        "customers",
        "segment",
        "segments",
        "user",
        "users",
        "market",
        "markets",
        "business",
        "businesses",
        "company",
        "companies",
        "solution",
        "platform",
        "product",
        "service",
        "system",
        "tool",
        "tools",
        "app",
        "software",
        "based",
        "high",
        "low",
        "risk",
        "risks",
        "feature",
        "features",
        "data",
        "support",
        "management",
        "based",
        "model",
    }
)

_HIGH_SIGNAL_TECH_TOKENS: frozenset[str] = frozenset(
    {
        "ai",
        "api",
        "biometric",
        "blockchain",
        "camera",
        "compliance",
        "encryption",
        "erp",
        "forecasting",
        "gpu",
        "hardware",
        "hipaa",
        "integration",
        "iot",
        "kyc",
        "latency",
        "llm",
        "ml",
        "ocr",
        "offline",
        "payment",
        "payments",
        "pos",
        "privacy",
        "realtime",
        "sensor",
        "sync",
        "telehealth",
        "upi",
        "voice",
        "whatsapp",
    }
)

_REGULATORY_EXPANSION_TERMS: frozenset[str] = frozenset(
    {
        "approval",
        "approvals",
        "certified",
        "certification",
        "compliance",
        "compliant",
        "expand",
        "expansion",
        "fda",
        "gdpr",
        "hipaa",
        "kyc",
        "license",
        "licensed",
        "licensing",
        "rbi",
        "regulated",
        "regulation",
        "regulatory",
        "sebi",
        "statutory",
    }
)

_GEOGRAPHY_ALIASES: dict[str, str] = {
    "us": "united states",
    "u s": "united states",
    "usa": "united states",
    "u s a": "united states",
    "united states of america": "united states",
    "america": "united states",
    "uk": "united kingdom",
    "u k": "united kingdom",
    "britain": "united kingdom",
    "great britain": "united kingdom",
    "uae": "united arab emirates",
    "u a e": "united arab emirates",
    "eu": "european union",
    "europe": "europe",
    "india": "india",
    "in": "india",
    "global": "global",
    "worldwide": "global",
}


def _extract_tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    tokens = {tok for tok in _WORD_RE.findall(text.lower()) if len(tok) >= 2}
    return {tok for tok in tokens if tok not in _GENERIC_STOPWORDS}


def _normalize_geography(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = " ".join(_WORD_RE.findall(value.lower())).strip()
    if not cleaned:
        return None
    return _GEOGRAPHY_ALIASES.get(cleaned, cleaned)


def _geographies_compatible(gtm_geo: str, market_geo: str) -> bool:
    """Check geographic compatibility without blindly treating Global GTM as country-compatible.

    - Exact match or shared specific region tokens -> compatible.
    - Market researched globally (`market_geo == 'global'`) + country-specific GTM -> compatible
      (scoped beachhead launch within global market).
    - Country-specific market (`market_geo != 'global'`) + Global GTM (`gtm_geo == 'global'`)
      -> NOT automatically compatible (handled separately for phased-expansion check).
    """
    if gtm_geo == market_geo:
        return True
    if market_geo == "global":
        return True
    if gtm_geo == "global":
        return False
    if gtm_geo in market_geo or market_geo in gtm_geo:
        return True
    tokens_a = set(gtm_geo.split())
    tokens_b = set(market_geo.split())
    return bool(tokens_a & tokens_b)


def _canonical_ids_from_refs(obj: object) -> list[str]:
    refs = getattr(obj, "evidence_refs", None)
    if refs is None:
        return []
    return list(getattr(refs, "canonical_source_ids", []) or [])


def _dedupe_tuple(items: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def _check_market_vs_competitor(
    market: MarketAnalysisResponse | None,
    competitor: CompetitorReport | None,
    bundle: AggregatedResearchBundle | None,
    issues: list[ConsistencyIssue],
    performed: list[str],
    undetermined: list[UndeterminedComparison],
) -> None:
    category = "market_vs_competitor"
    if market is None or competitor is None:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("agent2", "agent3"),
                reason="Market Analysis and/or Competitor Analysis output is unavailable.",
            )
        )
        return

    opportunities = list(market.industry_opportunities)
    direct_competitors = [c for c in competitor.competitors if c.competitor_type == "direct"]
    if not opportunities or not direct_competitors:
        performed.append(category)
        return

    performed.append(category)
    market_tokens: set[str] = set()
    for opp in opportunities:
        market_tokens |= _extract_tokens(f"{opp.title} {opp.description}")
    for seg in market.customer_analysis.primary_segments:
        market_tokens |= _extract_tokens(f"{seg.name} {seg.description}")

    overlapping_competitors: list[str] = []
    evidence_refs: list[str] = []
    origin_map = bundle.canonical_source_id_by_origin if bundle is not None else {}

    for comp in direct_competitors:
        comp_text = " ".join([comp.name, comp.description, *comp.offerings])
        comp_tokens = _extract_tokens(comp_text)
        if comp_tokens & market_tokens:
            overlapping_competitors.append(comp.name)
            for orig_id in comp.source_ids:
                mapped = origin_map.get(f"agent3:{orig_id}")
                if mapped:
                    evidence_refs.append(mapped)

    if overlapping_competitors:
        opp_titles = [opp.title for opp in opportunities[:3]]
        for opp in opportunities:
            for orig_id in opp.source_ids:
                mapped = origin_map.get(f"agent2:{orig_id}")
                if mapped:
                    evidence_refs.append(mapped)
        issues.append(
            ConsistencyIssue(
                issue_id="CONS-MKT-COMP-01",
                category=category,
                severity="medium",
                description=(
                    f"Market Analysis identifies opportunity area(s) ({', '.join(opp_titles)}), "
                    f"while Competitor Analysis identifies established direct competitor(s) "
                    f"({', '.join(overlapping_competitors)}) with overlapping offerings or "
                    "segment focus. This represents a competitive constraint rather than an "
                    "automatic factual contradiction."
                ),
                agents_involved=("agent2", "agent3"),
                finding_references=_dedupe_tuple(
                    [f"agent2:opportunity:{t}" for t in opp_titles]
                    + [f"agent3:competitor:{c}" for c in overlapping_competitors]
                ),
                evidence_references=_dedupe_tuple(evidence_refs),
                classification="potential_conflict",
                resolution_status="informational_tension",
                uncertainty_explanation=(
                    "Presence of direct competitors does not invalidate market demand, but "
                    "differentiation and switching incentives require founder validation."
                ),
            )
        )


def _check_market_vs_gtm(
    market: MarketAnalysisResponse | None,
    gtm: GTMStrategyResponse | None,
    issues: list[ConsistencyIssue],
    performed: list[str],
    undetermined: list[UndeterminedComparison],
) -> None:
    category = "market_vs_gtm"
    if market is None or gtm is None:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("agent2", "gtm_strategy"),
                reason="Market Analysis and/or GTM Strategy output is unavailable.",
            )
        )
        return

    entry = gtm.market_entry_strategy
    gtm_geo_raw = entry.launch_geography if entry is not None else None
    gtm_geo = _normalize_geography(gtm_geo_raw)
    if gtm_geo is None:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("agent2", "gtm_strategy"),
                reason="GTM market_entry_strategy does not specify a concrete launch_geography.",
            )
        )
        return

    researched_geos_raw = list(market.market_overview.target_geography) + [
        g.geography for g in market.geographic_opportunities
    ]
    researched_geos = [
        norm for raw in researched_geos_raw if (norm := _normalize_geography(raw)) is not None
    ]
    if not researched_geos:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("agent2", "gtm_strategy"),
                reason="Market Analysis contains no normalized target geographies for comparison.",
            )
        )
        return

    performed.append(category)
    if gtm_geo == "global" and all(m_geo != "global" for m_geo in researched_geos):
        rationale_text = (
            f"{entry.market_entry_approach or ''} {entry.entry_rationale or ''}"
            if entry is not None
            else ""
        ).lower()
        phased_justified = any(
            m_geo in rationale_text for m_geo in researched_geos
        ) and any(
            cue in rationale_text
            for cue in ("phased", "expand", "expansion", "initial", "first", "beachhead")
        )
        if not phased_justified:
            issues.append(
                ConsistencyIssue(
                    issue_id="CONS-MKT-GTM-02",
                    category=category,
                    severity="medium",
                    description=(
                        f"Market Analysis was scoped to {', '.join(researched_geos_raw)}, "
                        "whereas GTM Strategy recommends a 'Global' launch without an explicit "
                        "phased expansion rationale anchored in the researched geography."
                    ),
                    agents_involved=("agent2", "gtm_strategy"),
                    finding_references=_dedupe_tuple(
                        [f"agent2:target_geography:{g}" for g in researched_geos_raw]
                        + [f"gtm_strategy:launch_geography:{gtm_geo_raw}"]
                    ),
                    evidence_references=_dedupe_tuple(_canonical_ids_from_refs(entry)),
                    classification="strategic_misalignment",
                    resolution_status="requires_founder_validation",
                    uncertainty_explanation=(
                        "Country-specific market sizing and demand evidence do not automatically "
                        "justify an immediate global launch without phased expansion criteria."
                    ),
                )
            )
        return

    if not any(_geographies_compatible(gtm_geo, m_geo) for m_geo in researched_geos):
        issues.append(
            ConsistencyIssue(
                issue_id="CONS-MKT-GTM-01",
                category=category,
                severity="high",
                description=(
                    f"Market Analysis focused on geography {', '.join(researched_geos_raw)}, "
                    f"whereas GTM Strategy recommends launching in '{gtm_geo_raw}'."
                ),
                agents_involved=("agent2", "gtm_strategy"),
                finding_references=_dedupe_tuple(
                    [f"agent2:target_geography:{g}" for g in researched_geos_raw]
                    + [f"gtm_strategy:launch_geography:{gtm_geo_raw}"]
                ),
                evidence_references=_dedupe_tuple(_canonical_ids_from_refs(entry)),
                classification="strategic_misalignment",
                resolution_status="unresolved",
                uncertainty_explanation=(
                    "Market sizing and demand signals researched for one geography may not "
                    "transfer to an unresearched launch geography."
                ),
            )
        )


def _check_swot_vs_mvp(
    swot: SWOTRiskAnalysisResponse | None,
    mvp: MVPRecommendationResponse | None,
    issues: list[ConsistencyIssue],
    performed: list[str],
    undetermined: list[UndeterminedComparison],
) -> None:
    category = "swot_vs_mvp"
    if swot is None or mvp is None:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("swot_risk", "mvp_recommendation"),
                reason="SWOT/Risk and/or MVP Recommendation output is unavailable.",
            )
        )
        return

    tech_risks = list(swot.technical_risks)
    if not tech_risks or (not mvp.core_features and not mvp.dependencies):
        performed.append(category)
        return

    performed.append(category)
    idx = 0
    for risk in tech_risks:
        risk_tokens = _extract_tokens(f"{risk.title} {risk.description}")
        if not risk_tokens:
            continue

        matched_refs: list[str] = []
        evidence_refs = _canonical_ids_from_refs(risk)

        for feat in mvp.core_features:
            if feat.priority == "deferred":
                continue
            feat_text = " ".join(
                [feat.name, feat.description, *feat.technical_or_operational_dependencies]
            )
            overlap = risk_tokens & _extract_tokens(feat_text)
            if len(overlap) >= 2 or bool(overlap & _HIGH_SIGNAL_TECH_TOKENS):
                matched_refs.append(f"mvp_recommendation:feature:{feat.feature_id}")
                evidence_refs.extend(_canonical_ids_from_refs(feat))

        for dep in mvp.dependencies:
            if dep.category not in (
                "technical_infrastructure",
                "integrations",
                "data_availability",
                "third_party_services",
            ):
                continue
            overlap = risk_tokens & _extract_tokens(f"{dep.title} {dep.statement}")
            if len(overlap) >= 2 or bool(overlap & _HIGH_SIGNAL_TECH_TOKENS):
                matched_refs.append(f"mvp_recommendation:dependency:{dep.dependency_id}")
                evidence_refs.extend(_canonical_ids_from_refs(dep))

        if matched_refs:
            idx += 1
            severity = "high" if risk.severity in ("high", "critical") else "medium"
            issues.append(
                ConsistencyIssue(
                    issue_id=f"CONS-SWOT-MVP-{idx:02d}",
                    category=category,
                    severity=severity,
                    description=(
                        f"SWOT & Risk identifies technical risk '{risk.title}' "
                        f"(severity={risk.severity}), while MVP Recommendation depends on "
                        f"related technical scope ({', '.join(matched_refs)})."
                    ),
                    agents_involved=("swot_risk", "mvp_recommendation"),
                    finding_references=_dedupe_tuple(
                        [f"swot_risk:risk:{risk.risk_id}", *matched_refs]
                    ),
                    evidence_references=_dedupe_tuple(evidence_refs),
                    classification="dependency_risk",
                    resolution_status="requires_founder_validation",
                    uncertainty_explanation=(
                        "Technical feasibility and implementation risk should be validated "
                        "before committing to dependent MVP release features."
                    ),
                )
            )


def _check_swot_vs_gtm(
    swot: SWOTRiskAnalysisResponse | None,
    gtm: GTMStrategyResponse | None,
    issues: list[ConsistencyIssue],
    performed: list[str],
    undetermined: list[UndeterminedComparison],
) -> None:
    category = "swot_vs_gtm"
    if swot is None or gtm is None:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("swot_risk", "gtm_strategy"),
                reason="SWOT/Risk and/or GTM Strategy output is unavailable.",
            )
        )
        return

    reg_risks = list(swot.regulatory_risks)
    if not reg_risks:
        performed.append(category)
        return

    performed.append(category)
    gtm_reg_refs: list[str] = []
    gtm_evidence_refs: list[str] = []

    if gtm.market_entry_strategy is not None:
        entry_tokens = _extract_tokens(
            f"{gtm.market_entry_strategy.market_entry_approach} "
            f"{gtm.market_entry_strategy.entry_rationale}"
        )
        if entry_tokens & _REGULATORY_EXPANSION_TERMS:
            gtm_reg_refs.append("gtm_strategy:market_entry_strategy")
            gtm_evidence_refs.extend(_canonical_ids_from_refs(gtm.market_entry_strategy))

    for phase in gtm.launch_strategy:
        phase_text = " ".join(
            [phase.phase, phase.objective, *phase.actions, *phase.dependencies]
        )
        if _extract_tokens(phase_text) & _REGULATORY_EXPANSION_TERMS:
            gtm_reg_refs.append(f"gtm_strategy:launch_phase:{phase.phase_id}")
            gtm_evidence_refs.extend(_canonical_ids_from_refs(phase))

    for item in gtm.risks_and_dependencies:
        if item.category == "regulatory_geographic" or (
            _extract_tokens(f"{item.title} {item.statement}") & _REGULATORY_EXPANSION_TERMS
        ):
            gtm_reg_refs.append(f"gtm_strategy:risk_dep:{item.item_id}")
            gtm_evidence_refs.extend(_canonical_ids_from_refs(item))

    if gtm_reg_refs:
        for idx, risk in enumerate(reg_risks, start=1):
            severity = "high" if risk.severity in ("high", "critical") else "medium"
            issues.append(
                ConsistencyIssue(
                    issue_id=f"CONS-SWOT-GTM-{idx:02d}",
                    category=category,
                    severity=severity,
                    description=(
                        f"SWOT & Risk flags regulatory uncertainty '{risk.title}' "
                        f"(severity={risk.severity}), while GTM Strategy references "
                        f"launch/expansion activities sensitive to regulatory clearance "
                        f"({', '.join(gtm_reg_refs)})."
                    ),
                    agents_involved=("swot_risk", "gtm_strategy"),
                    finding_references=_dedupe_tuple(
                        [f"swot_risk:risk:{risk.risk_id}", *gtm_reg_refs]
                    ),
                    evidence_references=_dedupe_tuple(
                        _canonical_ids_from_refs(risk) + gtm_evidence_refs
                    ),
                    classification="dependency_risk",
                    resolution_status="requires_founder_validation",
                    uncertainty_explanation=(
                        "Regulatory timelines, licensing requirements, and jurisdictional "
                        "approvals remain unresolved dependencies for GTM execution."
                    ),
                )
            )


def _check_mvp_vs_gtm(
    mvp: MVPRecommendationResponse | None,
    gtm: GTMStrategyResponse | None,
    issues: list[ConsistencyIssue],
    performed: list[str],
    undetermined: list[UndeterminedComparison],
) -> None:
    category = "mvp_vs_gtm"
    if mvp is None or gtm is None:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("mvp_recommendation", "gtm_strategy"),
                reason="MVP Recommendation and/or GTM Strategy output is unavailable.",
            )
        )
        return

    mvp_segment = (
        mvp.early_adopter_profile.segment_name
        if mvp.early_adopter_profile is not None
        else (
            mvp.problem_solution.target_user_segment
            if mvp.problem_solution is not None
            else None
        )
    )
    gtm_segment = (
        gtm.market_entry_strategy.initial_customer_segment
        if gtm.market_entry_strategy is not None
        else None
    )

    if not mvp_segment or not gtm_segment:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("mvp_recommendation", "gtm_strategy"),
                reason=(
                    "One or both strategic agents did not specify an explicit initial customer "
                    "segment to compare."
                ),
            )
        )
        return

    performed.append(category)
    mvp_tokens = _extract_tokens(mvp_segment)
    gtm_tokens = _extract_tokens(gtm_segment)
    if not mvp_tokens or not gtm_tokens:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("mvp_recommendation", "gtm_strategy"),
                reason="Customer segment labels were too generic to compare reliably.",
            )
        )
        return

    if not (mvp_tokens & gtm_tokens):
        evidence_refs = _canonical_ids_from_refs(
            mvp.early_adopter_profile
        ) + _canonical_ids_from_refs(gtm.market_entry_strategy)
        issues.append(
            ConsistencyIssue(
                issue_id="CONS-MVP-GTM-01",
                category=category,
                severity="high",
                description=(
                    f"MVP Recommendation targets early-adopter segment '{mvp_segment}', "
                    f"whereas GTM Strategy targets initial segment '{gtm_segment}' with no "
                    "shared segment overlap."
                ),
                agents_involved=("mvp_recommendation", "gtm_strategy"),
                finding_references=(
                    f"mvp_recommendation:target_segment:{mvp_segment}",
                    f"gtm_strategy:initial_customer_segment:{gtm_segment}",
                ),
                evidence_references=_dedupe_tuple(evidence_refs),
                classification="strategic_misalignment",
                resolution_status="unresolved",
                uncertainty_explanation=(
                    "Product scope and initial acquisition messaging must align on a single "
                    "beachhead customer segment before launch validation."
                ),
            )
        )


def _check_market_vs_pricing(
    market: MarketAnalysisResponse | None,
    gtm: GTMStrategyResponse | None,
    issues: list[ConsistencyIssue],
    performed: list[str],
    undetermined: list[UndeterminedComparison],
) -> None:
    category = "market_vs_pricing"
    if gtm is None:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("agent2", "gtm_strategy"),
                reason="GTM Strategy output is unavailable.",
            )
        )
        return

    if not gtm.pricing_hypotheses:
        performed.append(category)
        return

    performed.append(category)
    has_market_spending_evidence = False
    if market is not None:
        for ev in market.evidence:
            for fact in ev.numeric_facts:
                if fact.metric_type == NumericMetricType.SPENDING_OR_ARPU:
                    has_market_spending_evidence = True
                    break
            if has_market_spending_evidence:
                break

    unverified_ids: list[str] = []
    evidence_refs: list[str] = []
    for item in gtm.pricing_hypotheses:
        is_benchmarked = (
            item.pricing_evidence_classification
            in ("observed_market_pricing", "experimentally_validated_pricing")
            and bool(item.evidence_backed_benchmark)
            and bool(
                item.evidence_refs.canonical_source_ids or item.evidence_refs.claim_ids
            )
        )
        if not is_benchmarked:
            unverified_ids.append(item.pricing_id)
            evidence_refs.extend(_canonical_ids_from_refs(item))

    if unverified_ids:
        classification = (
            "unverified_assumption" if has_market_spending_evidence else "evidence_gap"
        )
        detail = (
            "Market Analysis includes spending/ARPU signals, but the proposed GTM pricing "
            "hypothesis lacks direct pricing-benchmark grounding."
            if has_market_spending_evidence
            else (
                "No direct customer spending or willingness-to-pay pricing benchmarks were "
                "established in Market Analysis; GTM pricing remains an unvalidated hypothesis."
            )
        )
        issues.append(
            ConsistencyIssue(
                issue_id="CONS-MKT-PRC-01",
                category=category,
                severity="medium",
                description=(
                    f"GTM pricing item(s) ({', '.join(unverified_ids)}) remain unverified "
                    f"hypotheses rather than validated pricing data. {detail}"
                ),
                agents_involved=("agent2", "gtm_strategy"),
                finding_references=_dedupe_tuple(
                    [f"gtm_strategy:pricing:{pid}" for pid in unverified_ids]
                ),
                evidence_references=_dedupe_tuple(evidence_refs),
                classification=classification,
                resolution_status="requires_founder_validation",
                uncertainty_explanation=(
                    "Customer willingness to pay and price elasticity must be tested directly "
                    "through founder pricing interviews or landing-page/pilot experiments."
                ),
            )
        )


_LOW_COMPETITION_RE = re.compile(
    r"\b(?:low\s+competition|minimal\s+competition|no\s+direct\s+competitors?|"
    r"few\s+competitors?|uncontested\s+market|minimal\s+competitive\s+pressure)\b",
    re.I,
)
_COMPETITOR_THREAT_TOKENS: frozenset[str] = frozenset(
    {
        "competitor",
        "competitors",
        "competition",
        "competitive",
        "incumbent",
        "incumbents",
        "saturated",
        "crowded",
        "switching",
        "rival",
        "rivals",
    }
)
_PRICE_MENTION_RE = re.compile(
    r"(?:(?:USD|INR|EUR|GBP)\s*\d[\d,]*(?:\.\d+)?|[\$€£₹]\s*\d[\d,]*(?:\.\d+)?)",
    re.I,
)


def _check_market_segments_vs_gtm(
    market: MarketAnalysisResponse | None,
    gtm: GTMStrategyResponse | None,
    issues: list[ConsistencyIssue],
    performed: list[str],
    undetermined: list[UndeterminedComparison],
) -> None:
    category = "market_segments_vs_gtm"
    if market is None or gtm is None:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("agent2", "gtm_strategy"),
                reason="Market Analysis and/or GTM Strategy output is unavailable.",
            )
        )
        return

    m_segments = list(market.customer_analysis.primary_segments)
    gtm_segment_raw = (
        gtm.market_entry_strategy.initial_customer_segment
        if gtm.market_entry_strategy is not None
        else None
    )
    if not m_segments or not gtm_segment_raw:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("agent2", "gtm_strategy"),
                reason=(
                    "Market primary_segments and/or GTM initial_customer_segment is unavailable."
                ),
            )
        )
        return

    market_tokens: set[str] = set()
    for seg in m_segments:
        market_tokens |= _extract_tokens(f"{seg.name} {seg.description}")
    gtm_tokens = _extract_tokens(gtm_segment_raw)
    for ch in gtm.acquisition_channels:
        gtm_tokens |= _extract_tokens(getattr(ch, "target_audience", None))

    if not market_tokens or not gtm_tokens:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("agent2", "gtm_strategy"),
                reason="Segment descriptors were too generic for reliable comparison.",
            )
        )
        return

    performed.append(category)
    if not (market_tokens & gtm_tokens):
        seg_names = [seg.name for seg in m_segments[:3]]
        issues.append(
            ConsistencyIssue(
                issue_id="CONS-MKT-GTM-SEG-01",
                category=category,
                severity="medium",
                description=(
                    f"Market Analysis identifies primary customer segment(s) "
                    f"({', '.join(seg_names)}), whereas GTM Strategy targets "
                    f"'{gtm_segment_raw}' and channel audiences with no shared segment overlap."
                ),
                agents_involved=("agent2", "gtm_strategy"),
                finding_references=_dedupe_tuple(
                    [f"agent2:segment:{name}" for name in seg_names]
                    + [f"gtm_strategy:initial_customer_segment:{gtm_segment_raw}"]
                ),
                evidence_references=_dedupe_tuple(
                    _canonical_ids_from_refs(gtm.market_entry_strategy)
                ),
                classification="strategic_misalignment",
                resolution_status="requires_founder_validation",
                uncertainty_explanation=(
                    "GTM channels and beachhead segment should align with researched customer "
                    "segments or explicitly document why a narrower sub-segment was chosen."
                ),
            )
        )


def _check_competitor_vs_swot(
    competitor: CompetitorReport | None,
    swot: SWOTRiskAnalysisResponse | None,
    issues: list[ConsistencyIssue],
    performed: list[str],
    undetermined: list[UndeterminedComparison],
) -> None:
    category = "competitor_vs_swot"
    if competitor is None or swot is None:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("agent3", "swot_risk"),
                reason="Competitor Analysis and/or SWOT & Risk output is unavailable.",
            )
        )
        return

    direct_competitors = [c for c in competitor.competitors if c.competitor_type == "direct"]
    if len(direct_competitors) < 3:
        performed.append(category)
        return

    performed.append(category)
    swot_texts = [
        f"{item.statement} {item.reasoning_basis or ''}"
        for item in (*swot.strengths, *swot.opportunities, *swot.threats)
    ] + [f"{r.title} {r.description}" for r in swot.market_risks]
    combined_swot = " ".join(swot_texts)

    claims_low_competition = _LOW_COMPETITION_RE.search(combined_swot) is not None
    threat_texts = " ".join(
        [f"{t.statement}" for t in swot.threats]
        + [f"{r.title} {r.description}" for r in swot.market_risks]
    )
    acknowledges_competition = bool(
        _extract_tokens(threat_texts) & _COMPETITOR_THREAT_TOKENS
    )

    if claims_low_competition or (
        (swot.threats or swot.market_risks) and not acknowledges_competition
    ):
        comp_names = [c.name for c in direct_competitors[:4]]
        detail = (
            "SWOT explicitly characterizes competitive pressure as low"
            if claims_low_competition
            else "SWOT threats and market risks do not explicitly reflect competitive pressure"
        )
        issues.append(
            ConsistencyIssue(
                issue_id="CONS-COMP-SWOT-01",
                category=category,
                severity="high" if claims_low_competition else "medium",
                description=(
                    f"Competitor Analysis identified {len(direct_competitors)} direct "
                    f"competitors ({', '.join(comp_names)}), while {detail}."
                ),
                agents_involved=("agent3", "swot_risk"),
                finding_references=_dedupe_tuple(
                    [f"agent3:competitor:{name}" for name in comp_names]
                    + ["swot_risk:threats_and_market_risks"]
                ),
                evidence_references=(),
                classification=(
                    "direct_contradiction" if claims_low_competition else "potential_conflict"
                ),
                resolution_status="requires_founder_validation",
                uncertainty_explanation=(
                    "Established direct competitors indicate switching friction and defensive "
                    "incumbent risk that should be reflected in threat/risk planning."
                ),
            )
        )


def _check_agent1_vs_mvp(
    idea_research: Agent1RunResponse | None,
    mvp: MVPRecommendationResponse | None,
    issues: list[ConsistencyIssue],
    performed: list[str],
    undetermined: list[UndeterminedComparison],
) -> None:
    category = "idea_research_vs_mvp"
    if idea_research is None or mvp is None:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("agent1", "mvp_recommendation"),
                reason="Agent 01 Idea Research and/or MVP Recommendation output is unavailable.",
            )
        )
        return

    ev_pkg = getattr(idea_research, "evidence_package", None)
    categories = getattr(ev_pkg, "categories", None) or []
    a1_tokens: set[str] = set()
    for cat_bundle in categories:
        items = (
            getattr(cat_bundle, "evidence_items", None)
            or getattr(cat_bundle, "items", None)
            or []
        )
        for item in items:
            a1_tokens |= _extract_tokens(getattr(item, "title", None))
            a1_tokens |= _extract_tokens(getattr(item, "content_snippet", None))

    must_have = [f for f in mvp.core_features if f.priority == "must_have"]
    if not a1_tokens or not must_have:
        performed.append(category)
        return

    performed.append(category)
    ungrounded_must_haves = [
        f.feature_id
        for f in must_have
        if not (f.evidence_refs.canonical_source_ids or f.evidence_refs.claim_ids)
        and not (_extract_tokens(f"{f.name} {f.description}") & a1_tokens)
    ]
    if ungrounded_must_haves and len(ungrounded_must_haves) == len(must_have):
        issues.append(
            ConsistencyIssue(
                issue_id="CONS-A1-MVP-01",
                category=category,
                severity="low",
                description=(
                    f"All must-have MVP features ({', '.join(ungrounded_must_haves)}) lack "
                    "evidence references and topical overlap with Agent 01's retrieved "
                    "customer/industry research; treat them as reasoned founder hypotheses."
                ),
                agents_involved=("agent1", "mvp_recommendation"),
                finding_references=_dedupe_tuple(
                    [f"mvp_recommendation:feature:{fid}" for fid in ungrounded_must_haves]
                ),
                evidence_references=(),
                classification="evidence_gap",
                resolution_status="requires_founder_validation",
                uncertainty_explanation=(
                    "Proposed MVP features may be strategically reasonable but are not yet "
                    "directly tied to retrieved customer pain-point evidence."
                ),
            )
        )


def _check_competitor_pricing_vs_gtm(
    competitor: CompetitorReport | None,
    gtm: GTMStrategyResponse | None,
    issues: list[ConsistencyIssue],
    performed: list[str],
    undetermined: list[UndeterminedComparison],
) -> None:
    category = "competitor_pricing_vs_gtm"
    if competitor is None or gtm is None:
        undetermined.append(
            UndeterminedComparison(
                category=category,
                agents_involved=("agent3", "gtm_strategy"),
                reason="Competitor Analysis and/or GTM Strategy output is unavailable.",
            )
        )
        return

    comp_price_sources: list[str] = []
    for src in competitor.sources:
        if _PRICE_MENTION_RE.search(src.text or ""):
            comp_price_sources.append(src.source_id)
    if not comp_price_sources or not gtm.pricing_hypotheses:
        performed.append(category)
        return

    performed.append(category)
    unbenchmarked_ids = [
        p.pricing_id
        for p in gtm.pricing_hypotheses
        if p.pricing_evidence_classification == "proposed_pricing_hypothesis"
        and not (p.evidence_refs.canonical_source_ids or p.evidence_refs.claim_ids)
    ]
    if unbenchmarked_ids:
        issues.append(
            ConsistencyIssue(
                issue_id="CONS-COMP-PRC-01",
                category=category,
                severity="low",
                description=(
                    f"Competitor Analysis retrieved explicit pricing mentions across "
                    f"{len(set(comp_price_sources))} source(s), while GTM pricing hypothesis "
                    f"item(s) ({', '.join(unbenchmarked_ids)}) do not reference pricing benchmarks."
                ),
                agents_involved=("agent3", "gtm_strategy"),
                finding_references=_dedupe_tuple(
                    [f"gtm_strategy:pricing:{pid}" for pid in unbenchmarked_ids]
                ),
                evidence_references=(),
                classification="unverified_assumption",
                resolution_status="requires_founder_validation",
                uncertainty_explanation=(
                    "Compare proposed pricing tiers directly against observed competitor pricing "
                    "retrieved in Competitor Analysis before launch."
                ),
            )
        )


def detect_cross_agent_consistency(
    *,
    market: MarketAnalysisResponse | None,
    competitor: CompetitorReport | None,
    swot: SWOTRiskAnalysisResponse | None,
    mvp: MVPRecommendationResponse | None,
    gtm: GTMStrategyResponse | None,
    bundle: AggregatedResearchBundle | None,
    idea_research: Agent1RunResponse | None = None,
) -> CrossAgentConsistencyAssessment:
    """Run all deterministic, conservative cross-agent comparisons."""
    issues: list[ConsistencyIssue] = []
    performed: list[str] = []
    undetermined: list[UndeterminedComparison] = []

    _check_market_vs_competitor(market, competitor, bundle, issues, performed, undetermined)
    _check_market_vs_gtm(market, gtm, issues, performed, undetermined)
    _check_market_segments_vs_gtm(market, gtm, issues, performed, undetermined)
    _check_competitor_vs_swot(competitor, swot, issues, performed, undetermined)
    _check_agent1_vs_mvp(idea_research, mvp, issues, performed, undetermined)
    _check_swot_vs_mvp(swot, mvp, issues, performed, undetermined)
    _check_swot_vs_gtm(swot, gtm, issues, performed, undetermined)
    _check_mvp_vs_gtm(mvp, gtm, issues, performed, undetermined)
    _check_market_vs_pricing(market, gtm, issues, performed, undetermined)
    _check_competitor_pricing_vs_gtm(competitor, gtm, issues, performed, undetermined)

    counts = dict(sorted(Counter(issue.classification for issue in issues).items()))

    return CrossAgentConsistencyAssessment(
        issues=issues,
        comparisons_performed=performed,
        undetermined_comparisons=undetermined,
        counts_by_classification=counts,
    )


__all__ = ["detect_cross_agent_consistency"]
