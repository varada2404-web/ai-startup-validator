"""Deterministic, LLM-free FinalEvaluationComposer combining all six agent outputs.

Consumes the actual completed two-phase `OrchestrationGraphState` and produces one
structured, provenance-preserving `FinalEvaluationResponse` without invoking agents,
recalculating market sizing, mutating recommendations, averaging confidence scales,
or fabricating missing information.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, TypeVar

from app.agents.competitor_analysis.schemas import CompetitorReport, CompetitorSearchStatus
from app.agents.final_evaluation.consistency import detect_cross_agent_consistency
from app.agents.final_evaluation.provenance import (
    audit_strategic_references,
    build_evidence_confidence_assessment,
    canonical_sources_for_phase1_agent,
)
from app.agents.final_evaluation.schemas import (
    AgentExecutionRecord,
    AgentLLMDiagnostics,
    AgentResearchDiagnostics,
    CompetitiveAssessment,
    ComposerError,
    ComposerExecutionStatus,
    EvaluationCompleteness,
    EvaluationMetadata,
    ExecutionLimitationReport,
    ExecutiveSummary,
    FinalEvaluationResponse,
    GTMStrategySection,
    IdeaResearchAssessment,
    MarketAssessment,
    MarketSizeCandidateDiagnostic,
    MVPRecommendationSection,
    OverallWorkflowStatus,
    ProvenanceReferenceAnomaly,
    ResearchOperationDiagnostic,
    SectionAvailability,
    SWOTRiskAssessmentSection,
)
from app.agents.gtm_strategy.schemas import GTMStrategyResponse
from app.agents.market_analysis.schemas import (
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketSizeExclusionReason,
)
from app.agents.mvp_recommendation.schemas import MVPRecommendationResponse
from app.agents.orchestrator.schemas import (
    AgentError,
    AgentStatus,
    OrchestrationStatus,
    StartupSubmission,
)
from app.agents.swot_risk._phase2_schemas import SWOTRiskAnalysisResponse
from app.graph.contracts import AggregatedResearchBundle, SupplementalResearchRecord
from app.graph.routing import (
    NODE_AGENT1,
    NODE_AGENT2,
    NODE_AGENT3,
    NODE_GTM,
    NODE_MVP,
    NODE_SWOT,
)
from app.graph.state import StrategicStatus
from app.providers.llm_router import LLMProviderAttemptDetail
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.services.shared_research import merge_supplemental_research_into_bundle

ModelT = TypeVar("ModelT")


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _coerce_agent_status(raw: object) -> AgentStatus:
    if isinstance(raw, AgentStatus):
        return raw
    if isinstance(raw, str):
        try:
            return AgentStatus(raw)
        except ValueError:
            return AgentStatus.FAILED
    return AgentStatus.WAITING


def _coerce_errors(raw: object) -> list[AgentError]:
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, AgentError)]


def _validate_output(
    *,
    raw: object,
    expected_cls: type[ModelT],
    agent_label: str,
    composer_errors: list[ComposerError],
    malformed_list: list[str],
) -> tuple[ModelT | None, bool]:
    """Validate that a state output matches its expected concrete Pydantic model."""
    if raw is None:
        return None, False
    if isinstance(raw, expected_cls):
        return raw, False
    malformed_list.append(
        f"{agent_label}: expected {expected_cls.__name__}, received {type(raw).__name__}."
    )
    composer_errors.append(
        ComposerError(
            code="malformed_agent_output",
            message=(
                f"Ignored malformed output for {agent_label} "
                f"(expected {expected_cls.__name__}, got {type(raw).__name__})."
            ),
            section=agent_label,
        )
    )
    return None, True


def _resolve_phase1_availability(
    status: AgentStatus,
    output: object,
    malformed: bool,
    *,
    is_partial: bool = False,
    is_insufficient: bool = False,
) -> SectionAvailability:
    if malformed:
        return "malformed"
    if output is None:
        if status == AgentStatus.FAILED:
            return "failed"
        return "unavailable"
    if status == AgentStatus.FAILED:
        return "failed"
    if is_insufficient:
        return "insufficient_evidence"
    if is_partial:
        return "partial"
    if status == AgentStatus.SUCCEEDED:
        return "available"
    return "unavailable"


def _resolve_phase2_availability(
    status: AgentStatus,
    output: SWOTRiskAnalysisResponse | MVPRecommendationResponse | GTMStrategyResponse | None,
    malformed: bool,
) -> SectionAvailability:
    if malformed:
        return "malformed"
    if output is None:
        if status == AgentStatus.FAILED:
            return "failed"
        return "unavailable"
    exec_status = output.execution_status
    if exec_status == "insufficient_evidence" or status == AgentStatus.SKIPPED:
        return "insufficient_evidence"
    if exec_status == "failed" or status == AgentStatus.FAILED:
        return "failed"
    if exec_status == "partial" or output.status == "partial":
        return "partial"
    if exec_status == "succeeded":
        return "available"
    return "unavailable"


def _build_idea_research_section(
    *,
    status: AgentStatus,
    output: Agent1RunResponse | None,
    malformed: bool,
    bundle: AggregatedResearchBundle | None,
) -> IdeaResearchAssessment:
    if output is None:
        availability = _resolve_phase1_availability(status, None, malformed)
        limitations = (
            ["Agent 1 output was malformed and ignored."]
            if malformed
            else ["Idea Research (Agent 1) output is unavailable."]
        )
        return IdeaResearchAssessment(
            availability=availability,
            execution_status=status,
            coverage_and_limitations=limitations,
        )

    meta = getattr(output, "execution_metadata", None)
    overall = getattr(meta, "overall_status", None)
    is_partial = overall == Agent1OverallStatus.PARTIAL_SUCCESS
    is_insufficient = overall == Agent1OverallStatus.NO_SOURCES
    availability = _resolve_phase1_availability(
        status,
        output,
        malformed=False,
        is_partial=is_partial,
        is_insufficient=is_insufficient,
    )

    findings: list[str] = []
    ev_pkg = getattr(output, "evidence_package", None)
    categories = getattr(ev_pkg, "categories", None) or []
    for cat_bundle in categories:
        cat_name = getattr(cat_bundle, "category", None)
        items = (
            getattr(cat_bundle, "evidence_items", None)
            or getattr(cat_bundle, "items", None)
            or getattr(cat_bundle, "evidence", None)
            or []
        )
        for item in items:
            title = (getattr(item, "title", None) or "").strip()
            snippet = (
                getattr(item, "content_snippet", None)
                or getattr(item, "snippet", None)
                or getattr(item, "content", None)
                or ""
            ).strip()
            ev_id = (
                getattr(item, "evidence_id", None)
                or getattr(item, "source_id", None)
                or ""
            ).strip()
            cat_label = cat_name.value if hasattr(cat_name, "value") else cat_name
            label = f"[{cat_label}] " if cat_name else ""
            id_suffix = f" ({ev_id})" if ev_id else ""
            if title and snippet:
                findings.append(f"{label}{title}: {snippet[:240]}{id_suffix}")
            elif title:
                findings.append(f"{label}{title}{id_suffix}")
            elif snippet:
                findings.append(f"{label}{snippet[:240]}{id_suffix}")

    uncovered_raw = getattr(meta, "uncovered_categories", None) or []
    uncovered = [
        c.value if hasattr(c, "value") else str(c) for c in uncovered_raw
    ]
    limitations: list[str] = []
    if uncovered:
        limitations.append(f"Uncovered research categories: {', '.join(uncovered)}.")
    if is_insufficient:
        limitations.append("Agent 1 retrieved no usable web sources.")
    for err in getattr(meta, "errors", None) or []:
        msg = getattr(err, "message", None)
        if msg:
            limitations.append(str(msg))
    brief = getattr(output, "idea_brief", None)
    if brief is not None:
        limitations.extend(getattr(brief, "missing_information", None) or [])

    return IdeaResearchAssessment(
        availability=availability,
        execution_status=status,
        interpreted_idea=brief,
        research_findings=_dedupe(findings),
        canonical_source_ids=canonical_sources_for_phase1_agent(bundle, "agent1"),
        uncovered_categories=_dedupe(uncovered),
        coverage_and_limitations=_dedupe(limitations),
        raw_output=output,
    )


def _enrich_explanation_canonical_ids(
    explanation: Any,
    bundle: AggregatedResearchBundle | None,
) -> Any:
    """Attach canonical_source_id onto explanation source refs without mutating originals."""
    if explanation is None or bundle is None:
        return explanation
    origin_map = getattr(bundle, "canonical_source_id_by_origin", None) or {}
    if not origin_map:
        return explanation
    copied = explanation.model_copy(deep=True)
    for ref in getattr(copied, "supporting_sources", None) or []:
        if not ref.canonical_source_id and ref.source_id:
            mapped = origin_map.get(f"agent2:{ref.source_id}")
            if mapped:
                ref.canonical_source_id = mapped
    return copied


def _build_market_section(
    *,
    status: AgentStatus,
    output: MarketAnalysisResponse | None,
    malformed: bool,
    bundle: AggregatedResearchBundle | None,
) -> MarketAssessment:
    if output is None:
        availability = _resolve_phase1_availability(status, None, malformed)
        limitations = (
            ["Agent 2 output was malformed and ignored."]
            if malformed
            else ["Market Analysis (Agent 2) output is unavailable."]
        )
        return MarketAssessment(
            availability=availability,
            execution_status=status,
            assumptions_and_limitations=limitations,
        )

    is_partial = output.status == MarketAnalysisStatus.PARTIAL
    availability = _resolve_phase1_availability(
        status,
        output,
        malformed=False,
        is_partial=is_partial,
        is_insufficient=output.status == MarketAnalysisStatus.FAILED,
    )

    market_size = getattr(output, "market_size", None)
    market_growth = getattr(output, "market_growth", None)
    customer_analysis = getattr(output, "customer_analysis", None)

    assumptions_and_limitations: list[str] = []
    if market_size is not None:
        for est_label, est in (
            ("TAM", market_size.tam),
            ("SAM", market_size.sam),
            ("SOM", market_size.som),
        ):
            for assumption in est.assumptions:
                assumptions_and_limitations.append(f"{est_label} assumption: {assumption}")
            if est.unavailable_reason:
                assumptions_and_limitations.append(
                    f"{est_label} unavailable: {est.unavailable_reason}"
                )
        assumptions_and_limitations.extend(market_size.discrepancies)
    if market_growth is not None:
        assumptions_and_limitations.extend(market_growth.discrepancies)
    assumptions_and_limitations.extend(getattr(output, "limitations", None) or [])

    retained_evidence: list[Any] = []
    for ev in getattr(output, "evidence", None) or []:
        ev_copy = ev.model_copy(deep=True)
        if getattr(ev_copy, "explanation", None) is not None:
            ev_copy.explanation = _enrich_explanation_canonical_ids(ev_copy.explanation, bundle)
        retained_evidence.append(ev_copy)

    exec_meta = getattr(output, "execution_metadata", None)
    recovery_meta = getattr(exec_meta, "recovery", None) if exec_meta is not None else None

    return MarketAssessment(
        availability=availability,
        execution_status=status,
        market_definition=getattr(output, "market_overview", None),
        market_size_currency=market_size.currency if market_size is not None else None,
        tam=market_size.tam if market_size is not None else None,
        sam=market_size.sam if market_size is not None else None,
        som=market_size.som if market_size is not None else None,
        market_size_discrepancies=list(market_size.discrepancies) if market_size else [],
        market_size_breakdown=(
            market_size if market_size is not None else
            getattr(bundle, "market_size_breakdown", None)
        ),
        growth_findings=market_growth,
        customer_segments=list(customer_analysis.primary_segments) if customer_analysis else [],
        pain_points=list(customer_analysis.pain_points) if customer_analysis else [],
        demand_signals=list(customer_analysis.demand_signals) if customer_analysis else [],
        market_opportunities=list(getattr(output, "industry_opportunities", None) or []),
        geographic_opportunities=list(getattr(output, "geographic_opportunities", None) or []),
        assumptions_and_limitations=_dedupe(assumptions_and_limitations),
        agent_confidence=getattr(output, "overall_confidence", None),
        canonical_source_ids=canonical_sources_for_phase1_agent(bundle, "agent2"),
        retained_market_evidence=retained_evidence,
        pricing_and_affordability=(
            getattr(market_size, "pricing_summary", None) if market_size is not None else None
        ),
        conflicting_market_estimates=(
            list(getattr(market_size, "conflicting_estimates", None) or [])
            if market_size is not None
            else []
        ),
        research_recovery=recovery_meta,
        raw_output=output,
    )


def _build_competitive_section(
    *,
    status: AgentStatus,
    output: CompetitorReport | None,
    malformed: bool,
    bundle: AggregatedResearchBundle | None,
) -> CompetitiveAssessment:
    if output is None:
        availability = _resolve_phase1_availability(status, None, malformed)
        limitations = (
            ["Agent 3 output was malformed and ignored."]
            if malformed
            else ["Competitor Analysis (Agent 3) output is unavailable."]
        )
        return CompetitiveAssessment(
            availability=availability,
            execution_status=status,
            search_and_evidence_limitations=limitations,
        )

    is_insufficient = output.evidence_status == "insufficient"
    is_partial = output.evidence_status in ("partial", "degraded") or (
        output.search_status == CompetitorSearchStatus.PARTIAL
    )
    availability = _resolve_phase1_availability(
        status,
        output,
        malformed=False,
        is_partial=is_partial,
        is_insufficient=is_insufficient,
    )

    classification_notes: list[str] = []
    offerings_map: dict[str, list[str]] = {}
    for comp in output.competitors:
        basis = comp.classification_basis or "Analytical inference only."
        classification_notes.append(
            f"{comp.name} ({comp.competitor_type}): {basis}"
        )
        offerings_map[comp.name] = list(comp.offerings)

    limitations: list[str] = list(output.errors)
    degradation_reason = getattr(output.diagnostics, "final_degradation_reason", None)
    if isinstance(degradation_reason, str) and degradation_reason.strip():
        limitations.append(degradation_reason.strip())
    elif output.evidence_status in ("degraded", "insufficient"):
        limitations.append(f"Competitor evidence status is '{output.evidence_status}'.")
    if output.search_status in (CompetitorSearchStatus.PARTIAL, CompetitorSearchStatus.FAILED):
        limitations.append(f"Competitor search status is '{output.search_status.value}'.")
    if output.unsupported_claims_count > 0:
        limitations.append(
            f"{output.unsupported_claims_count} unsupported competitor claim(s) were filtered."
        )

    return CompetitiveAssessment(
        availability=availability,
        execution_status=status,
        search_status=output.search_status,
        evidence_status=output.evidence_status,
        competitors=list(output.competitors),
        candidate_alternatives=list(getattr(output, "candidate_alternatives", None) or []),
        classification_notes=_dedupe(classification_notes),
        evidence_backed_offerings=offerings_map,
        competitive_positioning_summary=output.summary or None,
        market_gaps=list(output.gap_analysis),
        market_gap_claims=list(output.market_gap_claims),
        unavailable_information=list(output.unavailable_information),
        search_and_evidence_limitations=_dedupe(limitations),
        unsupported_claims_count=output.unsupported_claims_count,
        diagnostics=output.diagnostics,
        canonical_source_ids=canonical_sources_for_phase1_agent(bundle, "agent3"),
        raw_output=output,
    )


def _build_swot_section(
    *,
    status: AgentStatus,
    output: SWOTRiskAnalysisResponse | None,
    malformed: bool,
    verified_refs: list[str],
) -> SWOTRiskAssessmentSection:
    availability = _resolve_phase2_availability(status, output, malformed)
    if output is None:
        limitations = (
            ["SWOT & Risk output was malformed and ignored."]
            if malformed
            else ["SWOT & Risk Analysis output is unavailable."]
        )
        return SWOTRiskAssessmentSection(
            availability=availability,
            execution_status=status,
            limitations=limitations,
        )

    return SWOTRiskAssessmentSection(
        availability=availability,
        execution_status=status,
        analysis_status=output.status,
        summary=output.summary,
        strengths=list(output.strengths),
        weaknesses=list(output.weaknesses),
        opportunities=list(output.opportunities),
        threats=list(output.threats),
        technical_risks=list(output.technical_risks),
        market_risks=list(output.market_risks),
        financial_risks=list(output.financial_risks),
        operational_risks=list(output.operational_risks),
        regulatory_risks=list(output.regulatory_risks),
        prioritized_risks=list(output.prioritized_risks),
        key_strategic_observations=list(output.key_strategic_observations),
        evidence_references=verified_refs,
        missing_information=list(output.missing_information),
        limitations=list(output.limitations),
        agent_confidence=output.confidence,
        raw_output=output,
    )


def _build_mvp_section(
    *,
    status: AgentStatus,
    output: MVPRecommendationResponse | None,
    malformed: bool,
    verified_refs: list[str],
) -> MVPRecommendationSection:
    availability = _resolve_phase2_availability(status, output, malformed)
    if output is None:
        limitations = (
            ["MVP Recommendation output was malformed and ignored."]
            if malformed
            else ["MVP Recommendation output is unavailable."]
        )
        return MVPRecommendationSection(
            availability=availability,
            execution_status=status,
            limitations=limitations,
        )

    return MVPRecommendationSection(
        availability=availability,
        execution_status=status,
        analysis_status=output.status,
        summary=output.summary,
        problem_solution=output.problem_solution,
        early_adopter_profile=output.early_adopter_profile,
        mvp_scope=output.mvp_scope,
        # Preserve exact concrete MVPFeatureSpec list (including `could_have`) without reordering.
        prioritized_features=list(output.core_features),
        prioritized_roadmap=list(output.prioritized_roadmap),
        deferred_features=list(output.deferred_features),
        dependencies=list(output.dependencies),
        experiments=list(output.validation_experiments),
        success_metrics=list(output.success_metrics),
        assumptions=list(output.assumptions),
        evidence_references=verified_refs,
        missing_information=list(output.missing_information),
        limitations=list(output.limitations),
        agent_confidence=output.confidence,
        raw_output=output,
    )


def _build_gtm_section(
    *,
    status: AgentStatus,
    output: GTMStrategyResponse | None,
    malformed: bool,
    verified_refs: list[str],
) -> GTMStrategySection:
    availability = _resolve_phase2_availability(status, output, malformed)
    if output is None:
        limitations = (
            ["GTM Strategy output was malformed and ignored."]
            if malformed
            else ["Go-to-Market Strategy output is unavailable."]
        )
        return GTMStrategySection(
            availability=availability,
            execution_status=status,
            limitations=limitations,
        )

    verified_benchmarks: list[str] = []
    unverified_hypotheses: list[str] = []
    for item in output.pricing_hypotheses:
        label = (
            f"{item.pricing_id}: {item.revenue_model} / {item.pricing_model}"
            + (f" ({item.price_point_hypothesis})" if item.price_point_hypothesis else "")
        )
        if (
            item.pricing_evidence_classification
            in ("observed_market_pricing", "experimentally_validated_pricing")
            and item.evidence_backed_benchmark
        ):
            verified_benchmarks.append(f"{label} — benchmark: {item.evidence_backed_benchmark}")
        else:
            unverified_hypotheses.append(label)

    return GTMStrategySection(
        availability=availability,
        execution_status=status,
        analysis_status=output.status,
        summary=output.summary,
        market_entry_strategy=output.market_entry_strategy,
        positioning_messaging=output.positioning_messaging,
        acquisition_channels=list(output.acquisition_channels),
        pricing_hypotheses=list(output.pricing_hypotheses),
        verified_pricing_benchmarks=_dedupe(verified_benchmarks),
        unverified_pricing_hypotheses=_dedupe(unverified_hypotheses),
        launch_phases=list(output.launch_strategy),
        experiments=list(output.customer_validation_strategy),
        success_metrics=list(output.success_metrics),
        risks_and_dependencies=list(output.risks_and_dependencies),
        assumptions=list(output.assumptions),
        evidence_references=verified_refs,
        missing_information=list(output.missing_information),
        limitations=list(output.limitations),
        agent_confidence=output.confidence,
        raw_output=output,
    )


def _build_executive_summary(
    *,
    idea: str,
    target_geography: str | None,
    idea_section: IdeaResearchAssessment,
    market_section: MarketAssessment,
    comp_section: CompetitiveAssessment,
    swot_section: SWOTRiskAssessmentSection,
    mvp_section: MVPRecommendationSection,
    gtm_section: GTMStrategySection,
    consistency_issue_count: int,
) -> ExecutiveSummary:
    """Build an honest, non-predictive summary separating supported findings from strategy."""
    supported_findings: list[str] = []
    strategic_interpretations: list[str] = []
    uncertainties: list[str] = []

    # Startup proposal
    if idea_section.interpreted_idea is not None:
        brief = idea_section.interpreted_idea
        business_model = (
            brief.business_model.strip() if isinstance(brief.business_model, str) else ""
        )
        if business_model.casefold() in {"none", "null"}:
            business_model = ""
        if not business_model and market_section.market_definition is not None:
            market_business_model = market_section.market_definition.business_model
            if isinstance(market_business_model, str):
                market_business_model = market_business_model.strip()
                if market_business_model.casefold() not in {"none", "null"}:
                    business_model = market_business_model
        business_model = business_model or "not specified"
        proposal = (
            f"{brief.solution} (targeting {brief.industry}; model: {business_model})."
        )
        problem = brief.problem
    else:
        proposal = idea
        problem = (
            "Customer problem could not be independently structured because Agent 1 was "
            "unavailable."
        )

    # Market opportunity
    if market_section.market_definition is not None:
        m_def = market_section.market_definition
        geos = ", ".join(m_def.target_geography) or (target_geography or "unspecified geography")
        tam_note = (
            f"TAM estimate: {market_section.tam.value} {market_section.tam.unit} "
            f"{market_section.tam.currency or market_section.market_size_currency or ''} "
            f"({market_section.tam.method.value}, provisional)."
            if market_section.tam is not None and market_section.tam.value is not None
            else "Verified TAM/SAM/SOM sizing is unavailable."
        )
        market_opp = f"{m_def.industry} / {m_def.sub_industry} in {geos}. {tam_note}"
        supported_findings.append(
            f"Market scope researched: {m_def.industry} ({m_def.sub_industry}) in {geos}."
        )
    else:
        market_opp = (
            "Market opportunity could not be assessed because Market Analysis was unavailable."
        )
        uncertainties.append("Market sizing and demand signals are unavailable.")

    # Competitive context
    if comp_section.raw_output is not None:
        count = len(comp_section.competitors)
        if count > 0:
            names = ", ".join(c.name for c in comp_section.competitors[:4])
            comp_ctx = (
                f"{count} competitor candidate(s) identified with source-attributed identity "
                f"evidence ({names}); classifications remain analytical inferences."
            )
            supported_findings.append(
                f"Competitor Analysis identified {count} source-attributed competitor profile(s)."
            )
        else:
            comp_ctx = (
                comp_section.competitive_positioning_summary
                or "No source-attributed competitor profiles were confirmed from evidence."
            )
            uncertainties.append("Direct competitive landscape remains unconfirmed.")
    else:
        comp_ctx = (
            "Competitive landscape could not be assessed because Competitor Analysis was "
            "unavailable."
        )
        uncertainties.append("Competitor intelligence is unavailable.")

    # Strategic direction
    direction_parts: list[str] = []
    if swot_section.summary:
        direction_parts.append(f"SWOT/Risk: {swot_section.summary}")
        strategic_interpretations.append(f"SWOT & Risk interpretation: {swot_section.summary}")
    if mvp_section.summary:
        direction_parts.append(f"MVP: {mvp_section.summary}")
        strategic_interpretations.append(f"MVP recommendation: {mvp_section.summary}")
    if gtm_section.summary:
        direction_parts.append(f"GTM: {gtm_section.summary}")
        strategic_interpretations.append(f"GTM strategy: {gtm_section.summary}")

    if direction_parts:
        strategic_direction = " ".join(direction_parts)[:2000]
    elif all(
        sec.availability == "insufficient_evidence"
        for sec in (swot_section, mvp_section, gtm_section)
    ):
        strategic_direction = (
            "Strategic analysis (SWOT, MVP, GTM) did not generate recommendations because "
            "Phase 1 research evidence was insufficient."
        )
        uncertainties.append(
            "Insufficient research evidence prevented Phase 2 strategic synthesis."
        )
    else:
        strategic_direction = (
            "Strategic direction is incomplete or unavailable due to missing or failed "
            "Phase 2 outputs."
        )
        uncertainties.append("One or more Phase 2 strategic analyses are unavailable.")

    # Key uncertainties
    for lim in market_section.assumptions_and_limitations[:2]:
        uncertainties.append(lim)
    for missing in swot_section.missing_information[:2]:
        uncertainties.append(missing)
    for missing in mvp_section.missing_information[:2]:
        uncertainties.append(missing)
    for missing in gtm_section.missing_information[:2]:
        uncertainties.append(missing)
    if consistency_issue_count > 0:
        uncertainties.append(
            f"{consistency_issue_count} cross-agent consistency/dependency issue(s) require review."
        )

    return ExecutiveSummary(
        startup_proposal=proposal[:2000],
        market_opportunity=market_opp[:2000],
        main_customer_problem=problem[:2000],
        competitive_context=comp_ctx[:2000],
        strategic_direction=strategic_direction,
        key_uncertainties=_dedupe(uncertainties),
        supported_findings=_dedupe(supported_findings),
        strategic_interpretations=_dedupe(strategic_interpretations),
    )


_PHASE2_RESEARCH_UNAVAILABLE_NOTE = (
    "Independent web research is currently unavailable for Phase 2 strategic agents; "
    "analysis consumes Phase 1 aggregated research only."
)


def _summarize_operations_into_agent_diagnostics(
    *,
    agent: str,
    research_objective: str,
    operations: list[ResearchOperationDiagnostic],
    availability_note: str | None = None,
    rounds_performed: int | None = None,
) -> AgentResearchDiagnostics:
    """Populate Stage 4 run-level summary fields deterministically from per-query operations."""
    queries_generated = [op.query for op in operations]
    search_provider = next(
        (op.search_provider for op in operations if op.search_provider), None
    )
    results_retrieved = sum(op.results_retrieved for op in operations)
    evidence_retained = sum(op.results_retained for op in operations)
    new_sources = sum(op.sources_extracted for op in operations)
    evidence_rejected = sum(op.sources_rejected for op in operations)
    rejection_reasons = _dedupe(
        [r for op in operations for r in op.rejection_or_failure_reasons]
    )
    provider_errors = _dedupe(
        [
            f"{op.provider_error_type}: {op.provider_error_message or ''}".rstrip(": ")
            for op in operations
            if op.provider_error_type
        ]
    )
    durations = [op.duration_ms for op in operations if op.duration_ms is not None]
    total_duration_ms = sum(durations) if durations else None
    failed_ops = sum(1 for op in operations if op.provider_error_type is not None)
    if not operations:
        status_val: Any = "skipped"
    elif failed_ops == len(operations):
        status_val = "failed"
    elif failed_ops > 0:
        status_val = "partial"
    else:
        status_val = "completed"

    return AgentResearchDiagnostics(
        agent=agent,
        research_enabled=True,
        research_availability="available",
        availability_note=availability_note,
        operations=operations,
        research_requested=bool(operations),
        research_objective=research_objective,
        research_status=status_val,
        queries_generated=queries_generated,
        search_provider=search_provider,
        results_retrieved=results_retrieved,
        relevant_results=evidence_retained,
        new_sources_discovered=new_sources,
        evidence_retained=evidence_retained,
        evidence_rejected=evidence_rejected,
        rejection_reasons=rejection_reasons,
        research_rounds_performed=(
            rounds_performed if rounds_performed is not None else (1 if operations else 0)
        ),
        research_budget_consumed=len(operations),
        total_duration_ms=total_duration_ms,
        provider_errors=provider_errors,
        stop_reason="completed_planned_queries" if operations else None,
    )


def _build_agent1_research_diagnostics(
    output: Agent1RunResponse | None,
) -> AgentResearchDiagnostics:
    if output is None:
        return AgentResearchDiagnostics(
            agent="agent1",
            research_enabled=True,
            research_availability="available",
            availability_note=(
                "Agent 1 output was unavailable; per-query search diagnostics could not "
                "be retrieved."
            ),
            operations=[],
        )
    search_report = getattr(output, "search_report", None)
    raw_ops = getattr(search_report, "query_diagnostics", None) or []
    operations = [
        op.model_copy(deep=True)
        for op in raw_ops
        if isinstance(op, ResearchOperationDiagnostic)
    ]
    if not operations and search_report is not None:
        for err in getattr(search_report, "errors", None) or []:
            cat = getattr(err, "category", None)
            cat_str = cat.value if hasattr(cat, "value") else str(cat or "unknown")
            err_type = str(getattr(err, "error_type", "provider_error"))
            operations.append(
                ResearchOperationDiagnostic(
                    query=str(getattr(err, "query", "unknown")),
                    research_category=cat_str,
                    search_provider="tavily",
                    rejection_or_failure_reasons=[err_type],
                    provider_error_type=err_type,
                    provider_error_message=str(getattr(err, "message", "")),
                    timed_out=err_type == "timeout",
                )
            )
    return _summarize_operations_into_agent_diagnostics(
        agent="agent1",
        research_objective=(
            "Investigate industry trends, customer problems, needs, and existing solutions."
        ),
        operations=operations,
    )


def _build_agent2_research_diagnostics(
    output: MarketAnalysisResponse | None,
) -> AgentResearchDiagnostics:
    if output is None:
        return AgentResearchDiagnostics(
            agent="agent2",
            research_enabled=True,
            research_availability="available",
            availability_note=(
                "Agent 2 output was unavailable; per-query search diagnostics could not "
                "be retrieved."
            ),
            operations=[],
        )
    meta = getattr(output, "execution_metadata", None)
    outcomes = getattr(meta, "query_outcomes", None) or []
    operations: list[ResearchOperationDiagnostic] = []
    for outcome in outcomes:
        cat = getattr(outcome, "category", None)
        cat_str = cat.value if hasattr(cat, "value") else str(cat or "unknown")
        reasons = list(getattr(outcome, "rejection_reasons", None) or [])
        if getattr(outcome, "outcome", None) == "not_executed" and not reasons:
            reasons.append("not_executed")
        operations.append(
            ResearchOperationDiagnostic(
                query=str(getattr(outcome, "query", "unknown")),
                research_category=cat_str,
                search_provider=str(getattr(outcome, "search_provider", "tavily")),
                results_retrieved=int(getattr(outcome, "result_count", 0) or 0),
                results_retained=int(getattr(outcome, "results_retained", 0) or 0),
                sources_extracted=int(getattr(outcome, "sources_extracted", 0) or 0),
                sources_rejected=int(getattr(outcome, "sources_rejected", 0) or 0),
                rejection_or_failure_reasons=reasons,
                provider_error_type=getattr(outcome, "provider_error_type", None),
                provider_error_message=getattr(outcome, "provider_error_message", None),
                timed_out=bool(getattr(outcome, "timed_out", False)),
                timeout_seconds=getattr(outcome, "timeout_seconds", None),
                retry_count=int(getattr(outcome, "retry_count", 0) or 0),
                duration_ms=getattr(outcome, "duration_ms", None),
            )
        )
    recovery = getattr(meta, "recovery", None) if meta is not None else None
    rounds_count = (
        2
        if (recovery is not None and getattr(recovery, "recovery_triggered", False))
        else (1 if operations else 0)
    )
    return _summarize_operations_into_agent_diagnostics(
        agent="agent2",
        research_objective=(
            "Investigate market size, target-geography estimates, customer populations, "
            "pricing/ARPU, and TAM/SAM/SOM gaps."
        ),
        operations=operations,
        rounds_performed=rounds_count,
    )


def _build_agent3_research_diagnostics(
    output: CompetitorReport | None,
) -> AgentResearchDiagnostics:
    if output is None:
        return AgentResearchDiagnostics(
            agent="agent3",
            research_enabled=True,
            research_availability="available",
            availability_note=(
                "Agent 3 output was unavailable; per-query search diagnostics could not "
                "be retrieved."
            ),
            operations=[],
        )
    diag = getattr(output, "diagnostics", None)
    raw_ops = getattr(diag, "search_operations", None) or []
    operations = [
        op.model_copy(deep=True)
        for op in raw_ops
        if isinstance(op, ResearchOperationDiagnostic)
    ]
    return _summarize_operations_into_agent_diagnostics(
        agent="agent3",
        research_objective=(
            "Investigate direct/indirect competitors, alternatives, features, pricing, "
            "and differentiation gaps."
        ),
        operations=operations,
    )


def _build_phase2_research_diagnostics(
    agent_label: str,
    output: (
        SWOTRiskAnalysisResponse | MVPRecommendationResponse | GTMStrategyResponse | None
    ) = None,
) -> AgentResearchDiagnostics:
    meta = getattr(output, "execution_metadata", None) if output is not None else None
    recorded = getattr(meta, "research_diagnostics", None) if meta is not None else None
    if isinstance(recorded, AgentResearchDiagnostics):
        return recorded.model_copy(deep=True)
    return AgentResearchDiagnostics(
        agent=agent_label,
        research_enabled=False,
        research_availability="unavailable",
        availability_note=_PHASE2_RESEARCH_UNAVAILABLE_NOTE,
        operations=[],
    )


def _build_market_evidence_exclusions(
    a2_out: MarketAnalysisResponse | None,
    bundle: AggregatedResearchBundle | None,
) -> list[MarketSizeCandidateDiagnostic]:
    market_size = (
        getattr(a2_out, "market_size", None)
        if a2_out is not None
        else getattr(bundle, "market_size_breakdown", None)
    )
    if market_size is None:
        return []

    url_by_source_id: dict[str, str] = {}
    if a2_out is not None:
        for ev in getattr(a2_out, "evidence", None) or []:
            if getattr(ev, "source_id", None) and getattr(ev, "url", None):
                url_by_source_id[ev.source_id] = ev.url

    candidates: list[MarketSizeCandidateDiagnostic] = []
    for entry in getattr(market_size, "estimation_inputs", None) or []:
        if getattr(entry, "role", None) != "market_size":
            continue
        if getattr(entry, "origin", None) != "sourced_evidence":
            continue
        exclusion_code = getattr(entry, "exclusion_code", None)
        fact_geo = getattr(entry, "fact_geography", None)
        if exclusion_code == MarketSizeExclusionReason.GEOGRAPHY_UNSPECIFIED:
            resolved_geo: str | None = None
        else:
            resolved_geo = fact_geo if fact_geo is not None else getattr(entry, "geography", None)

        eligible_flag = getattr(entry, "eligible_for_tam_sam_som", None)
        if eligible_flag is None:
            eligible_flag = getattr(entry, "eligibility_status", None) == "eligible"

        orig_val = getattr(entry, "original_value", None)
        norm_val = getattr(entry, "normalized_value", None)
        source_id = getattr(entry, "source_id", None)
        source_url = getattr(entry, "source_url", None) or (
            url_by_source_id.get(source_id) if source_id else None
        )
        candidates.append(
            MarketSizeCandidateDiagnostic(
                input_id=getattr(entry, "input_id", None),
                original_value=float(orig_val if orig_val is not None else entry.value),
                original_unit=str(getattr(entry, "original_unit", None) or entry.unit),
                normalized_value=float(norm_val if norm_val is not None else entry.value),
                currency=getattr(entry, "currency", None),
                geography=resolved_geo,
                market_definition=getattr(entry, "market_definition", None),
                time_period=getattr(entry, "reporting_period", None),
                source_id=source_id,
                source_url=source_url,
                source_title=getattr(entry, "source_title", None),
                published_date=getattr(entry, "published_date", None),
                retrieved_at=getattr(entry, "retrieved_at", None),
                supporting_excerpt=getattr(entry, "excerpt", None),
                reliability=getattr(entry, "reliability", None),
                evidence_classification=getattr(entry, "evidence_classification", None),
                geography_match_status=getattr(entry, "geography_match_status", None),
                eligible_for_tam_sam_som=bool(eligible_flag),
                tier_eligibility=getattr(entry, "tier_eligibility", None),
                exclusion_code=exclusion_code,
                exclusion_reason=(
                    getattr(entry, "exclusion_detail", None)
                    or getattr(entry, "exclusion_reason", None)
                ),
                explanation=_enrich_explanation_canonical_ids(
                    getattr(entry, "explanation", None), bundle
                ),
            )
        )
    return candidates


def _summarize_provider_attempts(
    attempts: Sequence[LLMProviderAttemptDetail],
) -> tuple[int, int, str | None, int | None, int | None]:
    """Compute (total_attempts, retry_count, last_error_category, last_http_status, elapsed_ms)."""
    actual = [a for a in attempts if a.attempt_status != "skipped"]
    total_attempts = len(actual)
    retry_count = sum(1 for a in actual if a.is_retry)
    failed = [a for a in actual if a.attempt_status == "failed"]
    last_failed = failed[-1] if failed else None
    error_category = last_failed.failure_category if last_failed is not None else None
    http_status = last_failed.http_status if last_failed is not None else None
    durations = [a.duration_ms for a in actual if isinstance(a.duration_ms, int)]
    elapsed_ms = sum(durations) if durations else None
    return total_attempts, retry_count, error_category, http_status, elapsed_ms


def _build_phase1_llm_diagnostics(
    agent_label: str,
    *,
    a1_out: Agent1RunResponse | None,
    a2_out: MarketAnalysisResponse | None,
    a3_out: CompetitorReport | None,
    errs: list[AgentError],
    a1_failed_attempts: Sequence[object] = (),
) -> AgentLLMDiagnostics | None:
    """Build safe LLM attempt/retry diagnostics for Phase 1 agents."""
    if agent_label == "market_analysis" and a2_out is not None:
        exec_meta = getattr(a2_out, "execution_metadata", None)
        if exec_meta is None:
            return None
        attempts: list[LLMProviderAttemptDetail] = [
            a.model_copy(deep=True)
            for a in (getattr(exec_meta, "llm_attempt_details", None) or [])
        ]
        llm_calls = getattr(exec_meta, "llm_calls", None) or {}
        if not attempts and isinstance(llm_calls, Mapping):
            for op_name, meta in llm_calls.items():
                for item in getattr(meta, "attempt_details", ()) or ():
                    if isinstance(item, dict):
                        attempts.append(
                            LLMProviderAttemptDetail.model_validate(
                                {**item, "operation": item.get("operation") or op_name}
                            )
                        )
        if not attempts and not llm_calls:
            return None
        total_attempts, retry_count, error_category, http_status, elapsed_ms = (
            _summarize_provider_attempts(attempts)
        )
        attempted_providers: list[str] = []
        for a in attempts:
            if a.provider and a.provider not in attempted_providers:
                attempted_providers.append(a.provider)
        fallback_used = any(
            getattr(meta, "fallback_used", False) for meta in llm_calls.values()
        ) or len(attempted_providers) > 1
        last_succeeded = next(
            (a for a in reversed(attempts) if a.attempt_status == "succeeded"), None
        )
        fallback_reason = next(
            (
                getattr(meta, "fallback_reason", None)
                for meta in llm_calls.values()
                if getattr(meta, "fallback_reason", None)
            ),
            None,
        )
        degraded = bool(getattr(exec_meta, "llm_degraded", False))
        return AgentLLMDiagnostics(
            agent=agent_label,
            operation=",".join(llm_calls.keys()) if llm_calls else "market_analysis",
            provider=last_succeeded.provider if last_succeeded else (
                attempted_providers[-1] if attempted_providers else None
            ),
            model=last_succeeded.model if last_succeeded else (
                attempts[-1].model if attempts else None
            ),
            total_attempts=total_attempts,
            retry_count=retry_count,
            fallback_used=fallback_used,
            attempted_providers=attempted_providers,
            fallback_reason=fallback_reason,
            error_category=error_category if degraded else None,
            http_status=http_status if degraded else None,
            elapsed_ms=elapsed_ms,
            provider_attempts=attempts,
            error_code="llm_degraded" if degraded else (errs[0].code if errs else None),
            error_message=(
                "One or more Agent 02 LLM operations degraded to deterministic fallbacks."
                if degraded
                else (errs[0].message if errs else None)
            ),
        )

    if agent_label == "idea_research":
        if a1_out is not None:
            exec_meta = getattr(a1_out, "execution_metadata", None)
            if exec_meta is None:
                return None
            attempts: list[LLMProviderAttemptDetail] = []
            for raw_item in getattr(exec_meta, "llm_attempt_details", None) or []:
                if isinstance(raw_item, LLMProviderAttemptDetail):
                    attempts.append(raw_item.model_copy(deep=True))
                elif isinstance(raw_item, dict):
                    attempts.append(LLMProviderAttemptDetail.model_validate(raw_item))
            idea_provider = getattr(exec_meta, "idea_analysis_provider", None)
            idea_model = getattr(exec_meta, "idea_analysis_model", None)
            plan_provider = getattr(exec_meta, "query_planning_provider", None)
            plan_model = getattr(exec_meta, "query_planning_model", None)
            fallback_used = bool(
                getattr(exec_meta, "idea_analysis_fallback_used", False)
                or getattr(exec_meta, "query_planning_fallback_used", False)
            )
            if not attempts and not idea_provider and not plan_provider:
                return None
            total_attempts, retry_count, error_category, http_status, elapsed_ms = (
                _summarize_provider_attempts(attempts)
            )
            attempted_providers: list[str] = []
            for a in attempts:
                if a.provider and a.provider not in attempted_providers:
                    attempted_providers.append(a.provider)
            if not attempted_providers:
                for p in (idea_provider, plan_provider):
                    if isinstance(p, str) and p and p not in attempted_providers:
                        attempted_providers.append(p)
            last_succeeded = next(
                (a for a in reversed(attempts) if a.attempt_status == "succeeded"), None
            )
            operations = list(
                dict.fromkeys(a.operation for a in attempts if a.operation)
            )
            return AgentLLMDiagnostics(
                agent=agent_label,
                operation=",".join(operations) if operations else "idea_analysis,query_planning",
                provider=(
                    last_succeeded.provider
                    if last_succeeded
                    else (plan_provider or idea_provider)
                ),
                model=(
                    last_succeeded.model
                    if last_succeeded
                    else (plan_model or idea_model)
                ),
                total_attempts=total_attempts,
                retry_count=retry_count,
                fallback_used=fallback_used,
                attempted_providers=attempted_providers,
                error_category=error_category,
                http_status=http_status,
                elapsed_ms=elapsed_ms,
                provider_attempts=attempts,
                error_code=errs[0].code if errs else None,
                error_message=errs[0].message if errs else None,
            )
        failed_attempts: list[LLMProviderAttemptDetail] = []
        for raw_item in a1_failed_attempts or ():
            if isinstance(raw_item, LLMProviderAttemptDetail):
                failed_attempts.append(raw_item.model_copy(deep=True))
            elif isinstance(raw_item, dict):
                try:
                    failed_attempts.append(LLMProviderAttemptDetail.model_validate(raw_item))
                except Exception:
                    continue
        if failed_attempts or errs:
            total_attempts, retry_count, error_category, http_status, elapsed_ms = (
                _summarize_provider_attempts(failed_attempts)
            )
            attempted_providers = list(
                dict.fromkeys(a.provider for a in failed_attempts if a.provider)
            )
            operations = list(
                dict.fromkeys(a.operation for a in failed_attempts if a.operation)
            )
            last_attempt = failed_attempts[-1] if failed_attempts else None
            return AgentLLMDiagnostics(
                agent=agent_label,
                operation=",".join(operations) if operations else "idea_analysis,query_planning",
                provider=last_attempt.provider if last_attempt else None,
                model=last_attempt.model if last_attempt else None,
                total_attempts=total_attempts,
                retry_count=retry_count,
                fallback_used=len(attempted_providers) > 1,
                attempted_providers=attempted_providers,
                error_category=error_category,
                http_status=http_status,
                elapsed_ms=elapsed_ms,
                provider_attempts=failed_attempts,
                error_code=errs[0].code if errs else None,
                error_message=errs[0].message if errs else None,
            )
        return None

    if agent_label == "competitor_analysis" and a3_out is not None:
        diag = getattr(a3_out, "diagnostics", None)
        raw_attempts = (
            diag.get("provider_attempts")
            if isinstance(diag, Mapping)
            else getattr(diag, "provider_attempts", None)
        )
        if isinstance(raw_attempts, list) and raw_attempts:
            attempts = []
            for item in raw_attempts:
                if isinstance(item, LLMProviderAttemptDetail):
                    attempts.append(item.model_copy(deep=True))
                elif isinstance(item, dict):
                    attempts.append(LLMProviderAttemptDetail.model_validate(item))
            if not attempts:
                return None
            total_attempts, retry_count, error_category, http_status, elapsed_ms = (
                _summarize_provider_attempts(attempts)
            )
            last_item = attempts[-1]
            return AgentLLMDiagnostics(
                agent=agent_label,
                operation="competitor_analysis",
                provider=last_item.provider,
                model=last_item.model,
                total_attempts=total_attempts,
                retry_count=retry_count,
                fallback_used=False,
                attempted_providers=list(dict.fromkeys(a.provider for a in attempts)),
                error_category=error_category,
                http_status=http_status,
                elapsed_ms=elapsed_ms,
                provider_attempts=attempts,
                error_code=errs[0].code if errs else None,
                error_message=errs[0].message if errs else None,
            )

    return None


def _build_phase2_llm_diagnostics(
    agent_label: str,
    output: SWOTRiskAnalysisResponse | MVPRecommendationResponse | GTMStrategyResponse | None,
    errs: list[AgentError],
) -> AgentLLMDiagnostics | None:
    if output is not None:
        meta = getattr(output, "execution_metadata", None)
        if meta is not None:
            structured = getattr(meta, "structured_output_diagnostics", None)
            attempts = [
                a.model_copy(deep=True)
                for a in (getattr(meta, "provider_attempt_details", None) or [])
            ]
            total_attempts, retry_count, error_category, http_status, elapsed_ms = (
                _summarize_provider_attempts(attempts)
            )
            if elapsed_ms is None and structured is not None:
                elapsed_ms = structured.total_generation_duration_ms
            op_name = next((a.operation for a in attempts if a.operation), agent_label)
            return AgentLLMDiagnostics(
                agent=agent_label,
                operation=op_name,
                mode=getattr(meta, "mode", None),
                provider=getattr(meta, "provider", None),
                model=getattr(meta, "model", None),
                total_attempts=total_attempts,
                retry_count=retry_count,
                fallback_used=bool(getattr(meta, "fallback_used", False)),
                attempted_providers=list(getattr(meta, "attempted_providers", None) or []),
                fallback_reason=getattr(meta, "fallback_reason", None),
                error_category=error_category,
                http_status=http_status,
                elapsed_ms=elapsed_ms,
                structured_output=(
                    structured.model_copy(deep=True) if structured is not None else None
                ),
                provider_attempts=attempts,
                error_code=getattr(meta, "error_code", None),
                error_message=getattr(meta, "error_message", None),
            )
    if errs:
        return AgentLLMDiagnostics(
            agent=agent_label,
            operation=agent_label,
            error_code=errs[0].code,
            error_message=errs[0].message,
        )
    return None


def _compute_workflow_and_completeness(
    *,
    availabilities: tuple[SectionAvailability, ...],
    phase2_status: StrategicStatus,
) -> tuple[OverallWorkflowStatus, EvaluationCompleteness]:
    """Deterministically derive overall workflow status and completeness."""
    full_count = sum(1 for a in availabilities if a == "available")
    usable_count = sum(1 for a in availabilities if a in ("available", "partial"))
    insufficient_count = sum(1 for a in availabilities if a == "insufficient_evidence")
    failed_count = sum(1 for a in availabilities if a in ("failed", "malformed"))

    if full_count == 6:
        return "succeeded", "complete"

    if usable_count == 0:
        if insufficient_count > 0 and (
            failed_count == 0 or phase2_status == StrategicStatus.INSUFFICIENT_EVIDENCE
        ):
            return "insufficient_evidence", "insufficient"
        return "failed", "failed"

    if usable_count >= 4:
        return "partial", "partial"
    return "partial", "limited"


class FinalEvaluationComposer:
    """Deterministic composer producing `FinalEvaluationResponse` from two-phase graph state."""

    COMPOSER_VERSION = "1.0.0"

    def compose(
        self,
        graph_state: Mapping[str, Any],
        *,
        generated_at: datetime | None = None,
    ) -> FinalEvaluationResponse:
        """Compose a complete, provenance-preserving evaluation from compiled graph state.

        Never invokes any agent, LLM, or search provider. Safe against partial,
        failed, insufficient, or malformed agent outputs.
        """
        if not isinstance(graph_state, Mapping):
            raise TypeError("graph_state must be a mapping representing OrchestrationGraphState.")

        composer_errors: list[ComposerError] = []
        malformed_outputs: list[str] = []

        # 1. Extract submission/input metadata without inventing missing fields.
        raw_sub = graph_state.get("submission")
        submission = raw_sub if isinstance(raw_sub, StartupSubmission) else None
        run_id = (
            submission.run_id
            if submission is not None
            else str(graph_state.get("run_id") or "unknown-run")
        )
        idea = (
            submission.idea
            if submission is not None
            else str(graph_state.get("idea") or "Startup idea unavailable")
        )
        target_geography = (
            submission.target_geography
            if submission is not None
            else (
                str(graph_state["target_geography"])
                if graph_state.get("target_geography")
                else None
            )
        )
        target_customer = (
            submission.target_customer
            if submission is not None
            else (
                str(graph_state["target_customer"])
                if graph_state.get("target_customer")
                else None
            )
        )

        # 2. Validate AggregatedResearchBundle and all six concrete agent outputs.
        raw_bundle = graph_state.get("aggregated_research")
        bundle: AggregatedResearchBundle | None = None
        if isinstance(raw_bundle, AggregatedResearchBundle):
            bundle = raw_bundle
        elif raw_bundle is not None:
            malformed_outputs.append(
                "aggregated_research: expected AggregatedResearchBundle, "
                f"got {type(raw_bundle).__name__}."
            )
            composer_errors.append(
                ComposerError(
                    code="malformed_aggregated_research",
                    message="Ignored malformed aggregated_research object in graph state.",
                    section="evidence_and_confidence",
                )
            )

        a1_out, a1_mal = _validate_output(
            raw=graph_state.get("agent1_output"),
            expected_cls=Agent1RunResponse,
            agent_label="agent1",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )
        a2_out, a2_mal = _validate_output(
            raw=graph_state.get("agent2_output"),
            expected_cls=MarketAnalysisResponse,
            agent_label="agent2",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )
        a3_out, a3_mal = _validate_output(
            raw=graph_state.get("agent3_output"),
            expected_cls=CompetitorReport,
            agent_label="agent3",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )
        swot_out, swot_mal = _validate_output(
            raw=graph_state.get("swot_output"),
            expected_cls=SWOTRiskAnalysisResponse,
            agent_label="swot_risk",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )
        mvp_out, mvp_mal = _validate_output(
            raw=graph_state.get("mvp_output"),
            expected_cls=MVPRecommendationResponse,
            agent_label="mvp_recommendation",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )
        gtm_out, gtm_mal = _validate_output(
            raw=graph_state.get("gtm_output"),
            expected_cls=GTMStrategyResponse,
            agent_label="gtm_strategy",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )

        a1_status = _coerce_agent_status(graph_state.get("agent1_status"))
        a2_status = _coerce_agent_status(graph_state.get("agent2_status"))
        a3_status = _coerce_agent_status(graph_state.get("agent3_status"))
        swot_status = _coerce_agent_status(graph_state.get("swot_status"))
        mvp_status = _coerce_agent_status(graph_state.get("mvp_status"))
        gtm_status = _coerce_agent_status(graph_state.get("gtm_status"))

        # 2b. Merge any newly discovered Phase 2 supplemental sources/claims into a
        # non-mutating view of `bundle` so canonical source IDs and provenance auditing
        # include evidence discovered independently by Agents 04, 05, and 06.
        supplemental_records: list[SupplementalResearchRecord] = []
        for p2_out in (swot_out, mvp_out, gtm_out):
            meta = getattr(p2_out, "execution_metadata", None) if p2_out is not None else None
            supp = getattr(meta, "supplemental_research", None) if meta is not None else None
            if isinstance(supp, SupplementalResearchRecord):
                supplemental_records.append(supp)
        if bundle is not None and supplemental_records:
            bundle = merge_supplemental_research_into_bundle(bundle, supplemental_records)

        # 3. Audit strategic evidence references against AggregatedResearchBundle.
        swot_refs, swot_anomalies = audit_strategic_references(
            agent_name="swot_risk", output=swot_out, bundle=bundle
        )
        mvp_refs, mvp_anomalies = audit_strategic_references(
            agent_name="mvp_recommendation", output=mvp_out, bundle=bundle
        )
        gtm_refs, gtm_anomalies = audit_strategic_references(
            agent_name="gtm_strategy", output=gtm_out, bundle=bundle
        )
        all_anomalies: list[ProvenanceReferenceAnomaly] = [
            *swot_anomalies,
            *mvp_anomalies,
            *gtm_anomalies,
        ]

        # 4. Build sections 3–8 (lossless preservation of all six agents).
        idea_section = _build_idea_research_section(
            status=a1_status, output=a1_out, malformed=a1_mal, bundle=bundle
        )
        market_section = _build_market_section(
            status=a2_status, output=a2_out, malformed=a2_mal, bundle=bundle
        )
        comp_section = _build_competitive_section(
            status=a3_status, output=a3_out, malformed=a3_mal, bundle=bundle
        )
        swot_section = _build_swot_section(
            status=swot_status, output=swot_out, malformed=swot_mal, verified_refs=swot_refs
        )
        mvp_section = _build_mvp_section(
            status=mvp_status, output=mvp_out, malformed=mvp_mal, verified_refs=mvp_refs
        )
        gtm_section = _build_gtm_section(
            status=gtm_status, output=gtm_out, malformed=gtm_mal, verified_refs=gtm_refs
        )

        # 5. Build section 9: Cross-agent consistency assessment.
        consistency = detect_cross_agent_consistency(
            market=a2_out,
            competitor=a3_out,
            swot=swot_out,
            mvp=mvp_out,
            gtm=gtm_out,
            bundle=bundle,
            idea_research=a1_out,
        )

        # 6. Compute statuses and completeness deterministically.
        raw_p1_status = graph_state.get("overall_status")
        phase1_status = (
            raw_p1_status if isinstance(raw_p1_status, OrchestrationStatus) else None
        )
        raw_p2_status = graph_state.get("strategic_status")
        phase2_status = (
            raw_p2_status
            if isinstance(raw_p2_status, StrategicStatus)
            else StrategicStatus.NOT_STARTED
        )

        availabilities = (
            idea_section.availability,
            market_section.availability,
            comp_section.availability,
            swot_section.availability,
            mvp_section.availability,
            gtm_section.availability,
        )
        overall_workflow_status, completeness = _compute_workflow_and_completeness(
            availabilities=availabilities,
            phase2_status=phase2_status,
        )
        usable_agents = sum(1 for a in availabilities if a in ("available", "partial"))
        failed_agents_count = sum(1 for a in availabilities if a in ("failed", "malformed"))
        insufficient_agents_count = sum(
            1 for a in availabilities if a == "insufficient_evidence"
        )

        # 7. Build section 10: Evidence & confidence assessment.
        evidence_confidence = build_evidence_confidence_assessment(
            bundle=bundle,
            agent1_output=a1_out,
            agent1_availability=idea_section.availability,
            agent2_output=a2_out,
            agent2_availability=market_section.availability,
            agent3_output=a3_out,
            agent3_availability=comp_section.availability,
            swot_output=swot_out,
            swot_availability=swot_section.availability,
            mvp_output=mvp_out,
            mvp_availability=mvp_section.availability,
            gtm_output=gtm_out,
            gtm_availability=gtm_section.availability,
            anomalies=all_anomalies,
            available_agent_count=usable_agents,
            failed_agent_count=failed_agents_count,
            insufficient_agent_count=insufficient_agents_count,
        )

        # 8. Build section 11: Execution & limitation report.
        node_timings = (
            dict(graph_state["node_timings_ms"])
            if isinstance(graph_state.get("node_timings_ms"), Mapping)
            else {}
        )
        node_attempts = (
            dict(graph_state["node_attempts"])
            if isinstance(graph_state.get("node_attempts"), Mapping)
            else {}
        )
        node_retries = (
            dict(graph_state["node_retries"])
            if isinstance(graph_state.get("node_retries"), Mapping)
            else {}
        )
        budget_exhausted = (
            list(graph_state["budget_exhausted_nodes"])
            if isinstance(graph_state.get("budget_exhausted_nodes"), list)
            else []
        )

        agent_specs = (
            (
                "agent1",
                NODE_AGENT1,
                "phase1_research",
                a1_status,
                idea_section.availability,
                _coerce_errors(graph_state.get("agent1_errors")),
                idea_section.coverage_and_limitations,
            ),
            (
                "agent2",
                NODE_AGENT2,
                "phase1_research",
                a2_status,
                market_section.availability,
                _coerce_errors(graph_state.get("agent2_errors")),
                market_section.assumptions_and_limitations,
            ),
            (
                "agent3",
                NODE_AGENT3,
                "phase1_research",
                a3_status,
                comp_section.availability,
                _coerce_errors(graph_state.get("agent3_errors")),
                comp_section.search_and_evidence_limitations,
            ),
            (
                "swot_risk",
                NODE_SWOT,
                "phase2_strategic",
                swot_status,
                swot_section.availability,
                _coerce_errors(graph_state.get("swot_errors")),
                swot_section.limitations,
            ),
            (
                "mvp_recommendation",
                NODE_MVP,
                "phase2_strategic",
                mvp_status,
                mvp_section.availability,
                _coerce_errors(graph_state.get("mvp_errors")),
                mvp_section.limitations,
            ),
            (
                "gtm_strategy",
                NODE_GTM,
                "phase2_strategic",
                gtm_status,
                gtm_section.availability,
                _coerce_errors(graph_state.get("gtm_errors")),
                gtm_section.limitations,
            ),
        )

        research_diagnostics_by_agent: dict[str, AgentResearchDiagnostics] = {
            "agent1": _build_agent1_research_diagnostics(a1_out),
            "agent2": _build_agent2_research_diagnostics(a2_out),
            "agent3": _build_agent3_research_diagnostics(a3_out),
            "swot_risk": _build_phase2_research_diagnostics("swot_risk", swot_out),
            "mvp_recommendation": _build_phase2_research_diagnostics(
                "mvp_recommendation", mvp_out
            ),
            "gtm_strategy": _build_phase2_research_diagnostics("gtm_strategy", gtm_out),
        }
        market_evidence_exclusions = _build_market_evidence_exclusions(a2_out, bundle)
        phase2_outputs_by_label: dict[
            str,
            SWOTRiskAnalysisResponse | MVPRecommendationResponse | GTMStrategyResponse | None,
        ] = {
            "swot_risk": swot_out,
            "mvp_recommendation": mvp_out,
            "gtm_strategy": gtm_out,
        }
        llm_diagnostics_by_agent: dict[str, AgentLLMDiagnostics] = {}

        agent_records: list[AgentExecutionRecord] = []
        skipped_agents: list[str] = []
        insufficient_agents: list[str] = []
        partial_agents: list[str] = []
        failed_agents: list[str] = []
        exec_limitations: list[str] = []

        for label, node_key, phase, st, avail, errs, lims in agent_specs:
            retry_rec = node_retries.get(node_key)
            retries_val = (
                int(retry_rec.get("retries", 0))
                if isinstance(retry_rec, Mapping)
                and isinstance(retry_rec.get("retries"), int)
                else 0
            )
            attempts_val = (
                int(node_attempts[node_key])
                if isinstance(node_attempts.get(node_key), int)
                else 0
            )
            timing_val = (
                int(node_timings[node_key])
                if isinstance(node_timings.get(node_key), int)
                else None
            )
            agent_research_diag = research_diagnostics_by_agent.get(label)
            agent_llm_diag = (
                _build_phase2_llm_diagnostics(label, phase2_outputs_by_label.get(label), errs)
                if phase == "phase2_strategic"
                else _build_phase1_llm_diagnostics(
                    label,
                    a1_out=a1_out,
                    a2_out=a2_out,
                    a3_out=a3_out,
                    errs=errs,
                    a1_failed_attempts=graph_state.get("agent1_llm_attempt_details") or (),
                )
            )
            if agent_llm_diag is not None:
                llm_diagnostics_by_agent[label] = agent_llm_diag
            record_limitations = list(lims)
            if phase == "phase2_strategic":
                record_limitations = [
                    (
                        f"Upstream Phase 1 dependency note: {item}"
                        if item.startswith(("Agent 1 ", "Agent 2 ", "Agent 3 "))
                        and "execution did not succeed" in item
                        else item
                    )
                    for item in record_limitations
                ]
            agent_records.append(
                AgentExecutionRecord(
                    agent=label,
                    phase=phase,  # type: ignore[arg-type]
                    status=st,
                    availability=avail,
                    attempts=attempts_val,
                    retries=retries_val,
                    timing_ms=timing_val,
                    errors=errs,
                    limitations=record_limitations,
                    research_diagnostics=agent_research_diag,
                    llm_diagnostics=agent_llm_diag,
                )
            )
            if st == AgentStatus.SKIPPED:
                skipped_agents.append(label)
            if avail == "insufficient_evidence":
                insufficient_agents.append(label)
            if avail == "partial":
                partial_agents.append(label)
            if avail in ("failed", "malformed"):
                failed_agents.append(label)
            if avail == "unavailable" and st != AgentStatus.SKIPPED:
                malformed_outputs.append(f"{label}: output missing from graph state.")
            for err in errs:
                exec_limitations.append(f"{label} ({err.code}): {err.message}")

        if budget_exhausted:
            exec_limitations.append(
                f"Workflow deadline/budget exhausted at node(s): {', '.join(budget_exhausted)}."
            )

        composer_status: ComposerExecutionStatus = (
            "partial" if composer_errors else "succeeded"
        )

        workflow_timed_out = bool(budget_exhausted) or (
            overall_workflow_status == "failed"
            and any(
                err.code in ("timeout", "llm_timeout")
                for rec in agent_records
                for err in rec.errors
            )
        )

        execution_report = ExecutionLimitationReport(
            agent_records=agent_records,
            timed_out=workflow_timed_out,
            timed_out_or_budget_exhausted_nodes=budget_exhausted,
            skipped_agents=skipped_agents,
            insufficient_evidence_agents=insufficient_agents,
            partial_agents=partial_agents,
            failed_agents=failed_agents,
            malformed_or_missing_outputs=_dedupe(malformed_outputs),
            provider_and_execution_limitations=_dedupe(exec_limitations),
            composer_errors=composer_errors,
            node_timings_ms=node_timings,
            node_attempts=node_attempts,
            node_retries=node_retries,
            research_operations_by_agent=research_diagnostics_by_agent,
            market_evidence_exclusions=market_evidence_exclusions,
            llm_diagnostics_by_agent=llm_diagnostics_by_agent,
        )

        # 9. Build section 2: Executive summary.
        executive_summary = _build_executive_summary(
            idea=idea,
            target_geography=target_geography,
            idea_section=idea_section,
            market_section=market_section,
            comp_section=comp_section,
            swot_section=swot_section,
            mvp_section=mvp_section,
            gtm_section=gtm_section,
            consistency_issue_count=len(consistency.issues),
        )

        # 10. Build section 1: Evaluation metadata.
        metadata = EvaluationMetadata(
            evaluation_id=f"eval:{run_id}",
            run_id=run_id,
            idea=idea,
            target_geography=target_geography,
            target_customer=target_customer,
            generated_at=generated_at if generated_at is not None else datetime.now(UTC),
            overall_workflow_status=overall_workflow_status,
            phase1_status=phase1_status,
            phase2_status=phase2_status,
            completeness=completeness,
            timed_out=workflow_timed_out,
            composer_status=composer_status,
            composer_version=self.COMPOSER_VERSION,
        )

        return FinalEvaluationResponse(
            metadata=metadata,
            executive_summary=executive_summary,
            idea_research=idea_section,
            market_assessment=market_section,
            competitive_assessment=comp_section,
            swot_risk_assessment=swot_section,
            mvp_recommendation=mvp_section,
            gtm_strategy=gtm_section,
            cross_agent_consistency=consistency,
            evidence_and_confidence=evidence_confidence,
            execution_and_limitations=execution_report,
        )


__all__ = ["FinalEvaluationComposer"]
