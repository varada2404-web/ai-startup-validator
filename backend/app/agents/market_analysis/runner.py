"""End-to-end orchestration runner for Agent 2 — Market Analysis Agent."""

from __future__ import annotations

import inspect
import threading
from typing import Any

from app.agents.market_analysis.analyzer import MarketEvidenceAnalyzer
from app.agents.market_analysis.evidence_extractor import MarketEvidenceExtractor
from app.agents.market_analysis.market_sizer import MarketSizer
from app.agents.market_analysis.query_planner import MarketQueryPlanner
from app.agents.market_analysis.schemas import (
    ConfidenceLevel,
    EvidenceReliability,
    MarketAnalysisExecutionMetadata,
    MarketAnalysisRequest,
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketEvidenceItem,
    MarketGrowth,
    MarketQueryCategory,
    MarketQueryPlan,
    MarketResearchRecoveryMetadata,
    MarketSearchQueryOutcome,
    MarketSearchReport,
    MarketSizeBreakdown,
    NumericMetricType,
)
from app.agents.market_analysis.search_executor import MarketSearchExecutor
from app.providers.llm_budget import remaining_llm_budget
from app.providers.llm_router import LLMExecutionMetadata, LLMFallbackService
from app.providers.tavily import TavilyProvider


def _dedupe_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _compute_confidence(
    *,
    evidence: list[MarketEvidenceItem],
    market_size: MarketSizeBreakdown,
    market_growth: MarketGrowth,
    search_degraded: bool,
    llm_degraded: bool,
) -> ConfidenceLevel:
    """Deterministically score overall confidence based on evidence coverage and consistency."""
    if not evidence:
        return ConfidenceLevel.LOW

    high_trust_count = sum(
        1
        for item in evidence
        if item.reliability
        in {EvidenceReliability.OFFICIAL_STATISTICS, EvidenceReliability.INDUSTRY_REPORT}
    )
    has_tam = market_size.tam.value is not None
    has_sam = market_size.sam.value is not None
    has_growth = market_growth.cagr is not None or market_growth.historical_growth_rate is not None
    has_discrepancies = bool(market_size.discrepancies or market_growth.discrepancies)

    score = 0
    if len(evidence) >= 5:
        score += 2
    elif len(evidence) >= 2:
        score += 1

    if high_trust_count >= 2:
        score += 2
    elif high_trust_count >= 1:
        score += 1

    if has_tam:
        score += 2
    if has_sam:
        score += 1
    if has_growth:
        score += 1

    if search_degraded:
        score -= 1
    if llm_degraded:
        score -= 1
    if has_discrepancies:
        score -= 1

    if score >= 6 and not search_degraded and not llm_degraded:
        return ConfidenceLevel.HIGH
    if score >= 3:
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW


def _determine_status(
    *,
    search_report: MarketSearchReport,
    evidence: list[MarketEvidenceItem],
    market_size: MarketSizeBreakdown,
    llm_degraded: bool,
    search_degraded: bool,
) -> MarketAnalysisStatus:
    if search_report.failed_queries > 0 and (
        search_report.successful_queries == 0 or not evidence
    ):
        return MarketAnalysisStatus.FAILED
    if search_degraded or llm_degraded or not evidence or market_size.tam.value is None:
        return MarketAnalysisStatus.PARTIAL
    return MarketAnalysisStatus.COMPLETED


_MAX_RECOVERY_QUERIES = 3


def _recovery_reason(report: MarketSearchReport) -> tuple[str | None, list[MarketQueryCategory]]:
    """Return why another bounded search round is useful and which categories to target."""
    if any(error.error_type in {"auth_error", "config_error"} for error in report.errors):
        return None, []

    if report.missing_categories:
        reason = "planned_categories_without_retrieved_sources"
        categories = list(report.missing_categories)
    elif not report.hits:
        reason = "no_retainable_sources"
        categories = list(dict.fromkeys(outcome.category for outcome in report.query_outcomes))
    elif report.queries_with_results and not any(
        outcome.potentially_useful_result_count > 0
        for outcome in report.query_outcomes
        if outcome.outcome == "results"
    ):
        reason = "no_results_with_descriptive_source_content"
        categories = list(
            dict.fromkeys(
                outcome.category
                for outcome in report.query_outcomes
                if outcome.outcome == "results"
            )
        )
    elif any(outcome.outcome == "no_results" for outcome in report.query_outcomes):
        reason = "planned_queries_returned_no_results"
        categories = list(
            dict.fromkeys(
                outcome.category
                for outcome in report.query_outcomes
                if outcome.outcome == "no_results"
            )
        )
    elif report.duplicate_result_ratio >= 0.5:
        reason = "duplicate_heavy_retrieval"
        categories = list(dict.fromkeys(outcome.category for outcome in report.query_outcomes))
    elif report.deduplicated_results_count <= 1 and report.raw_results_count > 0:
        reason = "very_low_unique_source_coverage"
        categories = list(dict.fromkeys(outcome.category for outcome in report.query_outcomes))
    else:
        return None, []

    return reason, categories


def _evidence_gap_recovery_reason(
    evidence: list[MarketEvidenceItem],
    *,
    target_geography: str,
) -> tuple[str | None, list[MarketQueryCategory]]:
    """Detect evidence-level gaps (geography, reliability, bottom-up inputs, conflicts)."""
    if not evidence:
        return None, []

    target_cf = target_geography.strip().casefold()
    credible_tiers = {
        EvidenceReliability.OFFICIAL_STATISTICS,
        EvidenceReliability.INDUSTRY_REPORT,
    }
    size_facts = [
        (item, fact)
        for item in evidence
        for fact in item.numeric_facts
        if fact.metric_type == NumericMetricType.MARKET_SIZE
        and fact.normalized_value is not None
        and fact.normalized_value > 0
    ]
    credible_sizes = [
        (item, fact) for item, fact in size_facts if item.reliability in credible_tiers
    ]
    customer_counts = [
        fact
        for item in evidence
        for fact in item.numeric_facts
        if fact.metric_type == NumericMetricType.CUSTOMER_COUNT
    ]
    pricing_facts = [
        fact
        for item in evidence
        for fact in item.numeric_facts
        if fact.metric_type
        in {
            NumericMetricType.SPENDING_OR_ARPU,
            NumericMetricType.SUBSCRIPTION_PRICE,
            NumericMetricType.WILLINGNESS_TO_PAY,
        }
    ]

    # 1. Global market size found, but target-country market size is missing.
    if target_cf != "global":
        has_global_size = any(
            (fact.geography or "").strip().casefold() == "global" for _, fact in size_facts
        )
        has_target_size = any(
            (fact.geography or "").strip().casefold() == target_cf for _, fact in size_facts
        )
        if has_global_size and not has_target_size:
            return (
                "global_only_missing_target_country_market_size",
                [
                    MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE,
                    MarketQueryCategory.OFFICIAL_STATISTICS,
                ],
            )

    # 2. Only unverified or unspecified-geography market-size figures exist.
    if size_facts and not credible_sizes:
        return (
            "unverified_market_size_evidence_needs_authoritative_sources",
            [
                MarketQueryCategory.OFFICIAL_STATISTICS,
                MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE,
            ],
        )

    # 3. Conflicting credible market-size figures (>=1.5x spread) need authoritative reconciliation.
    if len(credible_sizes) >= 2:
        vals = [fact.normalized_value for _, fact in credible_sizes if fact.normalized_value]
        if vals and min(vals) > 0 and (max(vals) / min(vals)) >= 1.5:
            return (
                "conflicting_market_size_estimates",
                [
                    MarketQueryCategory.OFFICIAL_STATISTICS,
                    MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE,
                ],
            )

    # 4. Customer population present but pricing/ARPU missing -> search pricing benchmarks.
    if customer_counts and not pricing_facts:
        return (
            "customer_population_present_missing_pricing_benchmarks",
            [MarketQueryCategory.MARKET_DEMAND],
        )

    # 5. Market size present but customer population missing -> search customer count statistics.
    if size_facts and not customer_counts:
        return (
            "market_value_present_missing_customer_population",
            [
                MarketQueryCategory.CUSTOMER_SEGMENTS,
                MarketQueryCategory.OFFICIAL_STATISTICS,
            ],
        )

    return None, []


class MarketAnalysisRunner:
    """Coordinates the full multi-step research and deterministic sizing workflow for Agent 2."""

    def __init__(
        self,
        *,
        llm_service: LLMFallbackService | None = None,
        tavily_provider: TavilyProvider | None = None,
        query_planner: MarketQueryPlanner | None = None,
        search_executor: MarketSearchExecutor | None = None,
        evidence_extractor: MarketEvidenceExtractor | None = None,
        market_sizer: MarketSizer | None = None,
        analyzer: MarketEvidenceAnalyzer | None = None,
    ) -> None:
        self._llm_service = llm_service
        self._tavily_provider = tavily_provider
        self._query_planner = query_planner or MarketQueryPlanner(llm_service=llm_service)
        self._search_executor = search_executor or MarketSearchExecutor(
            tavily_provider=tavily_provider
        )
        self._evidence_extractor = evidence_extractor or MarketEvidenceExtractor()
        self._market_sizer = market_sizer or MarketSizer()
        self._analyzer = analyzer or MarketEvidenceAnalyzer(llm_service=llm_service)

    def run(
        self,
        request: MarketAnalysisRequest | dict[str, Any],
        *,
        stop_event: threading.Event | None = None,
    ) -> MarketAnalysisResponse:
        """Execute Agent 2 end-to-end and return a validated MarketAnalysisResponse."""
        validated_request = (
            request
            if isinstance(request, MarketAnalysisRequest)
            else MarketAnalysisRequest.model_validate(request)
        )

        reset_attempts = getattr(self._query_planner, "reset_attempt_details", None)
        if callable(reset_attempts):
            reset_attempts()

        limitations: list[str] = []
        llm_calls: dict[str, LLMExecutionMetadata] = {}
        llm_degraded = False

        # Step 1: Identify market context
        market_overview, id_meta, id_limitations = self._query_planner.identify_market(
            validated_request
        )
        if id_meta is not None:
            llm_calls["market_identification"] = id_meta
        else:
            llm_degraded = True
        limitations.extend(id_limitations)

        # Step 2: Plan multi-angle market research queries
        query_plan, plan_meta, plan_limitations = self._query_planner.plan_queries(
            validated_request,
            market_overview,
        )
        if plan_meta is not None:
            llm_calls["query_planning"] = plan_meta
        else:
            llm_degraded = True
        limitations.extend(plan_limitations)

        # Step 3: Execute Tavily web searches with graceful failure isolation
        exec_kwargs: dict[str, object] = {
            "max_results_per_query": validated_request.max_results_per_query,
            "search_depth": validated_request.search_depth,
        }
        if stop_event is not None and "stop_event" in inspect.signature(
            self._search_executor.execute
        ).parameters:
            exec_kwargs["stop_event"] = stop_event
        search_report = self._search_executor.execute(query_plan, **exec_kwargs)
        initial_search_report = search_report
        recovery_metadata = MarketResearchRecoveryMetadata(considered=True)
        auth_or_config_failure = any(
            error.error_type in {"auth_error", "config_error"} for error in search_report.errors
        )
        if auth_or_config_failure:
            recovery_metadata.skip_reason = "authentication_or_configuration_failure"
        else:
            trigger_reason, recovery_categories = _recovery_reason(search_report)
            if trigger_reason is None and not getattr(
                self._tavily_provider, "is_demo_provider", False
            ):
                preliminary_evidence = self._evidence_extractor.extract(
                    search_report,
                    target_geography=validated_request.target_geography,
                )
                trigger_reason, recovery_categories = _evidence_gap_recovery_reason(
                    preliminary_evidence,
                    target_geography=validated_request.target_geography,
                )
            if trigger_reason is None:
                recovery_metadata.skip_reason = "initial_retrieval_adequate"
            else:
                recovery_metadata.trigger_reason = trigger_reason
                search_timeout = (
                    self._search_executor.configured_search_timeout_seconds()
                )
                remaining_budget = remaining_llm_budget()
                if remaining_budget is not None and remaining_budget < search_timeout:
                    recovery_metadata.skip_reason = (
                        "insufficient_workflow_budget_for_search_timeout"
                    )
                else:
                    planned_recovery, recovery_llm_meta, recovery_limitations = (
                        self._query_planner.plan_recovery_queries(
                            validated_request,
                            market_overview,
                            recovery_categories,
                            [query.query for query in query_plan.queries],
                            max_queries=_MAX_RECOVERY_QUERIES,
                        )
                    )
                    limitations.extend(recovery_limitations)
                    if recovery_llm_meta is not None:
                        llm_calls["query_recovery"] = recovery_llm_meta
                    else:
                        llm_degraded = True
                    recovery_metadata.queries_planned = len(planned_recovery)
                    recovery_metadata.categories_addressed = list(
                        dict.fromkeys(query.category for query in planned_recovery)
                    )
                    recovery_metadata.query_outcomes = [
                        MarketSearchQueryOutcome(
                            query=query.query,
                            category=query.category,
                            outcome="not_executed",
                        )
                        for query in planned_recovery
                    ]
                    if not planned_recovery:
                        recovery_metadata.skip_reason = "no_distinct_recovery_queries_available"
                    else:
                        remaining_budget = remaining_llm_budget()
                        if remaining_budget is None:
                            allowed_queries = _MAX_RECOVERY_QUERIES
                        else:
                            allowed_queries = min(
                                _MAX_RECOVERY_QUERIES,
                                int(remaining_budget // search_timeout),
                            )
                        if allowed_queries <= 0:
                            recovery_metadata.skip_reason = (
                                "insufficient_workflow_budget_after_query_planning"
                            )
                        else:
                            planned_recovery = planned_recovery[:allowed_queries]
                            recovery_metadata.queries_planned = len(planned_recovery)
                            recovery_metadata.categories_addressed = list(
                                dict.fromkeys(query.category for query in planned_recovery)
                            )
                            recovery_plan = MarketQueryPlan(
                                market_overview=market_overview,
                                queries=planned_recovery,
                            )
                            rec_kwargs: dict[str, object] = {
                                "max_results_per_query": validated_request.max_results_per_query,
                                "search_depth": validated_request.search_depth,
                                "prior_report": initial_search_report,
                            }
                            if stop_event is not None and "stop_event" in inspect.signature(
                                self._search_executor.execute
                            ).parameters:
                                rec_kwargs["stop_event"] = stop_event
                            if stop_event is not None and stop_event.is_set():
                                recovery_metadata.stop_reason = "cancelled_by_stop_event"
                            else:
                                search_report = self._search_executor.execute(
                                    recovery_plan,
                                    **rec_kwargs,
                                )
                            recovery_metadata.triggered = True
                            recovery_metadata.queries_executed = max(
                                0,
                                search_report.total_queries_executed
                                - initial_search_report.total_queries_executed,
                            )
                            recovery_metadata.query_outcomes = search_report.query_outcomes[
                                -len(planned_recovery):
                            ]
                            recovery_queries = {query.query for query in planned_recovery}
                            recovery_metadata.search_errors = [
                                error
                                for error in search_report.errors
                                if error.query in recovery_queries
                            ]
                            if any(
                                error.error_type in {"auth_error", "config_error"}
                                for error in recovery_metadata.search_errors
                            ):
                                recovery_metadata.stop_reason = (
                                    "authentication_or_configuration_failure"
                                )
                            elif recovery_metadata.queries_executed < len(planned_recovery):
                                recovery_metadata.stop_reason = (
                                    "insufficient_workflow_budget_before_next_search"
                                )
                            else:
                                recovery_metadata.stop_reason = "bounded_recovery_round_completed"
                            recovery_metadata.failed_queries = sum(
                                outcome.outcome == "failed"
                                for outcome in recovery_metadata.query_outcomes
                            )
                            recovery_metadata.raw_results_count = (
                                search_report.latest_round_raw_results_count
                            )
                            recovery_metadata.unique_additional_results_count = (
                                search_report.latest_round_unique_sources_count
                            )
                            recovery_metadata.newly_added_sources_count = (
                                search_report.latest_round_new_sources_count
                            )
                            recovery_metadata.duplicate_sources_count = (
                                search_report.latest_round_duplicate_results_count
                            )
                            recovery_metadata.coverage_improved = bool(
                                set(search_report.retrieved_categories)
                                - set(initial_search_report.retrieved_categories)
                            )
                            if not recovery_metadata.newly_added_sources_count:
                                limitations.append(
                                    "Retrieval recovery added no new canonical sources; initial "
                                    "evidence and market-sizing eligibility were preserved."
                                )
        if recovery_metadata.skip_reason not in {None, "initial_retrieval_adequate"}:
            limitations.append(
                "Bounded retrieval recovery was skipped: "
                f"{recovery_metadata.skip_reason.replace('_', ' ')}."
            )
        search_degraded = search_report.failed_queries > 0
        if search_report.failed_queries > 0:
            if search_report.successful_queries == 0:
                limitations.append(
                    f"All {search_report.total_queries_executed} executed web search queries "
                    "failed; no external market evidence could be retrieved."
                )
            else:
                limitations.append(
                    f"{search_report.failed_queries} of {search_report.total_queries_executed} "
                    "web search queries failed; market coverage may be incomplete."
                )
            for err in search_report.errors[:3]:
                limitations.append(
                    f"Search failure ({err.category.value}, {err.error_type}): {err.message}"
                )

        # Step 4: Extract structured evidence & numeric facts deterministically
        evidence = self._evidence_extractor.extract(
            search_report,
            target_geography=validated_request.target_geography,
        )

        # Step 5: Perform deterministic Python TAM/SAM/SOM & growth calculations
        market_size = self._market_sizer.estimate_from_evidence(
            evidence,
            target_geography=validated_request.target_geography,
            preferred_currency=validated_request.currency,
            pricing_hint_annual=validated_request.pricing_hint_annual,
        )
        base_growth = self._market_sizer.extract_growth_metrics(evidence)

        limitations.extend(market_size.discrepancies)
        limitations.extend(base_growth.discrepancies)
        for label, est in (
            ("TAM", market_size.tam),
            ("SAM", market_size.sam),
            ("SOM", market_size.som),
        ):
            if est.value is None and est.unavailable_reason:
                limitations.append(f"{label} unavailable: {est.unavailable_reason}")

        # Step 6: Synthesize qualitative insights grounded strictly in retrieved evidence
        synthesis = self._analyzer.analyze(
            request=validated_request,
            market_overview=market_overview,
            evidence=evidence,
            market_size=market_size,
            market_growth=base_growth,
        )
        if synthesis.llm_metadata is not None:
            llm_calls["evidence_analysis"] = synthesis.llm_metadata
        if synthesis.llm_degraded:
            llm_degraded = True
        limitations.extend(synthesis.limitations)

        if evidence:
            if getattr(self._tavily_provider, "is_demo_provider", False):
                limitations.append(
                    "DEMO MODE: Evidence items and source URLs are synthetic local placeholders; "
                    "no live market research was performed and no market conclusions are supported."
                )
            else:
                limitations.append(
                    "Web search results retrieved via Tavily are not independently verified; "
                    "all numeric baselines should be audited against primary reports."
                )

        # Merge deterministic growth figures with evidence-grounded trends
        growth_source_ids = list(base_growth.source_ids)
        for trend in synthesis.trends:
            for sid in trend.source_ids:
                if sid not in growth_source_ids:
                    growth_source_ids.append(sid)

        market_growth = MarketGrowth(
            historical_growth_rate=base_growth.historical_growth_rate,
            cagr=base_growth.cagr,
            forecast_period=base_growth.forecast_period,
            trends=synthesis.trends,
            source_ids=growth_source_ids,
            discrepancies=base_growth.discrepancies,
        )

        status = _determine_status(
            search_report=search_report,
            evidence=evidence,
            market_size=market_size,
            llm_degraded=llm_degraded,
            search_degraded=search_degraded,
        )
        overall_confidence = _compute_confidence(
            evidence=evidence,
            market_size=market_size,
            market_growth=market_growth,
            search_degraded=search_degraded,
            llm_degraded=llm_degraded,
        )

        from app.agents.market_analysis.schemas import (
            MarketEvidenceDiagnosticsSummary,
            NumericMetricType,
        )
        from app.providers.llm_router import LLMProviderAttemptDetail

        facts_by_tier: dict[str, int] = {}
        explicit_geo = 0
        inherited_geo = 0
        unspecified_geo = 0
        total_ms_facts = 0
        normalizations: list[str] = []
        for item in evidence:
            tier_key = getattr(item, "publisher_tier", "tier_4")
            for fact in item.numeric_facts:
                if fact.metric_type != NumericMetricType.MARKET_SIZE:
                    continue
                total_ms_facts += 1
                facts_by_tier[tier_key] = facts_by_tier.get(tier_key, 0) + 1
                origin = getattr(fact, "geography_origin", "unspecified")
                if origin == "explicit_in_fact":
                    explicit_geo += 1
                elif origin == "inherited_from_page_title":
                    inherited_geo += 1
                else:
                    unspecified_geo += 1
                if fact.normalized_value is not None and len(normalizations) < 20:
                    raw_lbl = (
                        fact.raw_value_text
                        or f"{fact.currency or ''} {fact.value} {fact.unit}".strip()
                    )
                    norm_lbl = (
                        f"{raw_lbl} -> {fact.normalized_value:,.0f} "
                        f"{fact.currency or fact.unit}"
                    ).strip()
                    if norm_lbl not in normalizations:
                        normalizations.append(norm_lbl)

        eligible_calc_count = 0
        excluded_by_reason: dict[str, int] = {}
        incompatible_defs: list[str] = []
        for entry in market_size.estimation_inputs:
            if entry.role != NumericMetricType.MARKET_SIZE.value:
                continue
            te = getattr(entry, "tier_eligibility", None)
            if te is not None and (te.tam_eligible or te.sam_eligible or te.som_eligible):
                eligible_calc_count += 1
            else:
                reason_key = (
                    entry.exclusion_code.value
                    if entry.exclusion_code is not None
                    else (entry.exclusion_reason or "excluded")
                )
                excluded_by_reason[reason_key] = excluded_by_reason.get(reason_key, 0) + 1
                if (
                    entry.exclusion_code is not None
                    and entry.exclusion_code.value == "MARKET_DEFINITION_MISMATCH"
                    and entry.market_definition
                    and entry.market_definition not in incompatible_defs
                ):
                    incompatible_defs.append(entry.market_definition)

        market_evidence_diag = MarketEvidenceDiagnosticsSummary(
            total_market_size_facts_extracted=total_ms_facts,
            facts_by_reliability_tier=facts_by_tier,
            explicit_geography_facts=explicit_geo,
            inherited_geography_facts=inherited_geo,
            unspecified_geography_facts=unspecified_geo,
            eligible_for_calculation_facts=eligible_calc_count,
            excluded_by_reason=excluded_by_reason,
            incompatible_market_definitions=incompatible_defs,
            currency_and_unit_normalizations=normalizations,
        )

        collected_attempts: list[LLMProviderAttemptDetail] = []
        planner_attempts = getattr(self._query_planner, "last_attempt_details", None)
        if isinstance(planner_attempts, dict):
            for op_name in ("market_identification", "query_planning", "query_recovery"):
                for item in planner_attempts.get(op_name, ()):
                    if isinstance(item, dict):
                        collected_attempts.append(LLMProviderAttemptDetail.model_validate(item))
        else:
            for op_name in ("market_identification", "query_planning", "query_recovery"):
                meta = llm_calls.get(op_name)
                if meta is not None:
                    for item in meta.attempt_details:
                        collected_attempts.append(
                            LLMProviderAttemptDetail.model_validate(
                                {**item, "operation": item.get("operation") or op_name}
                            )
                        )
        for item in getattr(synthesis, "attempt_details", ()) or ():
            if isinstance(item, dict):
                collected_attempts.append(
                    LLMProviderAttemptDetail.model_validate(
                        {**item, "operation": item.get("operation") or "evidence_analysis"}
                    )
                )

        execution_metadata = MarketAnalysisExecutionMetadata(
            queries_planned=search_report.total_queries_planned,
            queries_executed=search_report.total_queries_executed,
            successful_queries=search_report.successful_queries,
            failed_queries=search_report.failed_queries,
            raw_results_count=search_report.raw_results_count,
            deduplicated_results_count=search_report.deduplicated_results_count,
            queries_with_results=search_report.queries_with_results,
            queries_without_results=search_report.queries_without_results,
            duplicate_results_count=search_report.duplicate_results_count,
            duplicate_result_ratio=search_report.duplicate_result_ratio,
            retrieved_categories=search_report.retrieved_categories,
            missing_categories=search_report.missing_categories,
            query_outcomes=search_report.query_outcomes,
            recovery=recovery_metadata,
            evidence_items_count=len(evidence),
            llm_calls=llm_calls,
            llm_attempt_details=collected_attempts,
            market_evidence_diagnostics=market_evidence_diag,
            llm_degraded=llm_degraded,
            search_degraded=search_degraded,
        )

        return MarketAnalysisResponse(
            agent="market_analysis",
            status=status,
            idea_id=validated_request.idea_id,
            market_overview=market_overview,
            market_size=market_size,
            market_growth=market_growth,
            customer_analysis=synthesis.customer_analysis,
            industry_opportunities=synthesis.industry_opportunities,
            geographic_opportunities=synthesis.geographic_opportunities,
            evidence=evidence,
            limitations=_dedupe_strings(limitations),
            overall_confidence=overall_confidence,
            execution_metadata=execution_metadata,
        )
