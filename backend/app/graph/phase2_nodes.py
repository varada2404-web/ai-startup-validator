"""LangGraph Phase 2 node adapters: strategic fanout, SWOT/MVP/GTM nodes, and strategic join.

These nodes are independently testable and isolated from the current Phase 1
production graph builder (`backend/app/graph/builder.py`).

Ownership & Concurrency Contract
--------------------------------
- `strategic_fanout`: exclusive sequential owner of `phase2_research_input` and
  initial `strategic_status` transition (`RUNNING`, `INSUFFICIENT_EVIDENCE`, or
  `FAILED`). Builds `Phase2ResearchInput` exactly once via
  `build_phase2_research_input()` so SWOT, MVP, and GTM share the exact same
  immutable object by identity.
- `swot_node`, `mvp_node`, `gtm_node`: parallel-safe single-writer adapters.
  Each node writes ONLY to its own `<agent>_status`, `<agent>_output`, and
  `<agent>_errors` `LastValue` slots plus existing shared metadata reducers
  (`node_timings_ms`, `node_attempts`, `node_retries`, `execution_metadata`,
  `budget_exhausted_nodes`). Never writes `workflow_deadline_monotonic` or any
  Phase 1 state field.
- `strategic_join`: exclusive sequential barrier node reading the three
  strategic branches and deterministically computing `strategic_status` without
  modifying Phase 1 outputs or `overall_status`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal, TypeVar

from app.agents.gtm_strategy import (
    GTMExecutionMetadata,
    GTMStrategyAgent,
    GTMStrategyResponse,
)
from app.agents.mvp_recommendation import (
    MVPExecutionMetadata,
    MVPRecommendationAgent,
    MVPRecommendationResponse,
)
from app.agents.orchestrator.schemas import AgentError, AgentName, AgentStatus
from app.agents.swot_risk import (
    SWOTExecutionMetadata,
    SWOTRiskAgent,
    SWOTRiskAnalysisResponse,
)
from app.graph.contracts import AggregatedResearchBundle, SharedInputContext
from app.graph.grounding import build_phase2_research_input
from app.graph.nodes import (
    _build_retry_record,
    _deadline_update,
    _elapsed_ms,
    _node_observability_update,
    _resolve_deadline,
    _resolve_submission,
    _sleep_bounded_by_deadline,
)
from app.graph.phase2_contracts import Phase2ResearchInput, StrategicAssumption
from app.graph.policies import (
    DEFAULT_EXECUTION_POLICY,
    ErrorCategory,
    GraphExecutionPolicy,
    classify_exception,
    evaluate_retry_eligibility,
    phase2_node_timeout,
    remaining_budget_seconds,
)
from app.graph.routing import (
    NODE_FINAL_EVALUATION,
    NODE_GTM,
    NODE_MVP,
    NODE_STRATEGIC_FANOUT,
    NODE_STRATEGIC_JOIN,
    NODE_SWOT,
)
from app.graph.state import OrchestrationGraphState, StrategicStatus
from app.providers.llm_budget import (
    current_llm_deadline,
    reset_current_llm_deadline,
    set_current_llm_deadline,
)

logger = logging.getLogger(__name__)

Clock = Callable[[], float]
GraphNode = Callable[[OrchestrationGraphState], Awaitable[OrchestrationGraphState]]
ResponseT = TypeVar(
    "ResponseT",
    SWOTRiskAnalysisResponse,
    MVPRecommendationResponse,
    GTMStrategyResponse,
)

_SAFE_STRATEGIC_LABELS: dict[AgentName, str] = {
    AgentName.SWOT_RISK: "SWOT & Risk Analysis",
    AgentName.MVP_RECOMMENDATION: "MVP Recommendation",
    AgentName.GTM_STRATEGY: "Go-to-Market Strategy",
}

_SAFE_ERROR_TEMPLATES: dict[str, str] = {
    "timeout": "{label} timed out within the workflow budget.",
    "llm_timeout": "{label} timed out waiting for the AI provider.",
    "llm_provider_failed": "{label} could not reach the AI provider.",
    "invalid_llm_output": "{label} received malformed structured AI output.",
    "grounding_validation_failed": "{label} output failed evidence grounding validation.",
    "invalid_research_input": "{label} received invalid Phase 2 research input.",
    "missing_phase2_input": "{label} could not run because Phase 2 research input was unavailable.",
    "invalid_response_type": "{label} returned an unexpected response type.",
    "agent_execution_failed": "{label} could not complete.",
}


def _safe_strategic_error(agent: AgentName, raw_code: str | None) -> AgentError:
    """Build a sanitized AgentError without exposing raw exception text or secrets."""
    code = raw_code if isinstance(raw_code, str) and raw_code in _SAFE_ERROR_TEMPLATES else (
        "agent_execution_failed"
    )
    label = _SAFE_STRATEGIC_LABELS.get(agent, agent.value)
    return AgentError(
        agent=agent,
        code=code,
        message=_SAFE_ERROR_TEMPLATES[code].format(label=label),
    )


def _dedupe_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        cleaned = raw.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _short_circuit_response(
    response_cls: type[ResponseT],
    research_input: Phase2ResearchInput,
    *,
    mode: Literal["demo", "live"] = "demo",
) -> ResponseT:
    """Construct a typed insufficient-evidence short-circuit response with zero LLM calls."""
    missing_info = _dedupe_strings(
        [
            "No usable Phase 1 research evidence (sources or claims) was available.",
            *research_input.missing_information,
            *research_input.research_gaps,
        ]
    )
    limitations = _dedupe_strings(
        [
            *research_input.readiness.required_limitations,
            "Short-circuited Phase 2 strategic analysis without invoking an LLM because "
            "no usable Phase 1 evidence exists.",
        ]
    )
    assumptions = [
        StrategicAssumption(
            statement=a,
            rationale="Carried forward from Phase 1 research assumptions.",
        )
        for a in research_input.aggregated_research.assumptions
        if a.strip()
    ]
    common_kwargs: dict[str, Any] = {
        "execution_status": "insufficient_evidence",
        "status": "insufficient_evidence",
        "summary": None,
        "confidence": "insufficient",
        "assumptions": assumptions,
        "missing_information": missing_info,
        "limitations": limitations,
        "available_research_domains": list(research_input.available_domains),
        "missing_research_domains": list(research_input.missing_domains),
    }
    if response_cls is SWOTRiskAnalysisResponse:
        return SWOTRiskAnalysisResponse(
            **common_kwargs,
            execution_metadata=SWOTExecutionMetadata(
                mode=mode,
                short_circuited=True,
                short_circuit_reason="no_usable_research_evidence",
                grounding_passed=True,
            ),
        )
    if response_cls is MVPRecommendationResponse:
        return MVPRecommendationResponse(
            **common_kwargs,
            execution_metadata=MVPExecutionMetadata(
                mode=mode,
                short_circuited=True,
                short_circuit_reason="no_usable_research_evidence",
                grounding_passed=True,
            ),
        )
    return GTMStrategyResponse(
        **common_kwargs,
        execution_metadata=GTMExecutionMetadata(
            mode=mode,
            short_circuited=True,
            short_circuit_reason="no_usable_research_evidence",
            grounding_passed=True,
        ),
    )


def _agent_mode_or_default(agent: Any) -> Literal["demo", "live"]:
    raw = getattr(agent, "mode", "demo")
    return "live" if raw == "live" else "demo"


# ---------------------------------------------------------------------------
# 1. Strategic Fanout Node (Single-Owner Phase2ResearchInput Construction)
# ---------------------------------------------------------------------------


def make_strategic_fanout_node(
    *,
    policy: GraphExecutionPolicy | None = None,
    clock: Clock = time.monotonic,
) -> GraphNode:
    """Create the sequential fanout node constructing `Phase2ResearchInput` once."""
    active_policy = policy or DEFAULT_EXECUTION_POLICY

    async def strategic_fanout(state: OrchestrationGraphState) -> OrchestrationGraphState:
        started = clock()
        workflow_started, deadline, initialized_now = _resolve_deadline(
            state, active_policy, started
        )
        deadline_fields = _deadline_update(workflow_started, deadline, initialized_now)

        aggregated = state.get("aggregated_research")
        if not isinstance(aggregated, AggregatedResearchBundle):
            return {
                **deadline_fields,
                "phase2_research_input": None,
                "strategic_status": StrategicStatus.FAILED,
                "node_timings_ms": {NODE_STRATEGIC_FANOUT: _elapsed_ms(started, clock())},
            }

        try:
            submission = _resolve_submission(state)
            raw_shared = state.get("shared_context")
            shared_ctx = raw_shared if isinstance(raw_shared, SharedInputContext) else None
            phase2_input = build_phase2_research_input(
                submission=submission,
                aggregated_research=aggregated,
                shared_context=shared_ctx,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Failed to construct Phase2ResearchInput in strategic_fanout")
            return {
                **deadline_fields,
                "phase2_research_input": None,
                "strategic_status": StrategicStatus.FAILED,
                "node_timings_ms": {NODE_STRATEGIC_FANOUT: _elapsed_ms(started, clock())},
            }

        elapsed = _elapsed_ms(started, clock())
        remaining = remaining_budget_seconds(deadline, now=clock())
        if remaining <= 0.0 or remaining < active_policy.min_node_budget_seconds:
            return {
                **deadline_fields,
                "phase2_research_input": phase2_input,
                "strategic_status": StrategicStatus.FAILED,
                "budget_exhausted_nodes": [NODE_STRATEGIC_FANOUT],
                "node_timings_ms": {NODE_STRATEGIC_FANOUT: elapsed},
            }

        if not phase2_input.readiness.can_run_strategic_analysis:
            return {
                **deadline_fields,
                "phase2_research_input": phase2_input,
                "strategic_status": StrategicStatus.INSUFFICIENT_EVIDENCE,
                "node_timings_ms": {NODE_STRATEGIC_FANOUT: elapsed},
            }

        return {
            **deadline_fields,
            "phase2_research_input": phase2_input,
            "strategic_status": StrategicStatus.RUNNING,
            "node_timings_ms": {NODE_STRATEGIC_FANOUT: elapsed},
        }

    return strategic_fanout


strategic_fanout_node = make_strategic_fanout_node()


# ---------------------------------------------------------------------------
# 2. Strategic Agent Node Adapters (SWOT, MVP, GTM)
# ---------------------------------------------------------------------------


def _make_strategic_agent_node(
    agent: Any,
    *,
    node_name: str,
    agent_name: AgentName,
    state_prefix: Literal["swot", "mvp", "gtm"],
    response_cls: type[ResponseT],
    policy: GraphExecutionPolicy | None = None,
    clock: Clock = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter_fn: Callable[[], float] | None = None,
) -> GraphNode:
    """Create a parallel-safe Phase 2 node adapter for one strategic agent."""
    active_policy = policy or DEFAULT_EXECUTION_POLICY
    status_key = f"{state_prefix}_status"
    output_key = f"{state_prefix}_output"
    errors_key = f"{state_prefix}_errors"

    async def _strategic_node(state: OrchestrationGraphState) -> OrchestrationGraphState:
        started = clock()
        phase2_input = state.get("phase2_research_input")

        if not isinstance(phase2_input, Phase2ResearchInput):
            return {
                status_key: AgentStatus.FAILED,  # type: ignore[misc]
                output_key: None,  # type: ignore[misc]
                errors_key: [_safe_strategic_error(agent_name, "missing_phase2_input")],  # type: ignore[misc]
                **_node_observability_update(
                    node_name,
                    active_policy,
                    elapsed_ms=_elapsed_ms(started, clock()),
                    attempts=0,
                    retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="missing_phase2_input",
                    ),
                ),
            }

        # Read-only workflow deadline check BEFORE readiness short-circuit so an
        # already-expired workflow deadline is reported as timeout/budget exhaustion
        # rather than misclassified as insufficient research evidence.
        _, workflow_deadline, _ = _resolve_deadline(state, active_policy, started)
        parent_deadline = current_llm_deadline()
        deadline = (
            min(workflow_deadline, parent_deadline)
            if parent_deadline is not None
            else workflow_deadline
        )
        if phase2_node_timeout(
            active_policy, node_name, deadline, now=started
        ) is None:
            return {
                status_key: AgentStatus.FAILED,  # type: ignore[misc]
                output_key: None,  # type: ignore[misc]
                errors_key: [_safe_strategic_error(agent_name, "timeout")],  # type: ignore[misc]
                **_node_observability_update(
                    node_name,
                    active_policy,
                    elapsed_ms=0,
                    attempts=0,
                    retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="workflow_deadline_exhausted",
                    ),
                    budget_exhausted=True,
                ),
            }

        # Insufficient Phase 1 readiness: short-circuit without calling the LLM unless
        # this strategic agent has an independent SharedResearchService attached.
        if (
            not phase2_input.readiness.can_run_strategic_analysis
            and getattr(agent, "_research_service", None) is None
        ):
            short_resp = _short_circuit_response(
                response_cls,
                phase2_input,
                mode=_agent_mode_or_default(agent),
            )
            return {
                status_key: AgentStatus.SKIPPED,  # type: ignore[misc]
                output_key: short_resp,  # type: ignore[misc]
                errors_key: [],  # type: ignore[misc]
                **_node_observability_update(
                    node_name,
                    active_policy,
                    elapsed_ms=_elapsed_ms(started, clock()),
                    attempts=0,
                    retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="no_usable_research_evidence",
                    ),
                ),
            }

        # Rebind the same absolute evaluation deadline for direct graph invocations too.
        # Compiled graph tasks inherit the orchestrator context; this local token is
        # nested and restores that parent value after the node's async work unwinds.
        deadline_token = set_current_llm_deadline(deadline)
        attempts = 0
        retries = 0
        retry_pending = False
        retry_reasons: list[str] = []
        backoff_durations: list[float] = []
        retry_stop_reason: str | None = None
        last_exception: Exception | None = None
        raw_response: Any = None
        budget_exhausted = False
        try:
            while True:
                node_timeout = phase2_node_timeout(
                    active_policy, node_name, deadline, now=clock()
                )
                if node_timeout is None:
                    budget_exhausted = True
                    retry_stop_reason = "workflow_deadline_exhausted"
                    break

                if retry_pending:
                    retries += 1
                    retry_pending = False
                attempts += 1
                try:
                    async with asyncio.timeout(node_timeout):
                        raw_response = await agent.arun(phase2_input)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    last_exception = exc
                    classification = classify_exception(exc)
                    if classification.category == ErrorCategory.CANCELLED:
                        raise asyncio.CancelledError() from exc
                    logger.warning(
                        "Phase 2 strategic node %s attempt %s raised %s (category=%s)",
                        node_name,
                        attempts,
                        type(exc).__name__,
                        classification.category.value,
                        exc_info=True,
                    )
                    decision = evaluate_retry_eligibility(
                        exc,
                        classification,
                        is_sync_node=False,
                        sync_worker_may_be_running=False,
                        retries_used=retries,
                        max_retries=active_policy.max_retries_for_phase2_agent(node_name),
                        policy=active_policy,
                        deadline_monotonic=deadline,
                        now=clock(),
                        jitter_fn=jitter_fn,
                    )
                    if not decision.should_retry:
                        retry_stop_reason = decision.reason
                        remaining_budget = remaining_budget_seconds(deadline, now=clock())
                        budget_exhausted = decision.reason in {
                            "workflow_deadline_exhausted",
                            "insufficient_budget_for_backoff",
                            "insufficient_budget_for_next_attempt",
                        } or remaining_budget <= 0.0
                        break

                    retry_reasons.append(decision.reason)
                    backoff_durations.append(decision.backoff_seconds)
                    slept = await _sleep_bounded_by_deadline(
                        decision.backoff_seconds,
                        deadline,
                        min_budget_seconds=active_policy.min_node_budget_seconds,
                        clock=clock,
                        sleep=sleep,
                    )
                    if not slept:
                        retry_stop_reason = "deadline_exhausted_during_backoff"
                        budget_exhausted = True
                        break
                    if remaining_budget_seconds(deadline, now=clock()) <= 0.0:
                        retry_stop_reason = "deadline_exhausted_during_backoff"
                        budget_exhausted = True
                        break
                    retry_pending = True
                    continue
                else:
                    last_exception = None
                    retry_stop_reason = None
                    break
        finally:
            reset_current_llm_deadline(deadline_token)

        elapsed = _elapsed_ms(started, clock())
        if last_exception is not None or attempts == 0:
            classification = (
                classify_exception(last_exception) if last_exception is not None else None
            )
            safe_code = (
                "timeout"
                if budget_exhausted
                else (classification.safe_code if classification is not None else "timeout")
            )
            return {
                status_key: AgentStatus.FAILED,  # type: ignore[misc]
                output_key: None,  # type: ignore[misc]
                errors_key: [_safe_strategic_error(agent_name, safe_code)],  # type: ignore[misc]
                **_node_observability_update(
                    node_name,
                    active_policy,
                    elapsed_ms=elapsed,
                    attempts=attempts,
                    retry_record=_build_retry_record(
                        attempts=attempts,
                        retries=retries,
                        retry_reasons=retry_reasons,
                        backoff_durations_seconds=backoff_durations,
                        retry_stop_reason=retry_stop_reason or "workflow_deadline_exhausted",
                    ),
                    budget_exhausted=budget_exhausted,
                ),
            }

        if not isinstance(raw_response, response_cls):
            return {
                status_key: AgentStatus.FAILED,  # type: ignore[misc]
                output_key: None,  # type: ignore[misc]
                errors_key: [_safe_strategic_error(agent_name, "invalid_response_type")],  # type: ignore[misc]
                **_node_observability_update(
                    node_name,
                    active_policy,
                    elapsed_ms=elapsed,
                    attempts=attempts,
                    retry_record=_build_retry_record(
                        attempts=attempts,
                        retries=retries,
                        retry_reasons=retry_reasons,
                        backoff_durations_seconds=backoff_durations,
                        retry_stop_reason=retry_stop_reason or "invalid_response_type",
                    ),
                ),
            }

        exec_status = raw_response.execution_status
        if exec_status in ("succeeded", "partial"):
            return {
                status_key: AgentStatus.SUCCEEDED,  # type: ignore[misc]
                output_key: raw_response,  # type: ignore[misc]
                errors_key: [],  # type: ignore[misc]
                **_node_observability_update(
                    node_name,
                    active_policy,
                    elapsed_ms=elapsed,
                    attempts=attempts,
                    retry_record=_build_retry_record(
                        attempts=attempts,
                        retries=retries,
                        retry_reasons=retry_reasons,
                        backoff_durations_seconds=backoff_durations,
                        retry_stop_reason=retry_stop_reason,
                    ),
                ),
            }

        if exec_status == "insufficient_evidence":
            return {
                status_key: AgentStatus.SKIPPED,  # type: ignore[misc]
                output_key: raw_response,  # type: ignore[misc]
                errors_key: [],  # type: ignore[misc]
                **_node_observability_update(
                    node_name,
                    active_policy,
                    elapsed_ms=elapsed,
                    attempts=attempts,
                    retry_record=_build_retry_record(
                        attempts=attempts,
                        retries=retries,
                        retry_reasons=retry_reasons,
                        backoff_durations_seconds=backoff_durations,
                        retry_stop_reason=retry_stop_reason or "returned_insufficient_evidence",
                    ),
                ),
            }

        meta = getattr(raw_response, "execution_metadata", None)
        raw_error_code = getattr(meta, "error_code", None)
        return {
            status_key: AgentStatus.FAILED,  # type: ignore[misc]
            output_key: raw_response,  # type: ignore[misc]
            errors_key: [_safe_strategic_error(agent_name, raw_error_code)],  # type: ignore[misc]
            **_node_observability_update(
                node_name,
                active_policy,
                elapsed_ms=elapsed,
                attempts=attempts,
                retry_record=_build_retry_record(
                    attempts=attempts,
                    retries=retries,
                    retry_reasons=retry_reasons,
                    backoff_durations_seconds=backoff_durations,
                    retry_stop_reason=retry_stop_reason or "returned_failed_status",
                ),
            ),
        }

    _strategic_node.__name__ = f"{state_prefix}_node"
    return _strategic_node


def make_swot_node(
    swot_agent: SWOTRiskAgent | Any,
    *,
    policy: GraphExecutionPolicy | None = None,
    clock: Clock = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter_fn: Callable[[], float] | None = None,
) -> GraphNode:
    """Create the parallel-safe graph node adapter for `SWOTRiskAgent`."""
    return _make_strategic_agent_node(
        swot_agent,
        node_name=NODE_SWOT,
        agent_name=AgentName.SWOT_RISK,
        state_prefix="swot",
        response_cls=SWOTRiskAnalysisResponse,
        policy=policy,
        clock=clock,
        sleep=sleep,
        jitter_fn=jitter_fn,
    )


def make_mvp_node(
    mvp_agent: MVPRecommendationAgent | Any,
    *,
    policy: GraphExecutionPolicy | None = None,
    clock: Clock = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter_fn: Callable[[], float] | None = None,
) -> GraphNode:
    """Create the parallel-safe graph node adapter for `MVPRecommendationAgent`."""
    return _make_strategic_agent_node(
        mvp_agent,
        node_name=NODE_MVP,
        agent_name=AgentName.MVP_RECOMMENDATION,
        state_prefix="mvp",
        response_cls=MVPRecommendationResponse,
        policy=policy,
        clock=clock,
        sleep=sleep,
        jitter_fn=jitter_fn,
    )


def make_gtm_node(
    gtm_agent: GTMStrategyAgent | Any,
    *,
    policy: GraphExecutionPolicy | None = None,
    clock: Clock = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter_fn: Callable[[], float] | None = None,
) -> GraphNode:
    """Create the parallel-safe graph node adapter for `GTMStrategyAgent`."""
    return _make_strategic_agent_node(
        gtm_agent,
        node_name=NODE_GTM,
        agent_name=AgentName.GTM_STRATEGY,
        state_prefix="gtm",
        response_cls=GTMStrategyResponse,
        policy=policy,
        clock=clock,
        sleep=sleep,
        jitter_fn=jitter_fn,
    )


# ---------------------------------------------------------------------------
# 3. Strategic Join Node (Deterministic Outcome Consolidation)
# ---------------------------------------------------------------------------


def _classify_strategic_branch(
    status: AgentStatus | None,
    output: object,
) -> Literal["succeeded", "partial", "insufficient_evidence", "failed"]:
    """Classify one Phase 2 branch outcome without conflating insufficiency and failure."""
    if status == AgentStatus.SUCCEEDED:
        if output is None:
            return "failed"
        exec_status = getattr(output, "execution_status", None)
        if exec_status == "partial":
            return "partial"
        if exec_status == "insufficient_evidence":
            return "insufficient_evidence"
        if exec_status == "failed":
            return "failed"
        return "succeeded"

    if status == AgentStatus.SKIPPED:
        return "insufficient_evidence"

    return "failed"


def resolve_strategic_status(state: OrchestrationGraphState) -> StrategicStatus:
    """Deterministically compute `StrategicStatus` from the three Phase 2 branches.

    Rules:
    - All 3 full succeeded -> `SUCCEEDED`
    - At least 1 succeeded or partial (with any mix of partial/failed/skipped) -> `PARTIAL`
    - All 3 insufficient evidence (0 failures) -> `INSUFFICIENT_EVIDENCE`
    - Zero usable results and >= 1 failure -> `FAILED`
    """
    outcomes = (
        _classify_strategic_branch(state.get("swot_status"), state.get("swot_output")),
        _classify_strategic_branch(state.get("mvp_status"), state.get("mvp_output")),
        _classify_strategic_branch(state.get("gtm_status"), state.get("gtm_output")),
    )
    succeeded_count = sum(1 for o in outcomes if o == "succeeded")
    partial_count = sum(1 for o in outcomes if o == "partial")
    insufficient_count = sum(1 for o in outcomes if o == "insufficient_evidence")
    failed_count = sum(1 for o in outcomes if o == "failed")

    if succeeded_count == 3:
        return StrategicStatus.SUCCEEDED
    if (succeeded_count + partial_count) > 0:
        return StrategicStatus.PARTIAL
    if failed_count == 0 and insufficient_count == 3:
        return StrategicStatus.INSUFFICIENT_EVIDENCE
    return StrategicStatus.FAILED


def make_strategic_join_node(*, clock: Clock = time.monotonic) -> GraphNode:
    """Create the barrier join node consolidating Phase 2 strategic branch outcomes.

    Preserves all Phase 1 outputs, Phase 1 `overall_status`, and every available
    Phase 2 structured response without fabricating missing results.
    """

    async def strategic_join(state: OrchestrationGraphState) -> OrchestrationGraphState:
        started = clock()
        status = resolve_strategic_status(state)
        return {
            "strategic_status": status,
            "node_timings_ms": {NODE_STRATEGIC_JOIN: _elapsed_ms(started, clock())},
        }

    return strategic_join


strategic_join_node = make_strategic_join_node()


# ---------------------------------------------------------------------------
# 4. Final Evaluation Composer Node (Step 5 — Post-Strategic-Join Barrier)
# ---------------------------------------------------------------------------


def make_final_evaluation_node(
    *,
    composer: Any | None = None,
    clock: Clock = time.monotonic,
) -> GraphNode:
    """Create the deterministic Step 5 final evaluation node running after `strategic_join`.

    Writes ONLY `final_evaluation`, `final_evaluation_status`,
    `final_evaluation_errors`, and `node_timings_ms[NODE_FINAL_EVALUATION]`.
    Never mutates Phase 1 or Phase 2 agent outputs or statuses; if composition
    raises unexpectedly, preserves all six agent results and records a
    distinguishable `ComposerError`.
    """

    async def final_evaluation_composer(
        state: OrchestrationGraphState,
    ) -> OrchestrationGraphState:
        from app.agents.final_evaluation.composer import FinalEvaluationComposer
        from app.agents.final_evaluation.schemas import ComposerError

        started = clock()
        active_composer = composer if composer is not None else FinalEvaluationComposer()
        try:
            composed = active_composer.compose(state)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Final evaluation composer failed; preserving all agent outputs.")
            return {
                "final_evaluation": None,
                "final_evaluation_status": AgentStatus.FAILED,
                "final_evaluation_errors": [
                    ComposerError(
                        code="composer_execution_failed",
                        message=(
                            "Final evaluation composition failed safely without affecting "
                            "completed agent results."
                        ),
                        section="final_evaluation",
                    )
                ],
                "node_timings_ms": {
                    NODE_FINAL_EVALUATION: _elapsed_ms(started, clock()),
                },
            }

        composer_errors = list(composed.execution_and_limitations.composer_errors)
        return {
            "final_evaluation": composed,
            "final_evaluation_status": AgentStatus.SUCCEEDED,
            "final_evaluation_errors": composer_errors,
            "node_timings_ms": {
                NODE_FINAL_EVALUATION: _elapsed_ms(started, clock()),
            },
        }

    return final_evaluation_composer


final_evaluation_node = make_final_evaluation_node()

__all__ = [
    "final_evaluation_node",
    "make_final_evaluation_node",
    "make_gtm_node",
    "make_mvp_node",
    "make_strategic_fanout_node",
    "make_strategic_join_node",
    "make_swot_node",
    "resolve_strategic_status",
    "strategic_fanout_node",
    "strategic_join_node",
]
