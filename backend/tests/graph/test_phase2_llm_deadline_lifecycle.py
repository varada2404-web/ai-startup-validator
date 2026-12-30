"""Offline tests for evaluation-scoped Phase 2 LLM deadline lifecycle."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from app.agents.orchestrator.schemas import StartupSubmission
from app.graph.builder import LangGraphAgentOrchestrator
from app.graph.policies import GraphExecutionPolicy
from app.providers.llm_budget import (
    current_llm_deadline,
    reset_current_llm_deadline,
    set_current_llm_deadline,
)


class _FakeFinalEvaluation:
    def __init__(self, run_id: str) -> None:
        self.metadata = SimpleNamespace(run_id=run_id, evaluation_id=f"eval:{run_id}")


def _orchestrator(clock, graph) -> LangGraphAgentOrchestrator:
    orchestrator = object.__new__(LangGraphAgentOrchestrator)
    orchestrator._topology = "two_phase"
    orchestrator._policy = GraphExecutionPolicy(workflow_timeout_seconds=50.0)
    orchestrator._clock = clock
    orchestrator._graph = graph
    return orchestrator


def _submission(run_id: str) -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="AI inventory forecasting for independent retailers.",
        target_geography="India",
        target_customer="Independent retailers",
    )


@pytest.fixture
def fake_final_evaluation_type(monkeypatch):
    from app.agents.final_evaluation import schemas

    monkeypatch.setattr(schemas, "FinalEvaluationResponse", _FakeFinalEvaluation)


@pytest.mark.asyncio
async def test_run_evaluation_binds_one_workflow_deadline_and_restores_context(
    fake_final_evaluation_type,
):
    loop = asyncio.get_running_loop()
    started = loop.time()
    observed: list[tuple[float, float]] = []

    class _Graph:
        async def ainvoke(self, state: dict[str, Any]):
            observed.append((current_llm_deadline(), state["workflow_deadline_monotonic"]))
            return {"final_evaluation": _FakeFinalEvaluation(state["run_id"])}

    result = await _orchestrator(lambda: started, _Graph()).run_evaluation(
        _submission("deadline-success")
    )

    assert result.metadata.run_id == "deadline-success"
    assert observed[0][0] == observed[0][1] == started + 50.0
    assert current_llm_deadline() is None


@pytest.mark.asyncio
async def test_run_evaluation_restores_parent_deadline_after_graph_exception():
    parent = asyncio.get_running_loop().time() + 20.0
    parent_token = set_current_llm_deadline(parent)
    observed: list[float | None] = []

    class _FailingGraph:
        async def ainvoke(self, _state: dict[str, Any]):
            observed.append(current_llm_deadline())
            raise RuntimeError("graph failure")

    try:
        orch = _orchestrator(lambda: parent + 100.0, _FailingGraph())
        with pytest.raises(RuntimeError, match="graph failure"):
            await orch.run_evaluation(_submission("deadline-error"))
        assert observed == [parent]
        assert current_llm_deadline() == parent
    finally:
        reset_current_llm_deadline(parent_token)
    assert current_llm_deadline() is None


@pytest.mark.asyncio
async def test_concurrent_evaluations_have_distinct_deadline_contexts(
    fake_final_evaluation_type,
):
    loop = asyncio.get_running_loop()
    barrier = asyncio.Barrier(2)
    observed: dict[str, float | None] = {}

    class _Graph:
        async def ainvoke(self, state: dict[str, Any]):
            run_id = state["run_id"]
            observed[run_id] = current_llm_deadline()
            await barrier.wait()
            return {"final_evaluation": _FakeFinalEvaluation(run_id)}

    start_a = loop.time()
    start_b = start_a + 5.0
    orch_a = _orchestrator(lambda: start_a, _Graph())
    orch_b = _orchestrator(lambda: start_b, _Graph())
    await asyncio.gather(
        orch_a.run_evaluation(_submission("deadline-a")),
        orch_b.run_evaluation(_submission("deadline-b")),
    )

    assert observed == {
        "deadline-a": start_a + 50.0,
        "deadline-b": start_b + 50.0,
    }
    assert current_llm_deadline() is None
