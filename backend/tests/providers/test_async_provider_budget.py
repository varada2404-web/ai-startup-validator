"""Focused tests for native async structured-provider permit enforcement."""

from __future__ import annotations

import asyncio
import threading

import pytest

import app.providers.llm_budget as budget_module
from app.providers.llm_budget import (
    BoundedStructuredLLMProvider,
    LLMConcurrencyBudget,
    LLMConcurrencyTimeoutError,
    reset_current_llm_deadline,
    set_current_llm_deadline,
)


class _ControlledAsyncProvider:
    def __init__(self, provider_name: str):
        self.provider_name = provider_name
        self.calls: list[str] = []
        self.active = 0
        self.peak_active = 0
        self.started: dict[str, asyncio.Event] = {}
        self.release: dict[str, asyncio.Event] = {}
        self.error: Exception | None = None

    async def agenerate_json(self, prompt: str, **_kwargs: object) -> str:
        self.calls.append(prompt)
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        if prompt in self.started:
            self.started[prompt].set()
        try:
            if self.error is not None:
                raise self.error
            if prompt in self.release:
                await self.release[prompt].wait()
            return prompt
        finally:
            self.active -= 1


class _ControlledSyncProvider:
    def __init__(self, provider_name: str = "gemini"):
        self.provider_name = provider_name
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls: list[dict[str, object]] = []

    def generate_json(self, prompt: str, **kwargs: object) -> str:
        self.calls.append({"prompt": prompt, **kwargs})
        self.started.set()
        self.release.wait(timeout=3)
        return prompt


async def _yield_until(predicate) -> None:
    """Yield deterministic event-loop turns until a synchronous pool state changes."""
    for _ in range(100):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("Expected async pool state was not reached.")


@pytest.mark.parametrize("provider_name", ["gemini", "groq"])
@pytest.mark.asyncio
async def test_native_async_calls_obey_each_provider_limit_and_keep_loop_responsive(
    provider_name: str,
):
    budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
    provider = _ControlledAsyncProvider(provider_name)
    provider.started = {name: asyncio.Event() for name in ("first", "second")}
    provider.release = {name: asyncio.Event() for name in ("first", "second")}
    bounded = BoundedStructuredLLMProvider(provider, budget)

    first = asyncio.create_task(bounded.agenerate_json("first"))
    await provider.started["first"].wait()
    second = asyncio.create_task(bounded.agenerate_json("second"))
    await _yield_until(lambda: budget.pool_for(provider_name).pending_waiters == 1)
    assert provider.active == 1
    assert not provider.started["second"].is_set()

    unrelated_work = asyncio.Event()
    asyncio.get_running_loop().call_soon(unrelated_work.set)
    await asyncio.wait_for(unrelated_work.wait(), timeout=1.0)

    provider.release["first"].set()
    await provider.started["second"].wait()
    provider.release["second"].set()
    assert await asyncio.gather(first, second) == ["first", "second"]
    pool = budget.pool_for(provider_name)
    assert provider.peak_active == 1
    assert pool.peak_active_calls == 1
    assert pool.active_calls == 0
    assert pool.available_permits == 1


@pytest.mark.asyncio
async def test_gemini_and_groq_pools_progress_independently():
    budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
    gemini = _ControlledAsyncProvider("gemini")
    groq = _ControlledAsyncProvider("groq")
    gemini.started["hold"] = asyncio.Event()
    gemini.release["hold"] = asyncio.Event()
    bounded_gemini = BoundedStructuredLLMProvider(gemini, budget)
    bounded_groq = BoundedStructuredLLMProvider(groq, budget)

    held_gemini = asyncio.create_task(bounded_gemini.agenerate_json("hold"))
    await gemini.started["hold"].wait()
    assert await bounded_groq.agenerate_json("independent") == "independent"
    assert budget.gemini.active_calls == 1
    assert budget.groq.active_calls == 0
    gemini.release["hold"].set()
    assert await held_gemini == "hold"


@pytest.mark.asyncio
async def test_cancelled_async_waiter_does_not_leak_or_late_acquire():
    budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
    provider = _ControlledAsyncProvider("gemini")
    provider.started["holder"] = asyncio.Event()
    provider.release["holder"] = asyncio.Event()
    bounded = BoundedStructuredLLMProvider(provider, budget)

    holder = asyncio.create_task(bounded.agenerate_json("holder"))
    await provider.started["holder"].wait()
    waiter = asyncio.create_task(bounded.agenerate_json("cancelled"))
    await _yield_until(lambda: budget.gemini.pending_waiters == 1)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert provider.calls == ["holder"]
    assert budget.gemini.pending_waiters == 0
    assert budget.gemini.active_calls == 1
    provider.release["holder"].set()
    await holder
    assert budget.gemini.active_calls == 0
    assert budget.gemini.available_permits == 1
    assert budget.gemini.total_cancellations == 1


@pytest.mark.asyncio
async def test_cancellation_during_provider_cleanup_keeps_permit_occupied_until_unwind():
    budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
    started = asyncio.Event()
    cleanup_started = asyncio.Event()
    finish_cleanup = asyncio.Event()

    class CleanupProvider:
        provider_name = "gemini"

        async def agenerate_json(self, **_kwargs: object) -> str:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleanup_started.set()
                await finish_cleanup.wait()

    bounded = BoundedStructuredLLMProvider(CleanupProvider(), budget)
    task = asyncio.create_task(bounded.agenerate_json("request"))
    await started.wait()
    assert budget.gemini.active_calls == 1
    task.cancel()
    await cleanup_started.wait()
    assert budget.gemini.active_calls == 1
    assert budget.gemini.available_permits == 0
    finish_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert budget.gemini.active_calls == 0
    assert budget.gemini.available_permits == 1
    assert budget.gemini.total_acquisitions == 1


@pytest.mark.asyncio
async def test_async_provider_exception_releases_exactly_one_permit():
    budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
    provider = _ControlledAsyncProvider("groq")
    provider.error = RuntimeError("offline provider failure")
    bounded = BoundedStructuredLLMProvider(provider, budget)
    with pytest.raises(RuntimeError, match="offline provider failure"):
        await bounded.agenerate_json("request")
    assert budget.groq.total_acquisitions == 1
    assert budget.groq.active_calls == 0
    assert budget.groq.available_permits == 1


@pytest.mark.asyncio
async def test_sync_only_provider_uses_thread_fallback_and_preserves_arguments():
    from pydantic import BaseModel

    class Response(BaseModel):
        value: str

    budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
    provider = _ControlledSyncProvider()
    provider.release.set()
    bounded = BoundedStructuredLLMProvider(provider, budget)
    result = await bounded.agenerate_json(
        "hello", system_instruction="system", response_schema=Response, temperature=0.4
    )
    assert result == "hello"
    assert provider.calls == [{
        "prompt": "hello", "system_instruction": "system",
        "response_schema": Response, "temperature": 0.4,
    }]
    assert budget.gemini.total_acquisitions == 1
    assert budget.gemini.active_calls == 0


@pytest.mark.asyncio
async def test_sync_fallback_keeps_event_loop_responsive_and_obeys_limit():
    budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
    provider = _ControlledSyncProvider()
    bounded = BoundedStructuredLLMProvider(provider, budget)
    first = asyncio.create_task(bounded.agenerate_json("first"))
    assert await asyncio.to_thread(provider.started.wait, 1)
    second = asyncio.create_task(bounded.agenerate_json("second"))
    await _yield_until(lambda: budget.gemini.pending_waiters == 1)
    loop_tick = asyncio.Event()
    asyncio.get_running_loop().call_soon(loop_tick.set)
    await asyncio.wait_for(loop_tick.wait(), 0.5)
    assert budget.gemini.active_calls == 1
    provider.release.set()
    assert await asyncio.gather(first, second) == ["first", "second"]
    assert budget.gemini.peak_active_calls == 1


@pytest.mark.asyncio
async def test_sync_fallback_holds_permit_until_worker_finishes_after_cancellation():
    budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
    provider = _ControlledSyncProvider()
    bounded = BoundedStructuredLLMProvider(provider, budget)
    first = asyncio.create_task(bounded.agenerate_json("first"))
    assert await asyncio.to_thread(provider.started.wait, 1)
    first.cancel()
    await asyncio.sleep(0.02)
    assert budget.gemini.active_calls == 1
    second = asyncio.create_task(bounded.agenerate_json("second"))
    await _yield_until(lambda: budget.gemini.pending_waiters == 1)
    assert len(provider.calls) == 1
    provider.release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert await second == "second"
    assert len(provider.calls) == 2
    assert budget.gemini.active_calls == 0


@pytest.mark.asyncio
async def test_sync_provider_exception_propagates_and_releases_permit():
    class RaisingSyncProvider:
        provider_name = "groq"

        def generate_json(self, **_kwargs: object) -> str:
            raise RuntimeError("sync provider failed")

    budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
    bounded = BoundedStructuredLLMProvider(RaisingSyncProvider(), budget)
    with pytest.raises(RuntimeError, match="sync provider failed"):
        await bounded.agenerate_json("request")
    assert budget.groq.active_calls == 0
    assert budget.groq.available_permits == 1


@pytest.mark.asyncio
async def test_expired_deadline_before_acquisition_prevents_provider_call():
    budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
    provider = _ControlledAsyncProvider("gemini")
    bounded = BoundedStructuredLLMProvider(provider, budget)
    loop = asyncio.get_running_loop()
    token = set_current_llm_deadline(loop.time() - 1.0)
    try:
        with pytest.raises(LLMConcurrencyTimeoutError):
            await bounded.agenerate_json("too-late")
    finally:
        reset_current_llm_deadline(token)
    assert provider.calls == []
    assert budget.gemini.total_acquisitions == 0
    assert budget.gemini.active_calls == 0


@pytest.mark.asyncio
async def test_deadline_expiring_while_waiting_prevents_late_provider_call(monkeypatch):
    budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
    provider = _ControlledAsyncProvider("gemini")
    bounded = BoundedStructuredLLMProvider(provider, budget)
    token = set_current_llm_deadline(100.0)
    times = iter((99.0, 101.0))
    monkeypatch.setattr(budget_module, "_monotonic_now", lambda: next(times))
    try:
        async with budget.async_permit("gemini"):
            task = asyncio.create_task(bounded.agenerate_json("late"))
            await _yield_until(lambda: budget.gemini.pending_waiters == 1)
        with pytest.raises(LLMConcurrencyTimeoutError):
            await task
    finally:
        reset_current_llm_deadline(token)

    assert provider.calls == []
    assert budget.gemini.active_calls == 0
    assert budget.gemini.available_permits == 1
