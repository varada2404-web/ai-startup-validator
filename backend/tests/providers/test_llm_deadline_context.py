"""Offline tests for the context-local LLM deadline foundation."""

from __future__ import annotations

import asyncio
import math

import pytest

import app.providers.llm_budget as llm_budget
from app.providers.llm_budget import (
    current_llm_deadline,
    remaining_llm_budget,
    reset_current_llm_deadline,
    set_current_llm_deadline,
)


def test_deadline_is_absent_for_existing_callers():
    assert current_llm_deadline() is None
    assert remaining_llm_budget() is None


def test_deadline_can_be_set_read_and_reset():
    token = set_current_llm_deadline(123.5)
    try:
        assert current_llm_deadline() == 123.5
    finally:
        reset_current_llm_deadline(token)
    assert current_llm_deadline() is None


def test_remaining_budget_uses_monotonic_clock(monkeypatch):
    monkeypatch.setattr(llm_budget, "_monotonic_now", lambda: 100.0)
    token = set_current_llm_deadline(112.25)
    try:
        assert remaining_llm_budget() == 12.25
    finally:
        reset_current_llm_deadline(token)


def test_expired_deadline_returns_zero(monkeypatch):
    monkeypatch.setattr(llm_budget, "_monotonic_now", lambda: 100.0)
    token = set_current_llm_deadline(99.0)
    try:
        assert remaining_llm_budget() == 0.0
    finally:
        reset_current_llm_deadline(token)


@pytest.mark.parametrize(
    "value", [True, False, "10", float("nan"), math.inf, -math.inf, 10**400]
)
def test_invalid_deadlines_fail_closed(value):
    with pytest.raises(ValueError, match="finite monotonic timestamp"):
        set_current_llm_deadline(value)  # type: ignore[arg-type]
    assert current_llm_deadline() is None


def test_nested_deadline_tokens_restore_previous_context():
    outer = set_current_llm_deadline(200.0)
    try:
        inner = set_current_llm_deadline(150.0)
        try:
            assert current_llm_deadline() == 150.0
        finally:
            reset_current_llm_deadline(inner)
        assert current_llm_deadline() == 200.0
    finally:
        reset_current_llm_deadline(outer)
    assert current_llm_deadline() is None


@pytest.mark.asyncio
async def test_deadline_context_propagates_through_asyncio_to_thread():
    token = set_current_llm_deadline(asyncio.get_running_loop().time() + 60.0)
    try:
        assert await asyncio.to_thread(current_llm_deadline) == current_llm_deadline()
    finally:
        reset_current_llm_deadline(token)


@pytest.mark.asyncio
async def test_concurrent_tasks_keep_deadlines_isolated():
    ready = asyncio.Event()
    both_set = 0
    both_set_lock = asyncio.Lock()

    async def task_with_deadline(deadline: float) -> float:
        nonlocal both_set
        token = set_current_llm_deadline(deadline)
        try:
            async with both_set_lock:
                both_set += 1
                if both_set == 2:
                    ready.set()
            await ready.wait()
            return current_llm_deadline()  # type: ignore[return-value]
        finally:
            reset_current_llm_deadline(token)

    deadlines = await asyncio.gather(
        task_with_deadline(111.0),
        task_with_deadline(222.0),
    )
    assert deadlines == [111.0, 222.0]
    assert current_llm_deadline() is None
