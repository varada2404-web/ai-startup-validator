"""Offline contract tests for asynchronous structured LLM routing."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors
from pydantic import BaseModel

from app.providers.gemini import (
    GeminiAuthError,
    GeminiEmptyResponseError,
    GeminiRateLimitError,
    GeminiTimeoutError,
)
from app.providers.llm_budget import (
    BoundedStructuredLLMProvider,
    LLMConcurrencyBudget,
    reset_current_llm_deadline,
    set_current_llm_deadline,
)
from app.providers.llm_router import (
    LLMAllProvidersFailedError,
    LLMEmptyOutputError,
    LLMFallbackService,
    LLMMalformedJSONError,
    LLMNonObjectJSONError,
    LLMOutputValidationError,
)


class _Answer(BaseModel):
    answer: str


class _AsyncProvider:
    def __init__(
        self,
        provider_name: str,
        response: str = '{"answer":"ok"}',
        error: Exception | None = None,
    ):
        self.provider_name = provider_name
        self.model = f"{provider_name}-test-model"
        self.response = response
        self.error = error
        self.calls: list[str] = []
        self._usage: ContextVar[dict[str, int] | None] = ContextVar(
            f"{provider_name}_test_usage_{id(self)}", default=None
        )
        self.on_call = None

    def get_model(self) -> str:
        return self.model

    @property
    def last_usage(self) -> dict[str, int] | None:
        return self._usage.get()

    async def agenerate_json(self, prompt: str, **_kwargs: object) -> str:
        self.calls.append(prompt)
        self._usage.set(None)
        if self.on_call is not None:
            await self.on_call(prompt)
        if self.error is not None:
            raise self.error
        token_value = len(prompt)
        self._usage.set(
            {"input_tokens": token_value, "output_tokens": token_value + 1}
        )
        return self.response


class _FakeGeminiModels:
    def __init__(self):
        self.calls = 0

    async def generate_content(self, **_kwargs: object) -> object:
        self.calls += 1
        if self.calls == 1:
            raise genai_errors.ClientError(
                400,
                {"error": {"code": 400, "message": "schema has too many states"}},
            )
        return SimpleNamespace(
            text='{"answer":"recovered"}',
            usage_metadata=SimpleNamespace(
                prompt_token_count=9,
                candidates_token_count=4,
                total_token_count=13,
            ),
        )


class _FakeGeminiAsyncClient:
    def __init__(self):
        self.models = _FakeGeminiModels()
        self.closed = False
        self.aio = SimpleNamespace(models=self.models, aclose=self._aclose)

    async def _aclose(self) -> None:
        self.closed = True

    def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_existing_bounded_primary_is_reused_without_nested_permit_acquisition():
    budget = LLMConcurrencyBudget(
        gemini_max_concurrent=1,
        groq_max_concurrent=1,
        acquire_timeout_seconds=0.2,
    )
    raw_gemini = _AsyncProvider("gemini")
    bounded_gemini = BoundedStructuredLLMProvider(raw_gemini, budget)
    service = LLMFallbackService(bounded_gemini, enable_fallback=False)

    assert service._async_primary is bounded_gemini
    result = await asyncio.wait_for(
        service.agenerate_structured(
            prompt="single", system_instruction=None, response_schema=_Answer
        ),
        timeout=1.0,
    )
    assert result.data.answer == "ok"
    assert budget.gemini.total_acquisitions == 1
    assert budget.gemini.active_calls == 0


@pytest.mark.parametrize(
    ("response", "expected_type"),
    [
        ("", LLMEmptyOutputError),
        ("{not json", LLMMalformedJSONError),
        ("[]", LLMNonObjectJSONError),
        ("{}", LLMOutputValidationError),
    ],
)
@pytest.mark.asyncio
async def test_async_primary_output_classifications_match_sync_router(
    response: str, expected_type: type[Exception]
):
    gemini = _AsyncProvider("gemini", response=response)
    groq = _AsyncProvider("groq")
    with pytest.raises(expected_type):
        await LLMFallbackService(
            gemini, groq, enable_fallback=False
        ).agenerate_structured(
            prompt="p", system_instruction=None, response_schema=_Answer
        )
    assert groq.calls == []


@pytest.mark.asyncio
async def test_async_provider_empty_response_is_normalized_with_original_cause():
    original = GeminiEmptyResponseError("Gemini returned no text")
    gemini = _AsyncProvider("gemini", error=original)
    with pytest.raises(LLMEmptyOutputError) as raised:
        await LLMFallbackService(gemini, enable_fallback=False).agenerate_structured(
            prompt="p", system_instruction=None, response_schema=_Answer
        )
    assert raised.value.__cause__ is original


@pytest.mark.asyncio
async def test_provider_authentication_classification_and_original_exception_are_preserved():
    original = GeminiAuthError("authentication failed")
    gemini = _AsyncProvider("gemini", error=original)
    groq = _AsyncProvider("groq")
    with pytest.raises(GeminiAuthError) as raised:
        await LLMFallbackService(gemini, groq, enable_fallback=False).agenerate_structured(
            prompt="p", system_instruction=None, response_schema=_Answer
        )
    assert raised.value is original
    assert groq.calls == []


@pytest.mark.asyncio
async def test_authentication_failure_remains_fallback_eligible_per_existing_policy():
    gemini = _AsyncProvider("gemini", error=GeminiAuthError("authentication failed"))
    groq = _AsyncProvider("groq")
    result = await LLMFallbackService(gemini, groq).agenerate_structured(
        prompt="p", system_instruction=None, response_schema=_Answer
    )
    assert result.metadata.fallback_reason == "auth_error"
    assert result.metadata.attempted_providers == ["gemini", "groq"]


@pytest.mark.asyncio
async def test_expired_deadline_before_primary_acquisition_prevents_provider_call():
    gemini = _AsyncProvider("gemini")
    service = LLMFallbackService(gemini, enable_fallback=False)
    token = set_current_llm_deadline(asyncio.get_running_loop().time() - 1.0)
    try:
        with pytest.raises(GeminiTimeoutError):
            await service.agenerate_structured(
                prompt="too late", system_instruction=None, response_schema=_Answer
            )
    finally:
        reset_current_llm_deadline(token)
    assert gemini.calls == []
    assert service._async_budget.gemini.total_acquisitions == 0


@pytest.mark.asyncio
async def test_insufficient_minimum_budget_before_primary_prevents_provider_call():
    gemini = _AsyncProvider("gemini")
    service = LLMFallbackService(gemini, enable_fallback=False)
    token = set_current_llm_deadline(asyncio.get_running_loop().time() + 4.0)
    try:
        with pytest.raises(GeminiTimeoutError):
            await service.agenerate_structured(
                prompt="too late", system_instruction=None, response_schema=_Answer
            )
    finally:
        reset_current_llm_deadline(token)
    assert gemini.calls == []
    assert service._async_budget.gemini.total_acquisitions == 0


@pytest.mark.asyncio
async def test_fallback_is_blocked_when_primary_failure_leaves_insufficient_budget():
    loop = asyncio.get_running_loop()
    gemini = _AsyncProvider("gemini", error=GeminiRateLimitError("limited"))

    async def consume_remaining(_prompt: str) -> None:
        set_current_llm_deadline(loop.time() + 4.0)

    gemini.on_call = consume_remaining
    groq = _AsyncProvider("groq")
    service = LLMFallbackService(gemini, groq, minimum_attempt_budget_seconds=5.0)
    token = set_current_llm_deadline(loop.time() + 30.0)
    try:
        with pytest.raises(LLMAllProvidersFailedError) as raised:
            await service.agenerate_structured(
                prompt="p", system_instruction=None, response_schema=_Answer
            )
        assert isinstance(raised.value.__cause__, GeminiRateLimitError)
        assert raised.value.attempts == [
            {"provider": "gemini", "error_type": "rate_limit"},
            {"provider": "groq", "error_type": "timeout"},
        ]
    finally:
        reset_current_llm_deadline(token)
    assert gemini.calls == ["p"]
    assert groq.calls == []


@pytest.mark.asyncio
async def test_deadline_expiring_between_primary_and_fallback_prevents_fallback_call():
    loop = asyncio.get_running_loop()
    gemini = _AsyncProvider("gemini", error=GeminiRateLimitError("limited"))

    async def expire_deadline(_prompt: str) -> None:
        set_current_llm_deadline(loop.time() - 1.0)

    gemini.on_call = expire_deadline
    groq = _AsyncProvider("groq")
    service = LLMFallbackService(gemini, groq, minimum_attempt_budget_seconds=0.0)
    token = set_current_llm_deadline(loop.time() + 30.0)
    try:
        with pytest.raises(LLMAllProvidersFailedError):
            await service.agenerate_structured(
                prompt="p", system_instruction=None, response_schema=_Answer
            )
    finally:
        reset_current_llm_deadline(token)
    assert gemini.calls == ["p"]
    assert groq.calls == []


@pytest.mark.asyncio
async def test_cancellation_during_primary_propagates_without_fallback():
    started = asyncio.Event()
    gemini = _AsyncProvider("gemini")
    groq = _AsyncProvider("groq")

    async def wait_primary(_prompt: str) -> None:
        started.set()
        await asyncio.Event().wait()

    gemini.on_call = wait_primary
    task = asyncio.create_task(
        LLMFallbackService(gemini, groq).agenerate_structured(
            prompt="p", system_instruction=None, response_schema=_Answer
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gemini.calls == ["p"]
    assert groq.calls == []


@pytest.mark.asyncio
async def test_concurrent_async_calls_keep_attempt_usage_isolated():
    gemini = _AsyncProvider("gemini")
    service = LLMFallbackService(gemini, enable_fallback=False)

    async def run(prompt: str):
        return await service.agenerate_structured(
            prompt=prompt, system_instruction=None, response_schema=_Answer
        )

    first, second = await asyncio.gather(run("alpha"), run("longer prompt"))
    assert first.metadata.attempt_details[0]["usage"] == {
        "input_tokens": 5,
        "output_tokens": 6,
    }
    assert second.metadata.attempt_details[0]["usage"] == {
        "input_tokens": 13,
        "output_tokens": 14,
    }
