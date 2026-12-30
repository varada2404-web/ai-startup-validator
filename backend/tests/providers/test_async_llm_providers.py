"""Offline tests for native async Gemini and Groq provider calls."""

from __future__ import annotations

import asyncio
import ssl
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import groq
import httpx
import pytest
import truststore
from google.genai import errors as genai_errors
from pydantic import BaseModel

from app.providers.gemini import (
    GeminiAuthError,
    GeminiEmptyResponseError,
    GeminiProvider,
    GeminiTimeoutError,
    GeminiUnavailableError,
)
from app.providers.groq import (
    GroqAuthError,
    GroqInvalidResponseError,
    GroqProvider,
    GroqRateLimitError,
    GroqTimeoutError,
)


class _Output(BaseModel):
    answer: str


class _AsyncGeminiModels:
    def __init__(self, response: object = None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class _FakeGeminiClient:
    def __init__(self, response: object = None, error: Exception | None = None):
        self.models = _AsyncGeminiModels(response, error)
        self.closed = False
        self.async_closed = False
        self.aclose_error: BaseException | None = None
        self.close_error: BaseException | None = None
        self.aio = SimpleNamespace(models=self.models, aclose=self._aclose)

    async def _aclose(self) -> None:
        self.async_closed = True
        if self.aclose_error:
            raise self.aclose_error

    def close(self) -> None:
        self.closed = True
        if self.close_error:
            raise self.close_error


class _AsyncGroqCompletions:
    def __init__(self, completion: object = None, error: Exception | None = None):
        self.completion = completion
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.completion


class _FakeGroqClient:
    def __init__(self, completion: object = None, error: Exception | None = None):
        self.completions = _AsyncGroqCompletions(completion, error)
        self.chat = SimpleNamespace(completions=self.completions)
        self.closed = False
        self.close_error: BaseException | None = None

    async def close(self) -> None:
        self.closed = True
        if self.close_error:
            raise self.close_error


def _completion(text: str) -> object:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=4, total_tokens=7),
    )


@pytest.mark.asyncio
async def test_gemini_async_success_uses_async_api_and_closes_both_clients(monkeypatch):
    client = _FakeGeminiClient(SimpleNamespace(text='{"answer":"ok"}'))
    provider = GeminiProvider(api_key="test-key", model="test-model")
    monkeypatch.setattr(provider, "_create_async_client", lambda: client)

    result = await provider.agenerate_json("prompt", response_schema=_Output)

    assert result == '{"answer":"ok"}'
    assert len(client.models.calls) == 1
    config = client.models.calls[0]["config"]
    assert config.response_schema is _Output
    assert config.automatic_continuation is False
    assert client.async_closed and client.closed


@pytest.mark.asyncio
async def test_gemini_async_empty_response_is_typed_and_clients_close(monkeypatch):
    client = _FakeGeminiClient(SimpleNamespace(text="  "))
    provider = GeminiProvider(api_key="test-key")
    monkeypatch.setattr(provider, "_create_async_client", lambda: client)

    with pytest.raises(GeminiEmptyResponseError):
        await provider.agenerate_json("prompt")
    assert client.async_closed and client.closed


@pytest.mark.asyncio
async def test_gemini_async_provider_error_preserves_cause_and_closes(monkeypatch):
    original = genai_errors.ClientError(401, {"error": {"message": "bad credential"}})
    client = _FakeGeminiClient(error=original)
    provider = GeminiProvider(api_key="test-key")
    monkeypatch.setattr(provider, "_create_async_client", lambda: client)

    with pytest.raises(GeminiAuthError) as raised:
        await provider.agenerate_json("prompt")
    assert raised.value.__cause__ is original
    assert client.async_closed and client.closed


@pytest.mark.asyncio
async def test_gemini_async_timeout_closes_both_clients(monkeypatch):
    original = TimeoutError("request deadline")
    client = _FakeGeminiClient(error=original)
    provider = GeminiProvider(api_key="test-key")
    monkeypatch.setattr(provider, "_create_async_client", lambda: client)
    with pytest.raises(GeminiTimeoutError) as raised:
        await provider.agenerate_json("prompt")
    assert raised.value.__cause__ is original
    assert client.async_closed and client.closed


@pytest.mark.asyncio
async def test_gemini_async_cancel_propagates_and_closes(monkeypatch):
    started = asyncio.Event()
    transport_cancelled = asyncio.Event()

    class HangingModels(_AsyncGeminiModels):
        async def generate_content(self, **kwargs: Any) -> object:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                transport_cancelled.set()

    client = _FakeGeminiClient()
    client.models = HangingModels()
    client.aio.models = client.models
    provider = GeminiProvider(api_key="test-key")
    monkeypatch.setattr(provider, "_create_async_client", lambda: client)
    task = asyncio.create_task(provider.agenerate_json("prompt"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert transport_cancelled.is_set()
    assert client.async_closed and client.closed


@pytest.mark.asyncio
async def test_gemini_async_usage_is_isolated_between_concurrent_tasks(monkeypatch):
    clients = []
    for value in (11, 27):
        client = _FakeGeminiClient(
            SimpleNamespace(
                text=f'{{"answer":"{value}"}}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=value,
                    candidates_token_count=value + 1,
                    total_token_count=value + 2,
                ),
            )
        )
        clients.append(client)
    provider = GeminiProvider(api_key="test-key")
    client_iter = iter(clients)
    monkeypatch.setattr(provider, "_create_async_client", lambda: next(client_iter))

    async def run(prompt: str) -> tuple[str, dict[str, int] | None]:
        result = await provider.agenerate_json(prompt)
        await asyncio.sleep(0)
        return result, provider.last_usage

    first, second = await asyncio.gather(run("first"), run("second"))
    assert first[1] == {"input_tokens": 11, "output_tokens": 12, "total_tokens": 13}
    assert second[1] == {"input_tokens": 27, "output_tokens": 28, "total_tokens": 29}


@pytest.mark.asyncio
async def test_gemini_cancellation_survives_cleanup_failure_and_sync_close_runs(monkeypatch):
    started = asyncio.Event()

    class HangingModels(_AsyncGeminiModels):
        async def generate_content(self, **kwargs: Any) -> object:
            started.set()
            await asyncio.Event().wait()

    client = _FakeGeminiClient()
    client.models = HangingModels()
    client.aio.models = client.models
    client.aclose_error = RuntimeError("async cleanup failed")
    provider = GeminiProvider(api_key="test-key")
    monkeypatch.setattr(provider, "_create_async_client", lambda: client)
    task = asyncio.create_task(provider.agenerate_json("prompt"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert client.async_closed and client.closed


@pytest.mark.asyncio
async def test_gemini_async_client_configuration_uses_tls_and_single_attempt(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    captured: dict[str, Any] = {}

    def create_client(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    with patch("app.providers.gemini.genai.Client", side_effect=create_client):
        GeminiProvider()._create_async_client()
    options = captured["http_options"]
    for args in (options.client_args, options.async_client_args):
        context = args["verify"]
        assert isinstance(context, truststore.SSLContext)
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname is True
    assert options.retry_options.attempts == 1


@pytest.mark.asyncio
async def test_groq_async_success_uses_json_object_mode_and_closes(monkeypatch):
    client = _FakeGroqClient(_completion('{"answer":"ok"}'))
    provider = GroqProvider(api_key="test-key", model="test-model")
    monkeypatch.setattr(provider, "_create_async_client", lambda: client)

    result = await provider.agenerate_json("prompt", system_instruction="Be concise")

    assert result == '{"answer":"ok"}'
    call = client.completions.calls[0]
    assert call["model"] == "test-model"
    assert call["response_format"] == {"type": "json_object"}
    assert client.closed


@pytest.mark.asyncio
async def test_groq_async_empty_and_malformed_text_behavior(monkeypatch):
    empty_client = _FakeGroqClient(_completion(" "))
    provider = GroqProvider(api_key="test-key")
    monkeypatch.setattr(provider, "_create_async_client", lambda: empty_client)
    with pytest.raises(GroqInvalidResponseError):
        await provider.agenerate_json("prompt")
    assert empty_client.closed

    malformed_client = _FakeGroqClient(_completion("{bad json"))
    monkeypatch.setattr(provider, "_create_async_client", lambda: malformed_client)
    assert await provider.agenerate_json("prompt") == "{bad json"
    assert malformed_client.closed


@pytest.mark.asyncio
async def test_groq_async_provider_error_preserves_cause_and_closes(monkeypatch):
    original = groq.AuthenticationError(
        "bad credential",
        response=httpx.Response(
            401, request=httpx.Request("POST", "https://example.test")
        ),
        body=None,
    )
    client = _FakeGroqClient(error=original)
    provider = GroqProvider(api_key="test-key")
    monkeypatch.setattr(provider, "_create_async_client", lambda: client)

    with pytest.raises(GroqAuthError) as raised:
        await provider.agenerate_json("prompt")
    assert raised.value.__cause__ is original
    assert client.closed


@pytest.mark.asyncio
async def test_groq_async_timeout_closes_client(monkeypatch):
    original = TimeoutError("request deadline")
    client = _FakeGroqClient(error=original)
    provider = GroqProvider(api_key="test-key")
    monkeypatch.setattr(provider, "_create_async_client", lambda: client)
    with pytest.raises(GroqTimeoutError) as raised:
        await provider.agenerate_json("prompt")
    assert raised.value.__cause__ is original
    assert client.closed


@pytest.mark.asyncio
async def test_groq_async_cancel_propagates_and_closes(monkeypatch):
    started = asyncio.Event()
    transport_cancelled = asyncio.Event()

    class HangingCompletions(_AsyncGroqCompletions):
        async def create(self, **kwargs: Any) -> object:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                transport_cancelled.set()

    client = _FakeGroqClient()
    client.completions = HangingCompletions()
    client.chat.completions = client.completions
    provider = GroqProvider(api_key="test-key")
    monkeypatch.setattr(provider, "_create_async_client", lambda: client)
    task = asyncio.create_task(provider.agenerate_json("prompt"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert transport_cancelled.is_set()
    assert client.closed


@pytest.mark.asyncio
async def test_groq_async_usage_is_isolated_between_concurrent_tasks(monkeypatch):
    clients = []
    for value in (13, 31):
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer":"ok"}'))],
            usage=SimpleNamespace(
                prompt_tokens=value,
                completion_tokens=value + 1,
                total_tokens=value + 2,
            ),
        )
        clients.append(_FakeGroqClient(completion))
    provider = GroqProvider(api_key="test-key")
    client_iter = iter(clients)
    monkeypatch.setattr(provider, "_create_async_client", lambda: next(client_iter))

    async def run(prompt: str) -> dict[str, int] | None:
        await provider.agenerate_json(prompt)
        await asyncio.sleep(0)
        return provider.last_usage

    first, second = await asyncio.gather(run("first"), run("second"))
    assert first == {"input_tokens": 13, "output_tokens": 14, "total_tokens": 15}
    assert second == {"input_tokens": 31, "output_tokens": 32, "total_tokens": 33}


@pytest.mark.asyncio
async def test_groq_cancellation_survives_cleanup_failure(monkeypatch):
    started = asyncio.Event()

    class HangingCompletions(_AsyncGroqCompletions):
        async def create(self, **kwargs: Any) -> object:
            started.set()
            await asyncio.Event().wait()

    client = _FakeGroqClient()
    client.completions = HangingCompletions()
    client.chat.completions = client.completions
    client.close_error = RuntimeError("async cleanup failed")
    provider = GroqProvider(api_key="test-key")
    monkeypatch.setattr(provider, "_create_async_client", lambda: client)
    task = asyncio.create_task(provider.agenerate_json("prompt"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert client.closed


@pytest.mark.asyncio
async def test_groq_sdk_httpx_transport_cancellation_closes_without_retry(monkeypatch):
    started = asyncio.Event()
    transport_cancelled = asyncio.Event()
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            transport_cancelled.set()
        return httpx.Response(200, json={"choices": []}, request=request)

    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    sdk_constructor = groq.AsyncGroq
    captured: dict[str, Any] = {}

    def create_sdk_client(**kwargs: Any) -> groq.AsyncGroq:
        captured.update(kwargs)
        return sdk_constructor(**kwargs, http_client=http_client)

    monkeypatch.setattr("app.providers.groq.groq.AsyncGroq", create_sdk_client)
    provider = GroqProvider(api_key="offline-test-key")
    task = asyncio.create_task(provider.agenerate_json("offline prompt"))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert transport_cancelled.is_set()
    assert requests == 1
    assert captured["max_retries"] == 0
    assert http_client.is_closed


def test_groq_async_client_disables_sdk_retries(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        "app.providers.groq.groq.AsyncGroq",
        lambda **kwargs: captured.update(kwargs) or object(),
    )
    GroqProvider()._create_async_client()
    assert captured["max_retries"] == 0
