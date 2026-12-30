"""Groq LLM provider built on the official Groq Python SDK (automatic fallback provider)."""

from __future__ import annotations

import asyncio
import os
import threading
from contextvars import ContextVar

import groq
import httpx
from groq import Groq
from pydantic import BaseModel

from app.providers.llm_budget import (
    mark_current_provider_request_started,
    remaining_llm_budget,
)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_GROQ_TIMEOUT_SECONDS = 30.0


class GroqProviderError(Exception):
    """Base exception for Groq provider failures."""


class GroqConfigError(GroqProviderError):
    """Raised when Groq configuration (such as API key or settings) is missing or invalid."""


class GroqAuthError(GroqProviderError):
    """Raised when Groq rejects authentication credentials."""


class GroqRateLimitError(GroqProviderError):
    """Raised when Groq API rate limits are exceeded."""


class GroqTimeoutError(GroqProviderError):
    """Raised when a Groq API request exceeds the configured timeout."""


class GroqUnavailableError(GroqProviderError):
    """Raised when the Groq API is unavailable or returns a server/network error."""


class GroqInvalidResponseError(GroqProviderError):
    """Raised when Groq returns an empty or unreadable response."""


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    """Extract numeric Retry-After seconds from an SDK/HTTP error response if present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        val = float(raw.strip())
        return max(0.0, val) if val >= 0.0 else None
    except ValueError:
        return None


def _extract_groq_failed_generation(exc: Exception) -> str | None:
    """Extract Groq's failed_generation text from a 400 json_validate_failed error body."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err_obj = body.get("error") if isinstance(body.get("error"), dict) else body
        code = str(err_obj.get("code") or "").lower()
        failed_gen = err_obj.get("failed_generation")
        if code == "json_validate_failed" and isinstance(failed_gen, str) and failed_gen.strip():
            return failed_gen.strip()
    return None


def _is_groq_json_validate_failed(exc: Exception) -> bool:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err_obj = body.get("error") if isinstance(body.get("error"), dict) else body
        if str(err_obj.get("code") or "").lower() == "json_validate_failed":
            return True
    return "json_validate_failed" in str(exc).lower()


def _with_http_status(
    error: GroqProviderError,
    exc: Exception,
    *,
    failure_category: str | None = None,
) -> GroqProviderError:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        error.http_status = status_code
    retry_after = _extract_retry_after_seconds(exc)
    if retry_after is not None:
        error.retry_after_seconds = retry_after  # type: ignore[attr-defined]
    if failure_category is not None:
        error.provider_failure_category = failure_category  # type: ignore[attr-defined]
    return error


def _is_groq_quota_exhaustion(exc: Exception) -> bool:
    msg_lower = str(exc).lower()
    return (
        "insufficient_quota" in msg_lower
        or "exceeded your current quota" in msg_lower
        or "tokens per day" in msg_lower
        or "quota" in msg_lower
    )


def _extract_groq_usage(completion: object) -> dict[str, int] | None:
    """Extract safe token usage counts when exposed by the Groq SDK completion."""
    usage = getattr(completion, "usage", None)
    if usage is None:
        return None
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    result: dict[str, int] = {}
    if isinstance(prompt_tokens, int):
        result["input_tokens"] = prompt_tokens
    if isinstance(completion_tokens, int):
        result["output_tokens"] = completion_tokens
    if isinstance(total_tokens, int):
        result["total_tokens"] = total_tokens
    return result or None


class GroqProvider:
    """Thin wrapper around the official Groq SDK for structured JSON generation."""

    provider_name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._api_key_override = api_key
        self._model_override = model
        self._timeout_override = timeout_seconds
        self._usage_local = threading.local()
        self._async_usage: ContextVar[dict[str, int] | None] = ContextVar(
            f"groq_last_usage_{id(self)}", default=None
        )

    @property
    def last_usage(self) -> dict[str, int] | None:
        """Return usage for this async task, or the most recent sync thread call."""
        try:
            if asyncio.current_task() is not None:
                return self._async_usage.get()
        except RuntimeError:
            pass
        return getattr(self._usage_local, "usage", None)

    def _get_api_key(self) -> str:
        raw_key = (
            self._api_key_override
            if self._api_key_override is not None
            else os.getenv("GROQ_API_KEY", "")
        )
        api_key = raw_key.strip()
        if not api_key:
            raise GroqConfigError("GROQ_API_KEY is not configured.")
        return api_key

    def _get_model(self) -> str:
        raw_model = (
            self._model_override
            if self._model_override is not None
            else os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        )
        model = raw_model.strip()
        return model or DEFAULT_GROQ_MODEL

    def get_model(self) -> str:
        """Return the configured Groq model name."""
        return self._get_model()

    def _get_timeout_seconds(self) -> float:
        if self._timeout_override is not None:
            timeout_seconds = self._timeout_override
        else:
            raw_timeout = os.getenv(
                "GROQ_TIMEOUT_SECONDS", str(DEFAULT_GROQ_TIMEOUT_SECONDS)
            ).strip()
            try:
                timeout_seconds = (
                    float(raw_timeout) if raw_timeout else DEFAULT_GROQ_TIMEOUT_SECONDS
                )
            except ValueError as exc:
                raise GroqConfigError(
                    "GROQ_TIMEOUT_SECONDS must be a positive number."
                ) from exc

        if timeout_seconds <= 0:
            raise GroqConfigError("GROQ_TIMEOUT_SECONDS must be greater than zero.")
        remaining = remaining_llm_budget()
        if remaining is not None:
            if remaining <= 0.0:
                raise GroqTimeoutError("Groq request exceeded the active workflow deadline.")
            timeout_seconds = min(timeout_seconds, remaining)
        return timeout_seconds

    def _create_client(self) -> Groq:
        api_key = self._get_api_key()
        timeout_seconds = self._get_timeout_seconds()
        return Groq(api_key=api_key, timeout=timeout_seconds)

    def _create_async_client(self) -> groq.AsyncGroq:
        """Create an async Groq client without SDK-managed request retries."""
        api_key = self._get_api_key()
        timeout_seconds = self._get_timeout_seconds()
        return groq.AsyncGroq(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
        )

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Send a prompt to Groq with JSON object output mode and return the raw JSON text."""
        client = self._create_client()
        model = self._get_model()
        self._usage_local.usage = None

        messages: list[dict[str, str]] = []
        if system_instruction:
            sys_content = system_instruction
            if "json" not in sys_content.lower():
                sys_content = f"{sys_content}\n\nReturn ONLY a valid JSON object."
            messages.append({"role": "system", "content": sys_content})
        else:
            messages.append({"role": "system", "content": "Return ONLY a valid JSON object."})

        messages.append({"role": "user", "content": prompt})

        try:
            mark_current_provider_request_started()
            completion = client.chat.completions.create(
                model=model,
                temperature=temperature,
                response_format={"type": "json_object"},
                messages=messages,
            )
        except (TimeoutError, httpx.TimeoutException, groq.APITimeoutError) as exc:
            err = GroqTimeoutError("Groq API request timed out.")
            err.provider_failure_category = "provider_timeout"  # type: ignore[attr-defined]
            raise err from exc
        except groq.RateLimitError as exc:
            category = "quota_exhaustion" if _is_groq_quota_exhaustion(exc) else "rate_limit"
            raise _with_http_status(
                GroqRateLimitError("Groq API rate limit exceeded."),
                exc,
                failure_category=category,
            ) from exc
        except (groq.AuthenticationError, groq.PermissionDeniedError) as exc:
            raise _with_http_status(
                GroqAuthError("Groq API authentication failed."),
                exc,
                failure_category="auth_or_config_failure",
            ) from exc
        except groq.APIStatusError as exc:
            status_code = getattr(exc, "status_code", None)
            msg_lower = str(exc).lower()
            if status_code in (408, 504):
                raise _with_http_status(
                    GroqTimeoutError("Groq API request timed out."),
                    exc,
                    failure_category="provider_timeout",
                ) from exc
            if (
                status_code == 429
                or (
                    status_code == 413
                    and ("rate_limit" in msg_lower or "tokens per minute" in msg_lower)
                )
            ):
                category = "quota_exhaustion" if _is_groq_quota_exhaustion(exc) else "rate_limit"
                raise _with_http_status(
                    GroqRateLimitError("Groq API rate limit exceeded."),
                    exc,
                    failure_category=category,
                ) from exc
            if status_code in (401, 403):
                raise _with_http_status(
                    GroqAuthError("Groq API authentication failed."),
                    exc,
                    failure_category="auth_or_config_failure",
                ) from exc
            server_or_unknown = (
                "provider_server_error"
                if isinstance(status_code, int) and 500 <= status_code < 600
                else "unknown_provider_error"
            )
            raise _with_http_status(
                GroqUnavailableError("Groq API request failed or service is unavailable."),
                exc,
                failure_category=server_or_unknown,
            ) from exc
        except (groq.APIConnectionError, httpx.HTTPError, ConnectionError, OSError) as exc:
            err = GroqUnavailableError("Unable to connect to the Groq API.")
            err.provider_failure_category = "connection_failure"  # type: ignore[attr-defined]
            raise err from exc
        except GroqProviderError:
            raise
        except Exception as exc:
            err = GroqUnavailableError(
                "Unexpected error communicating with Groq API."
            )
            err.provider_failure_category = "unknown_provider_error"  # type: ignore[attr-defined]
            raise err from exc
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()

        self._usage_local.usage = _extract_groq_usage(completion)
        choices = getattr(completion, "choices", None)
        if not choices:
            raise GroqInvalidResponseError("Groq returned no completion choices.")

        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise GroqInvalidResponseError("Groq returned an empty response.")

        return content.strip()

    async def agenerate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate structured JSON using the native asynchronous Groq SDK."""
        client = self._create_async_client()
        self._async_usage.set(None)
        cancelled = False
        try:
            model = self._get_model()
            messages: list[dict[str, str]] = []
            if system_instruction:
                sys_content = system_instruction
                if "json" not in sys_content.lower():
                    sys_content = f"{sys_content}\n\nReturn ONLY a valid JSON object."
                messages.append({"role": "system", "content": sys_content})
            else:
                messages.append(
                    {"role": "system", "content": "Return ONLY a valid JSON object."}
                )
            messages.append({"role": "user", "content": prompt})

            try:
                mark_current_provider_request_started()
                completion = await client.chat.completions.create(
                    model=model,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                    messages=messages,
                )
            except asyncio.CancelledError:
                cancelled = True
                raise
            except (TimeoutError, httpx.TimeoutException, groq.APITimeoutError) as exc:
                err = GroqTimeoutError("Groq API request timed out.")
                err.provider_failure_category = "provider_timeout"  # type: ignore[attr-defined]
                raise err from exc
            except groq.RateLimitError as exc:
                category = "quota_exhaustion" if _is_groq_quota_exhaustion(exc) else "rate_limit"
                raise _with_http_status(
                    GroqRateLimitError("Groq API rate limit exceeded."),
                    exc,
                    failure_category=category,
                ) from exc
            except (groq.AuthenticationError, groq.PermissionDeniedError) as exc:
                raise _with_http_status(
                    GroqAuthError("Groq API authentication failed."),
                    exc,
                    failure_category="auth_or_config_failure",
                ) from exc
            except groq.APIStatusError as exc:
                status_code = getattr(exc, "status_code", None)
                msg_lower = str(exc).lower()
                if status_code in (408, 504):
                    raise _with_http_status(
                        GroqTimeoutError("Groq API request timed out."),
                        exc,
                        failure_category="provider_timeout",
                    ) from exc
                if status_code == 429 or (
                    status_code == 413
                    and ("rate_limit" in msg_lower or "tokens per minute" in msg_lower)
                ):
                    category = (
                        "quota_exhaustion" if _is_groq_quota_exhaustion(exc) else "rate_limit"
                    )
                    raise _with_http_status(
                        GroqRateLimitError("Groq API rate limit exceeded."),
                        exc,
                        failure_category=category,
                    ) from exc
                if status_code in (401, 403):
                    raise _with_http_status(
                        GroqAuthError("Groq API authentication failed."),
                        exc,
                        failure_category="auth_or_config_failure",
                    ) from exc
                if status_code == 400 and _is_groq_json_validate_failed(exc):
                    failed_gen = _extract_groq_failed_generation(exc)
                    if failed_gen:
                        return failed_gen
                    raise _with_http_status(
                        GroqInvalidResponseError(
                            "Groq JSON mode rejected the generated output (json_validate_failed)."
                        ),
                        exc,
                        failure_category="invalid_json",
                    ) from exc
                server_or_unknown = (
                    "provider_server_error"
                    if isinstance(status_code, int) and 500 <= status_code < 600
                    else "unknown_provider_error"
                )
                raise _with_http_status(
                    GroqUnavailableError("Groq API request failed or service is unavailable."),
                    exc,
                    failure_category=server_or_unknown,
                ) from exc
            except (groq.APIConnectionError, httpx.HTTPError, ConnectionError, OSError) as exc:
                err = GroqUnavailableError("Unable to connect to the Groq API.")
                err.provider_failure_category = "connection_failure"  # type: ignore[attr-defined]
                raise err from exc
            except GroqProviderError:
                raise
            except Exception as exc:
                err = GroqUnavailableError(
                    "Unexpected error communicating with Groq API."
                )
                err.provider_failure_category = "unknown_provider_error"  # type: ignore[attr-defined]
                raise err from exc
        finally:
            try:
                await client.close()
            except BaseException as exc:
                if not cancelled or isinstance(exc, asyncio.CancelledError):
                    raise

        self._async_usage.set(_extract_groq_usage(completion))
        choices = getattr(completion, "choices", None)
        if not choices:
            raise GroqInvalidResponseError("Groq returned no completion choices.")
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise GroqInvalidResponseError("Groq returned an empty response.")
        return content.strip()
