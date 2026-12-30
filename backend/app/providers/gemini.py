"""Gemini LLM provider built on the official Google Gen AI Python SDK."""

from __future__ import annotations

import asyncio
import json
import os
import ssl
import threading
from contextvars import ContextVar

import httpx
import truststore
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel

from app.providers.llm_budget import (
    mark_current_provider_request_started,
    remaining_llm_budget,
)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 30.0


class GeminiProviderError(Exception):
    """Base exception for Gemini provider failures."""


class GeminiConfigError(GeminiProviderError):
    """Raised when Gemini configuration (such as API key or settings) is missing or invalid."""


class GeminiAuthError(GeminiProviderError):
    """Raised when Gemini rejects authentication credentials (HTTP 401/403)."""


class GeminiTimeoutError(GeminiProviderError):
    """Raised when a Gemini API request exceeds the configured timeout."""


class GeminiUnavailableError(GeminiProviderError):
    """Raised when the Gemini API is unavailable or rejects a request."""


class GeminiRateLimitError(GeminiUnavailableError):
    """Raised when the Gemini API rate limit or quota is exceeded."""


class GeminiInvalidResponseError(GeminiProviderError):
    """Raised when Gemini returns an empty or unreadable response."""


class GeminiEmptyResponseError(GeminiInvalidResponseError):
    """Raised specifically when Gemini returns no response text."""


def _is_schema_complexity_error(exc: genai_errors.APIError) -> bool:
    """Return True when Gemini rejects a Pydantic response_schema for FSA state complexity."""
    if exc.code != 400:
        return False
    msg = str(exc).lower()
    return (
        "too many states" in msg
        or ("schema" in msg and "constraint" in msg)
        or "too deeply nested" in msg
        or "nesting depth" in msg
        or "additionalproperties" in msg
        or "schema is too complex" in msg
    )


def _strip_nonessential_schema_metadata(node: object) -> object:
    """Remove nonessential JSON Schema `title`/`description` metadata while keeping constraints.

    Keys inside `properties`, `$defs`, and `definitions` mappings represent actual
    model field or definition names (for example, a Pydantic field named `title` or
    `description`) and are always preserved verbatim.
    """
    if isinstance(node, list):
        return [_strip_nonessential_schema_metadata(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned: dict[str, object] = {}
    for key, value in node.items():
        if key in ("title", "description"):
            continue
        if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            cleaned[key] = {
                prop_name: _strip_nonessential_schema_metadata(prop_schema)
                for prop_name, prop_schema in value.items()
            }
        else:
            cleaned[key] = _strip_nonessential_schema_metadata(value)
    return cleaned


def _compact_json_schema(response_schema: type[BaseModel]) -> dict[str, object]:
    """Return a compacted JSON Schema dict with nonessential metadata stripped."""
    compacted = _strip_nonessential_schema_metadata(response_schema.model_json_schema())
    return compacted if isinstance(compacted, dict) else {}


def _append_schema_instruction(
    system_instruction: str | None,
    response_schema: type[BaseModel],
) -> str:
    """Append compact JSON schema instructions when falling back to JSON-mode generation."""
    schema_json = json.dumps(_compact_json_schema(response_schema), separators=(",", ":"))
    directive = (
        "Return ONLY a single valid JSON object conforming strictly to "
        f"`{response_schema.__name__}` (do not wrap in markdown fences):\n{schema_json}"
    )
    if system_instruction and system_instruction.strip():
        return f"{system_instruction.strip()}\n\n{directive}"
    return directive


def _extract_gemini_usage(response: object) -> dict[str, int] | None:
    """Extract safe token usage counts when exposed by the Gemini SDK response."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    prompt_tokens = getattr(usage, "prompt_token_count", None)
    output_tokens = getattr(usage, "candidates_token_count", None)
    total_tokens = getattr(usage, "total_token_count", None)
    result: dict[str, int] = {}
    if isinstance(prompt_tokens, int):
        result["input_tokens"] = prompt_tokens
    if isinstance(output_tokens, int):
        result["output_tokens"] = output_tokens
    if isinstance(total_tokens, int):
        result["total_tokens"] = total_tokens
    return result or None


_CONTENT_FILTER_FINISH_REASONS: frozenset[str] = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
    }
)


def _normalize_enum_name(value: object) -> str:
    if value is None:
        return ""
    name = getattr(value, "name", None)
    raw = str(name if isinstance(name, str) and name else value).strip().upper()
    if "." in raw:
        raw = raw.rsplit(".", 1)[-1]
    return raw


def _extract_verified_gemini_text(response: object) -> str:
    """Inspect finish_reason & prompt_feedback before returning non-empty response text."""
    prompt_feedback = getattr(response, "prompt_feedback", None)
    block_reason = _normalize_enum_name(getattr(prompt_feedback, "block_reason", None))
    if block_reason and block_reason not in {"BLOCK_REASON_UNSPECIFIED", "NONE"}:
        err = GeminiInvalidResponseError(
            f"Gemini blocked the prompt due to content filtering ({block_reason})."
        )
        err.provider_failure_category = "content_filtered"  # type: ignore[attr-defined]
        raise err

    candidates = getattr(response, "candidates", None)
    if isinstance(candidates, (list, tuple)) and candidates:
        finish_reason = _normalize_enum_name(getattr(candidates[0], "finish_reason", None))
        if finish_reason in _CONTENT_FILTER_FINISH_REASONS:
            err = GeminiInvalidResponseError(
                f"Gemini stopped generation due to content filtering ({finish_reason})."
            )
            err.provider_failure_category = "content_filtered"  # type: ignore[attr-defined]
            raise err
        if finish_reason == "MAX_TOKENS":
            err = GeminiInvalidResponseError(
                "Gemini response was truncated by the output token limit (MAX_TOKENS)."
            )
            err.provider_failure_category = "truncated_response"  # type: ignore[attr-defined]
            raise err

    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        err = GeminiEmptyResponseError("Gemini returned an empty response.")
        err.provider_failure_category = "empty_response"  # type: ignore[attr-defined]
        raise err

    return text.strip()


class GeminiProvider:
    """Thin wrapper around the official Google Gen AI SDK for structured generation."""

    provider_name = "gemini"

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
            f"gemini_last_usage_{id(self)}", default=None
        )
        self._schema_cache_lock = threading.Lock()
        self._complex_schema_cache: set[tuple[str, type[BaseModel]]] = set()

    def is_schema_complexity_cached(
        self,
        response_schema: type[BaseModel],
        *,
        model: str | None = None,
    ) -> bool:
        """Return True if `(model, response_schema)` hit FSA complexity fallback."""
        resolved_model = model if model is not None else self._get_model()
        with self._schema_cache_lock:
            return (resolved_model, response_schema) in self._complex_schema_cache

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
            else os.getenv("GEMINI_API_KEY", "")
        )
        api_key = raw_key.strip()
        if not api_key:
            raise GeminiConfigError("GEMINI_API_KEY is not configured.")
        return api_key

    def _get_model(self) -> str:
        raw_model = (
            self._model_override
            if self._model_override is not None
            else os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        )
        model = raw_model.strip()
        return model or DEFAULT_GEMINI_MODEL

    def get_model(self) -> str:
        """Return the configured Gemini model name."""
        return self._get_model()

    def _get_timeout_ms(self) -> int:
        if self._timeout_override is not None:
            timeout_seconds = self._timeout_override
        else:
            raw_timeout = os.getenv("GEMINI_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)).strip()
            try:
                timeout_seconds = float(raw_timeout) if raw_timeout else DEFAULT_TIMEOUT_SECONDS
            except ValueError as exc:
                raise GeminiConfigError(
                    "GEMINI_TIMEOUT_SECONDS must be a positive number."
                ) from exc

        if timeout_seconds <= 0:
            raise GeminiConfigError("GEMINI_TIMEOUT_SECONDS must be greater than zero.")
        remaining = remaining_llm_budget()
        if remaining is not None:
            if remaining <= 0.0:
                raise GeminiTimeoutError("Gemini request exceeded the active workflow deadline.")
            timeout_seconds = min(timeout_seconds, remaining)
        return max(1, int(timeout_seconds * 1000))

    def _create_client(self) -> genai.Client:
        api_key = self._get_api_key()
        timeout_ms = self._get_timeout_ms()
        return genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(
                timeout=timeout_ms,
                client_args={"verify": truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)},
            ),
        )

    def _create_async_client(self) -> genai.Client:
        """Create a Gemini SDK client configured for deadline-scoped async calls."""
        api_key = self._get_api_key()
        timeout_ms = self._get_timeout_ms()
        verify_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        return genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(
                timeout=timeout_ms,
                client_args={"verify": verify_context},
                async_client_args={
                    "verify": truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                },
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            ),
        )

    def _classify_api_error(self, exc: genai_errors.APIError) -> GeminiProviderError:
        message_lower = str(exc).lower()
        if (
            exc.code in (401, 403)
            or "unauthenticated" in message_lower
            or "permission_denied" in message_lower
            or "api key not valid" in message_lower
        ):
            error: GeminiProviderError = GeminiAuthError("Gemini API authentication failed.")
            error.provider_failure_category = "auth_or_config_failure"  # type: ignore[attr-defined]
        elif exc.code in (408, 504) or "timeout" in message_lower or "deadline" in message_lower:
            error = GeminiTimeoutError("Gemini API request timed out.")
            error.provider_failure_category = "provider_timeout"  # type: ignore[attr-defined]
        elif (
            exc.code == 429
            or "rate limit" in message_lower
            or "resource_exhausted" in message_lower
            or "quota" in message_lower
        ):
            error = GeminiRateLimitError("Gemini API rate limit exceeded.")
            if "quota" in message_lower or "resource_exhausted" in message_lower:
                error.provider_failure_category = "quota_exhaustion"  # type: ignore[attr-defined]
            else:
                error.provider_failure_category = "rate_limit"  # type: ignore[attr-defined]
        else:
            error = GeminiUnavailableError(
                "Gemini API request failed or service is unavailable."
            )
            if isinstance(exc.code, int) and 500 <= exc.code < 600:
                error.provider_failure_category = "provider_server_error"  # type: ignore[attr-defined]
            else:
                error.provider_failure_category = "unknown_provider_error"  # type: ignore[attr-defined]
        error.http_status = exc.code
        return error

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Send a prompt to Gemini and return the raw structured JSON text response."""
        client = self._create_client()
        model = self._get_model()
        self._usage_local.usage = None

        cache_key = (model, response_schema) if response_schema is not None else None
        use_json_only_directly = False
        if cache_key is not None:
            with self._schema_cache_lock:
                use_json_only_directly = cache_key in self._complex_schema_cache

        if use_json_only_directly and response_schema is not None:
            config = genai_types.GenerateContentConfig(
                system_instruction=_append_schema_instruction(
                    system_instruction, response_schema
                ),
                temperature=temperature,
                response_mime_type="application/json",
            )
        else:
            config = genai_types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=response_schema,
            )

        try:
            try:
                mark_current_provider_request_started()
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
            except genai_errors.APIError as exc:
                if (
                    not use_json_only_directly
                    and response_schema is not None
                    and _is_schema_complexity_error(exc)
                ):
                    remaining = remaining_llm_budget()
                    if remaining is not None and remaining <= 0.0:
                        raise GeminiTimeoutError(
                            "Gemini request exceeded the active workflow deadline."
                        )
                    with self._schema_cache_lock:
                        self._complex_schema_cache.add((model, response_schema))
                    # Retry once in JSON-only mode with explicit JSON Schema instructions;
                    # callers still enforce strict Pydantic validation on the returned JSON.
                    fallback_config = genai_types.GenerateContentConfig(
                        system_instruction=_append_schema_instruction(
                            system_instruction, response_schema
                        ),
                        temperature=temperature,
                        response_mime_type="application/json",
                    )
                    response = client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=fallback_config,
                    )
                else:
                    raise
        except (TimeoutError, httpx.TimeoutException) as exc:
            err = GeminiTimeoutError("Gemini API request timed out.")
            err.provider_failure_category = "provider_timeout"  # type: ignore[attr-defined]
            raise err from exc
        except genai_errors.APIError as exc:
            raise self._classify_api_error(exc) from exc
        except (httpx.HTTPError, ConnectionError, OSError) as exc:
            err = GeminiUnavailableError("Unable to connect to the Gemini API.")
            err.provider_failure_category = "connection_failure"  # type: ignore[attr-defined]
            raise err from exc
        except GeminiProviderError:
            raise
        except Exception as exc:
            err = GeminiUnavailableError("Unexpected error communicating with Gemini API.")
            err.provider_failure_category = "unknown_provider_error"  # type: ignore[attr-defined]
            raise err from exc
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()

        self._usage_local.usage = _extract_gemini_usage(response)
        return _extract_verified_gemini_text(response)

    async def agenerate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate structured JSON through the native asynchronous Gemini SDK."""
        client = self._create_async_client()
        async_client = None
        self._async_usage.set(None)
        response: object
        cancelled = False
        try:
            model = self._get_model()
            with self._schema_cache_lock:
                use_json_only_directly = bool(
                    response_schema is not None
                    and (model, response_schema) in self._complex_schema_cache
                )

            if use_json_only_directly and response_schema is not None:
                config = genai_types.GenerateContentConfig(
                    system_instruction=_append_schema_instruction(
                        system_instruction, response_schema
                    ),
                    temperature=temperature,
                    max_output_tokens=8192,
                    response_mime_type="application/json",
                    automatic_continuation=False,
                )
            else:
                config = genai_types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=8192,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                    automatic_continuation=False,
                )

            async_client = client.aio
            try:
                mark_current_provider_request_started()
                response = await async_client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
            except genai_errors.APIError as exc:
                if (
                    not use_json_only_directly
                    and response_schema is not None
                    and _is_schema_complexity_error(exc)
                ):
                    remaining = remaining_llm_budget()
                    if remaining is not None and remaining <= 0.0:
                        raise GeminiTimeoutError(
                            "Gemini request exceeded the active workflow deadline."
                        )
                    with self._schema_cache_lock:
                        self._complex_schema_cache.add((model, response_schema))
                    fallback_config = genai_types.GenerateContentConfig(
                        system_instruction=_append_schema_instruction(
                            system_instruction, response_schema
                        ),
                        temperature=temperature,
                        max_output_tokens=8192,
                        response_mime_type="application/json",
                        automatic_continuation=False,
                    )
                    response = await async_client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=fallback_config,
                    )
                else:
                    raise
        except asyncio.CancelledError:
            cancelled = True
            raise
        except (TimeoutError, httpx.TimeoutException) as exc:
            err = GeminiTimeoutError("Gemini API request timed out.")
            err.provider_failure_category = "provider_timeout"  # type: ignore[attr-defined]
            raise err from exc
        except genai_errors.APIError as exc:
            raise self._classify_api_error(exc) from exc
        except (httpx.HTTPError, ConnectionError, OSError) as exc:
            err = GeminiUnavailableError("Unable to connect to the Gemini API.")
            err.provider_failure_category = "connection_failure"  # type: ignore[attr-defined]
            raise err from exc
        except GeminiProviderError:
            raise
        except Exception as exc:
            err = GeminiUnavailableError(
                "Unexpected error communicating with Gemini API."
            )
            err.provider_failure_category = "unknown_provider_error"  # type: ignore[attr-defined]
            raise err from exc
        finally:
            cleanup_error: BaseException | None = None
            try:
                if async_client is None:
                    async_client = getattr(client, "aio", None)
                aclose = getattr(async_client, "aclose", None)
                if callable(aclose):
                    await aclose()
            except BaseException as exc:
                cleanup_error = exc
            try:
                close = getattr(client, "close", None)
                if callable(close):
                    close()
            except BaseException as exc:
                if cleanup_error is None or isinstance(exc, asyncio.CancelledError):
                    cleanup_error = exc
            if cleanup_error is not None:
                if cancelled and not isinstance(cleanup_error, asyncio.CancelledError):
                    # Preserve the in-flight cancellation while still attempting both closes.
                    pass
                else:
                    raise cleanup_error

        self._async_usage.set(_extract_gemini_usage(response))
        return _extract_verified_gemini_text(response)
