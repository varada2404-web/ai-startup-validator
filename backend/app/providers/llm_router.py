"""Reusable LLM provider-selection and automatic fallback service (Gemini -> Groq)."""

from __future__ import annotations

import asyncio
import math
import random
import re
import time
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from app.providers.gemini import (
    GeminiAuthError,
    GeminiConfigError,
    GeminiEmptyResponseError,
    GeminiInvalidResponseError,
    GeminiProvider,
    GeminiProviderError,
    GeminiRateLimitError,
    GeminiTimeoutError,
    GeminiUnavailableError,
)
from app.providers.groq import (
    GroqAuthError,
    GroqConfigError,
    GroqInvalidResponseError,
    GroqProvider,
    GroqProviderError,
    GroqRateLimitError,
    GroqTimeoutError,
    GroqUnavailableError,
)
from app.providers.llm_budget import (
    BoundedStructuredLLMProvider,
    LLMConcurrencyBudget,
    LLMConcurrencyTimeoutError,
    current_llm_cancel_event,
    current_llm_deadline,
    remaining_llm_budget,
    wrap_structured_llm_provider,
)
from app.providers.structured_output import (
    REPAIR_SYSTEM_INSTRUCTION,
    NormalizationResult,
    OmittedElementRecord,
    PartialRecoveryResult,
    build_repair_prompt,
    extract_pydantic_validation_details,
    format_safe_validation_errors_for_repair,
    normalize_json_response,
    recover_partial_structured_output,
)
from app.schemas.diagnostics import (
    LLMProviderAttemptDetail as LLMProviderAttemptDetail,
)
from app.schemas.diagnostics import (
    ProviderFailureCategory,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


class StructuredLLMProvider(Protocol):
    """Minimal protocol implemented by GeminiProvider and GroqProvider."""

    provider_name: str

    def get_model(self) -> str: ...

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str: ...


_VALID_PROVIDER_FAILURE_CATEGORIES: frozenset[str] = frozenset(
    {
        "auth_or_config_failure",
        "rate_limit",
        "quota_exhaustion",
        "connection_failure",
        "provider_timeout",
        "provider_server_error",
        "budget_acquisition_timeout",
        "content_filtered",
        "truncated_response",
        "empty_response",
        "invalid_structured_output",
        "unknown_provider_error",
    }
)


class StructuredOutputDiagnostics(BaseModel):
    """Safe, secret-free diagnostics for structured JSON generation, repair, and recovery."""

    model_config = ConfigDict(str_strip_whitespace=True)

    primary_provider: str | None = None
    model: str | None = None
    primary_attempt_status: str | None = None
    fallback_provider: str | None = None
    fallback_attempt_status: str | None = None
    normalization_steps: list[str] = Field(default_factory=list)
    initial_parsing_status: str | None = None
    initial_validation_status: str | None = None
    initial_error_category: str | None = None
    raw_json_parsing_outcome: Literal[
        "not_attempted",
        "succeeded",
        "empty_output",
        "malformed_json",
        "invalid_json",
        "truncated_response",
        "non_object_json",
        "response_normalization_failed",
        "failed",
    ] = "not_attempted"
    pydantic_validation_outcome: Literal[
        "not_attempted",
        "succeeded",
        "failed",
    ] = "not_attempted"
    validation_error_category: Literal[
        "none",
        "response_normalization_failed",
        "invalid_json",
        "json_parse_failure",
        "truncated_response",
        "empty_output",
        "non_object_json",
        "missing_required_fields",
        "invalid_field_type",
        "invalid_field_types",
        "invalid_enum",
        "unexpected_fields",
        "schema_validation_failed",
        "schema_validation_failure",
        "repair_attempt_failed",
        "provider_request_failed",
        "provider_failure",
        "other_error",
    ] = "none"
    invalid_llm_output_cause: Literal[
        "json_parsing_failure",
        "truncated_response",
        "response_normalization_failed",
        "schema_validation_failure",
        "empty_output",
        "non_object_json",
        "other_error",
    ] | None = None
    missing_required_fields: list[str] = Field(default_factory=list)
    invalid_field_types: list[str] = Field(default_factory=list)
    invalid_enum_fields: list[str] = Field(default_factory=list)
    unexpected_fields: list[str] = Field(default_factory=list)
    other_validation_error_fields: list[str] = Field(default_factory=list)
    repair_attempted: bool = False
    repair_provider: str | None = None
    repair_result: Literal[
        "not_attempted",
        "succeeded",
        "failed",
        "skipped_budget",
    ] = "not_attempted"
    final_validation_status: Literal[
        "not_attempted",
        "succeeded",
        "partial_recovered",
        "failed",
    ] = "not_attempted"
    partial_recovery_status: Literal[
        "not_attempted",
        "recovered",
        "not_recoverable",
    ] = "not_attempted"
    preserved_findings_count: int = Field(default=0, ge=0)
    rejected_findings_count: int = Field(default=0, ge=0)
    omitted_elements: list[OmittedElementRecord] = Field(default_factory=list)
    total_generation_duration_ms: int | None = Field(default=None, ge=0)


class LLMExecutionMetadata(BaseModel):
    """Safe, secret-free metadata describing which LLM provider fulfilled a request."""

    _attempt_details: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _structured_output_diagnostics: StructuredOutputDiagnostics | None = PrivateAttr(
        default=None
    )

    provider: str = Field(
        ..., description="Identifier of the provider that succeeded ('gemini' or 'groq')."
    )
    model: str = Field(..., description="Model name used by the successful provider.")
    fallback_used: bool = Field(
        default=False,
        description="Whether automatic fallback to the secondary provider was triggered.",
    )
    attempted_providers: list[str] = Field(
        default_factory=list,
        description="Ordered list of providers attempted for this request.",
    )
    fallback_reason: str | None = Field(
        default=None,
        description="Safe error classification explaining why fallback was triggered, if any.",
    )
    operation: str | None = Field(
        default=None,
        description="Logical LLM operation name (e.g. 'query_planning', 'gtm_strategy').",
    )
    total_attempts: int = Field(
        default=1,
        ge=0,
        description="Total actual provider attempts executed for this request.",
    )
    retry_count: int = Field(
        default=0,
        ge=0,
        description="Number of retry attempts executed after initial provider calls.",
    )
    elapsed_ms: int | None = Field(
        default=None,
        ge=0,
        description="Total wall-clock elapsed time in milliseconds.",
    )

    @property
    def attempt_details(self) -> list[dict[str, Any]]:
        """Per-provider classifications and safe usage, kept outside the public schema."""
        return [
            {
                **attempt,
                "usage": dict(attempt["usage"]) if attempt.get("usage") else None,
            }
            for attempt in self._attempt_details
        ]

    @property
    def structured_output_diagnostics(self) -> StructuredOutputDiagnostics | None:
        """Safe structured-output generation diagnostics, kept outside the legacy schema."""
        if self._structured_output_diagnostics is None:
            return None
        return self._structured_output_diagnostics.model_copy(deep=True)


@dataclass(frozen=True)
class StructuredGenerationResult(Generic[SchemaT]):
    """Validated Pydantic schema output paired with safe execution metadata."""

    data: SchemaT
    metadata: LLMExecutionMetadata


class LLMRouterError(Exception):
    """Base exception for LLM provider routing and fallback failures."""


class LLMInvalidOutputError(LLMRouterError):
    """Raised when a model response is not valid JSON or not a JSON object."""

    def __init__(self, message: str, *, attempts: list[dict[str, str]] | None = None) -> None:
        super().__init__(message)
        self.attempts = attempts or []


class LLMEmptyOutputError(LLMInvalidOutputError):
    """Raised when a provider returns no usable response text."""


class LLMMalformedJSONError(LLMInvalidOutputError):
    """Raised when model output is not syntactically valid JSON."""


class LLMTruncatedOutputError(LLMMalformedJSONError):
    """Raised when model output appears truncated mid-JSON or mid-fence."""


class LLMNormalizationError(LLMInvalidOutputError):
    """Raised when a single unambiguous JSON object cannot be normalized from response text."""


class LLMNonObjectJSONError(LLMInvalidOutputError):
    """Raised when valid JSON has a top-level value other than an object."""


class LLMOutputValidationError(LLMRouterError):
    """Raised when parsed model JSON fails Pydantic schema validation."""

    def __init__(
        self,
        message: str,
        *,
        attempts: list[dict[str, str]] | None = None,
        validation_details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts or []
        self.validation_details = validation_details or {}


class LLMAllProvidersFailedError(LLMRouterError):
    """Raised when both primary (Gemini) and fallback (Groq) providers fail."""

    def __init__(
        self,
        message: str,
        *,
        attempts: list[dict[str, str]],
        http_status: int = 503,
        attempt_details: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.http_status = http_status
        self.attempt_details = attempt_details or []


def strip_markdown_fences(raw_text: str) -> str:
    """Remove surrounding markdown code fences if a model wraps JSON output in them."""
    cleaned = raw_text.strip()
    match = _CODE_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def parse_json_object(raw_text: str, *, schema_name: str = "schema") -> dict[str, Any]:
    """Normalize and parse raw model text into a JSON object dictionary."""
    norm = normalize_json_response(raw_text)
    if norm.outcome == "succeeded" and norm.parsed_object is not None:
        return norm.parsed_object
    if norm.outcome == "empty_output":
        err: LLMInvalidOutputError = LLMEmptyOutputError("Model response was empty.")
    elif norm.outcome == "truncated_response":
        err = LLMTruncatedOutputError(
            "Model response appeared truncated before valid JSON completed."
        )
    elif norm.outcome == "non_object_json":
        err = LLMNonObjectJSONError(
            f"Model response JSON must be an object matching {schema_name}."
        )
    elif norm.outcome == "response_normalization_failed":
        err = LLMNormalizationError(
            norm.error_detail or "Could not safely normalize a JSON object from model response."
        )
    else:
        err = LLMMalformedJSONError("Model response could not be parsed as valid JSON.")
    err._normalization_result = norm  # type: ignore[attr-defined]
    err._raw_response = raw_text  # type: ignore[attr-defined]
    raise err


def _classify_provider_failure_category(exc: Exception) -> ProviderFailureCategory:
    """Return a safe, secret-free canonical provider failure classification."""
    if isinstance(exc, LLMConcurrencyTimeoutError):
        return "budget_acquisition_timeout"
    explicit = getattr(exc, "provider_failure_category", None)
    if isinstance(explicit, str) and explicit in _VALID_PROVIDER_FAILURE_CATEGORIES:
        return explicit  # type: ignore[return-value]
    if isinstance(exc, (GeminiConfigError, GeminiAuthError, GroqConfigError, GroqAuthError)):
        return "auth_or_config_failure"
    if isinstance(exc, (GeminiRateLimitError, GroqRateLimitError)):
        msg_lower = str(exc).lower()
        if "quota" in msg_lower or "resource_exhausted" in msg_lower:
            return "quota_exhaustion"
        return "rate_limit"
    if isinstance(exc, (GeminiTimeoutError, GroqTimeoutError, TimeoutError)):
        return "provider_timeout"
    if isinstance(
        exc,
        (
            LLMInvalidOutputError,
            LLMOutputValidationError,
            GeminiInvalidResponseError,
            GroqInvalidResponseError,
        ),
    ):
        return "invalid_structured_output"
    http_status = getattr(exc, "http_status", None)
    if isinstance(http_status, int) and 500 <= http_status < 600:
        return "provider_server_error"
    if isinstance(exc, (ConnectionError, OSError)):
        return "connection_failure"
    return "unknown_provider_error"


def build_structured_output_diagnostics(
    *,
    primary_provider: str | None,
    primary_attempt_status: str | None,
    model: str | None = None,
    fallback_provider: str | None = None,
    fallback_attempt_status: str | None = None,
    final_error: Exception | None = None,
    initial_error: Exception | None = None,
    normalization_steps: list[str] | tuple[str, ...] = (),
    succeeded: bool = False,
    repair_attempted: bool = False,
    repair_provider: str | None = None,
    repair_result: Literal[
        "not_attempted", "succeeded", "failed", "skipped_budget"
    ] = "not_attempted",
    partial_recovery: PartialRecoveryResult | None = None,
    total_generation_duration_ms: int | None = None,
) -> StructuredOutputDiagnostics:
    """Build safe, machine-readable structured-output diagnostics for a generation run."""

    def _classify_single_error(
        err: Exception | None,
    ) -> tuple[str, str, str, str | None, dict[str, Any]]:
        if err is None:
            return ("succeeded", "succeeded", "none", None, {})
        explicit_cat = getattr(err, "provider_failure_category", None)
        if explicit_cat == "content_filtered":
            return ("failed", "not_attempted", "content_filtered", "content_filtered", {})
        if explicit_cat == "truncated_response":
            return (
                "truncated_response",
                "not_attempted",
                "truncated_response",
                "truncated_response",
                {},
            )
        if isinstance(err, (LLMEmptyOutputError, GeminiEmptyResponseError)):
            return ("empty_output", "not_attempted", "empty_output", "empty_output", {})
        if isinstance(err, LLMTruncatedOutputError):
            return (
                "truncated_response",
                "not_attempted",
                "truncated_response",
                "truncated_response",
                {},
            )
        if isinstance(err, LLMNormalizationError):
            return (
                "response_normalization_failed",
                "not_attempted",
                "response_normalization_failed",
                "response_normalization_failed",
                {},
            )
        if isinstance(err, LLMNonObjectJSONError):
            return (
                "non_object_json",
                "not_attempted",
                "non_object_json",
                "non_object_json",
                {},
            )
        if isinstance(err, LLMMalformedJSONError):
            return (
                "invalid_json",
                "not_attempted",
                "invalid_json",
                "json_parsing_failure",
                {},
            )
        if isinstance(err, LLMInvalidOutputError):
            return (
                "invalid_json",
                "not_attempted",
                "invalid_json",
                "json_parsing_failure",
                {},
            )
        if isinstance(err, LLMOutputValidationError):
            details = getattr(err, "validation_details", None) or {}
            cat = str(details.get("validation_error_category", "schema_validation_failed"))
            return ("succeeded", "failed", cat, "schema_validation_failure", details)
        if isinstance(err, ValidationError):
            details = extract_pydantic_validation_details(err)
            return (
                "succeeded",
                "failed",
                details["validation_error_category"],
                "schema_validation_failure",
                details,
            )
        return ("not_attempted", "not_attempted", "provider_request_failed", None, {})

    source_initial = (
        initial_error if initial_error is not None else (None if succeeded else final_error)
    )
    init_parse, init_val, init_cat, init_cause, init_details = _classify_single_error(
        source_initial
    )
    norm_steps = list(normalization_steps)
    if not norm_steps and source_initial is not None:
        norm_res = getattr(source_initial, "_normalization_result", None)
        if isinstance(norm_res, NormalizationResult):
            norm_steps = list(norm_res.normalization_steps)

    if partial_recovery is not None and partial_recovery.recovered:
        return StructuredOutputDiagnostics(
            primary_provider=primary_provider,
            model=model,
            primary_attempt_status=primary_attempt_status,
            fallback_provider=fallback_provider,
            fallback_attempt_status=fallback_attempt_status,
            normalization_steps=norm_steps,
            initial_parsing_status=init_parse,
            initial_validation_status=init_val,
            initial_error_category=init_cat,
            raw_json_parsing_outcome="succeeded",
            pydantic_validation_outcome="failed",
            validation_error_category=init_cat,  # type: ignore[arg-type]
            invalid_llm_output_cause=init_cause,  # type: ignore[arg-type]
            missing_required_fields=list(init_details.get("missing_required_fields", [])),
            invalid_field_types=list(init_details.get("invalid_field_types", [])),
            invalid_enum_fields=list(init_details.get("invalid_enum_fields", [])),
            unexpected_fields=list(init_details.get("unexpected_fields", [])),
            other_validation_error_fields=list(
                init_details.get("other_validation_error_fields", [])
            ),
            repair_attempted=repair_attempted,
            repair_provider=repair_provider,
            repair_result=repair_result,
            final_validation_status="partial_recovered",
            partial_recovery_status="recovered",
            preserved_findings_count=partial_recovery.preserved_findings_count,
            rejected_findings_count=partial_recovery.rejected_findings_count,
            omitted_elements=list(partial_recovery.omitted_elements),
            total_generation_duration_ms=total_generation_duration_ms,
        )

    if succeeded:
        return StructuredOutputDiagnostics(
            primary_provider=primary_provider,
            model=model,
            primary_attempt_status=primary_attempt_status,
            fallback_provider=fallback_provider,
            fallback_attempt_status=fallback_attempt_status,
            normalization_steps=norm_steps,
            initial_parsing_status=init_parse if source_initial is not None else "succeeded",
            initial_validation_status=init_val if source_initial is not None else "succeeded",
            initial_error_category=init_cat if source_initial is not None else "none",
            raw_json_parsing_outcome="succeeded",
            pydantic_validation_outcome="succeeded",
            validation_error_category="none",
            invalid_llm_output_cause=None,
            repair_attempted=repair_attempted,
            repair_provider=repair_provider,
            repair_result=repair_result,
            final_validation_status="succeeded",
            partial_recovery_status="not_attempted",
            total_generation_duration_ms=total_generation_duration_ms,
        )

    final_parse, final_val, final_cat, final_cause, final_details = _classify_single_error(
        final_error
    )
    reported_category = (
        "repair_attempt_failed"
        if (repair_attempted and repair_result == "failed")
        else final_cat
    )
    partial_status: Literal["not_attempted", "recovered", "not_recoverable"] = (
        "not_recoverable"
        if (partial_recovery is not None and not partial_recovery.recovered)
        else "not_attempted"
    )
    return StructuredOutputDiagnostics(
        primary_provider=primary_provider,
        model=model,
        primary_attempt_status=primary_attempt_status,
        fallback_provider=fallback_provider,
        fallback_attempt_status=fallback_attempt_status,
        normalization_steps=norm_steps,
        initial_parsing_status=init_parse,
        initial_validation_status=init_val,
        initial_error_category=init_cat,
        raw_json_parsing_outcome=final_parse,  # type: ignore[arg-type]
        pydantic_validation_outcome=final_val,  # type: ignore[arg-type]
        validation_error_category=reported_category,  # type: ignore[arg-type]
        invalid_llm_output_cause=final_cause,  # type: ignore[arg-type]
        missing_required_fields=list(final_details.get("missing_required_fields", [])),
        invalid_field_types=list(final_details.get("invalid_field_types", [])),
        invalid_enum_fields=list(final_details.get("invalid_enum_fields", [])),
        unexpected_fields=list(final_details.get("unexpected_fields", [])),
        other_validation_error_fields=list(
            final_details.get("other_validation_error_fields", [])
        ),
        repair_attempted=repair_attempted,
        repair_provider=repair_provider,
        repair_result=repair_result,
        final_validation_status="failed",
        partial_recovery_status=partial_status,
        preserved_findings_count=(
            partial_recovery.preserved_findings_count if partial_recovery else 0
        ),
        rejected_findings_count=(
            partial_recovery.rejected_findings_count if partial_recovery else 0
        ),
        omitted_elements=list(partial_recovery.omitted_elements) if partial_recovery else [],
        total_generation_duration_ms=total_generation_duration_ms,
    )


def _classify_error(exc: Exception) -> str:
    """Return a safe, secret-free error type string for metadata and error reporting."""
    if isinstance(exc, (GeminiTimeoutError, GroqTimeoutError, LLMConcurrencyTimeoutError)):
        return "timeout"
    if isinstance(exc, (GeminiRateLimitError, GroqRateLimitError)):
        return "rate_limit"
    if isinstance(exc, (GeminiConfigError, GroqConfigError)):
        return "config_error"
    if isinstance(exc, (GeminiAuthError, GroqAuthError)):
        return "auth_error"
    if isinstance(exc, (GeminiUnavailableError, GroqUnavailableError)):
        return "unavailable"
    if isinstance(exc, (GeminiEmptyResponseError, LLMEmptyOutputError)):
        return "empty_output"
    if isinstance(exc, LLMNonObjectJSONError):
        return "non_object_json"
    if isinstance(exc, LLMMalformedJSONError):
        return "invalid_json"
    if isinstance(
        exc, (GeminiInvalidResponseError, GroqInvalidResponseError, LLMInvalidOutputError)
    ):
        return "invalid_output"
    if isinstance(exc, LLMOutputValidationError):
        return "validation_error"
    return "provider_error"


_TRANSIENT_PROVIDER_FAILURE_CATEGORIES: frozenset[str] = frozenset(
    {
        "rate_limit",
        "provider_server_error",
        "connection_failure",
        "provider_timeout",
    }
)


def _is_transient_provider_error(exc: Exception) -> bool:
    """Return True only for genuinely transient provider/network failures eligible for retry.

    Permanent errors (auth/config, quota exhaustion, invalid model / 4xx, content_filtered,
    malformed JSON, schema validation, concurrency budget exhaustion) return False.
    """
    if isinstance(
        exc,
        (
            LLMConcurrencyTimeoutError,
            LLMInvalidOutputError,
            LLMOutputValidationError,
            GeminiInvalidResponseError,
            GroqInvalidResponseError,
            GeminiConfigError,
            GeminiAuthError,
            GroqConfigError,
            GroqAuthError,
        ),
    ):
        return False
    category = _classify_provider_failure_category(exc)
    return category in _TRANSIENT_PROVIDER_FAILURE_CATEGORIES


def _count_provider_attempts_and_retries(
    attempt_details: list[dict[str, Any]],
) -> tuple[int, int]:
    """Count actual provider calls and retry calls from recorded attempt_details."""
    actual = [
        item
        for item in attempt_details
        if item.get("attempt_status") != "skipped"
    ]
    total_attempts = len(actual)
    retry_count = sum(1 for item in actual if bool(item.get("is_retry")))
    return total_attempts, retry_count


def _is_retryable_primary_error(exc: Exception, *, fallback_on_invalid_output: bool) -> bool:
    """Determine whether a primary-provider failure should trigger fallback.

    Policy:
    - Content-filtered / safety / recitation blocks NEVER fall back to another provider.
    - Auth/config, quota exhaustion, rate-limit, timeout, and provider-unavailable
      failures trigger fallback (symmetrically across Gemini or Groq primary providers).
    - Structured-output / validation failures trigger fallback only when
      `fallback_on_invalid_output` is True.
    - Unrelated programming errors (TypeError, KeyError, AttributeError, ValueError, etc.)
      return False and propagate immediately without triggering fallback.
    """
    if getattr(exc, "provider_failure_category", None) == "content_filtered":
        return False
    if isinstance(
        exc,
        (
            GeminiTimeoutError,
            GeminiRateLimitError,
            GeminiUnavailableError,
            GeminiConfigError,
            GeminiAuthError,
            GroqTimeoutError,
            GroqRateLimitError,
            GroqUnavailableError,
            GroqConfigError,
            GroqAuthError,
        ),
    ):
        return True
    if fallback_on_invalid_output and isinstance(
        exc,
        (
            GeminiInvalidResponseError,
            GroqInvalidResponseError,
            LLMInvalidOutputError,
            LLMOutputValidationError,
        ),
    ):
        return True
    return False


def _determine_combined_http_status(attempts: list[dict[str, str]]) -> int:
    """Choose an appropriate HTTP status code when all providers fail."""
    error_types = [a["error_type"] for a in attempts]
    if all(et == "timeout" for et in error_types):
        return 504
    if any(et in {"invalid_output", "validation_error"} for et in error_types) and error_types[
        -1
    ] in {
        "invalid_output",
        "validation_error",
    }:
        return 502
    return 503


def _async_provider_on_budget(
    provider: StructuredLLMProvider,
    budget: LLMConcurrencyBudget,
) -> BoundedStructuredLLMProvider:
    """Bind one underlying provider directly to the async service's shared budget."""
    if (
        isinstance(provider, BoundedStructuredLLMProvider)
        and provider.budget is budget
        and not isinstance(provider.wrapped_provider, BoundedStructuredLLMProvider)
    ):
        return provider

    underlying = provider
    while isinstance(underlying, BoundedStructuredLLMProvider):
        underlying = underlying.wrapped_provider
    return wrap_structured_llm_provider(underlying, budget)


class LLMFallbackService:
    """Executes structured LLM requests using Gemini first, with automatic Groq fallback."""

    def __init__(
        self,
        primary_provider: StructuredLLMProvider | None = None,
        fallback_provider: StructuredLLMProvider | None = None,
        *,
        enable_fallback: bool = True,
        fallback_on_invalid_output: bool = True,
        fallback_on_concurrency_timeout: bool = False,
        enable_repair: bool = False,
        enable_partial_recovery: bool = False,
        llm_budget: LLMConcurrencyBudget | None = None,
        # Mirrors the existing graph policy default; callers can pass their active policy value.
        minimum_attempt_budget_seconds: float = 5.0,
        max_provider_attempts: int = 3,
        retry_base_delay_seconds: float = 0.75,
        retry_max_delay_seconds: float = 4.0,
        retry_jitter_ratio: float = 0.25,
    ) -> None:
        raw_primary: StructuredLLMProvider = primary_provider or GeminiProvider()
        raw_fallback: StructuredLLMProvider | None = None
        if enable_fallback:
            raw_fallback = (
                fallback_provider if fallback_provider is not None else GroqProvider()
            )
        self._primary: StructuredLLMProvider = (
            wrap_structured_llm_provider(raw_primary, llm_budget)
            if llm_budget is not None
            else raw_primary
        )
        if enable_fallback:
            assert raw_fallback is not None
            self._fallback: StructuredLLMProvider | None = (
                wrap_structured_llm_provider(raw_fallback, llm_budget)
                if llm_budget is not None
                else raw_fallback
            )
        else:
            self._fallback = None
        self._fallback_on_invalid_output = fallback_on_invalid_output
        self._fallback_on_concurrency_timeout = fallback_on_concurrency_timeout
        self._enable_repair = enable_repair
        self._enable_partial_recovery = enable_partial_recovery
        self._llm_budget = llm_budget

        if (
            isinstance(minimum_attempt_budget_seconds, bool)
            or not isinstance(minimum_attempt_budget_seconds, (int, float))
            or not math.isfinite(float(minimum_attempt_budget_seconds))
            or minimum_attempt_budget_seconds < 0.0
        ):
            raise ValueError("minimum_attempt_budget_seconds must be finite and non-negative.")
        self._minimum_attempt_budget_seconds = float(minimum_attempt_budget_seconds)
        if (
            isinstance(max_provider_attempts, bool)
            or not isinstance(max_provider_attempts, int)
            or max_provider_attempts < 1
            or max_provider_attempts > 3
        ):
            raise ValueError("max_provider_attempts must be an integer between 1 and 3.")
        self._max_provider_attempts = max_provider_attempts
        self._retry_base_delay_seconds = max(0.0, float(retry_base_delay_seconds))
        self._retry_max_delay_seconds = max(
            self._retry_base_delay_seconds, float(retry_max_delay_seconds)
        )
        self._retry_jitter_ratio = min(0.5, max(0.0, float(retry_jitter_ratio)))

        async_budget = llm_budget
        if async_budget is None:
            for candidate in (raw_primary, raw_fallback):
                if isinstance(candidate, BoundedStructuredLLMProvider):
                    async_budget = candidate.budget
                    break
        self._async_budget = async_budget or LLMConcurrencyBudget()
        self._async_primary = _async_provider_on_budget(raw_primary, self._async_budget)
        self._async_fallback = (
            _async_provider_on_budget(raw_fallback, self._async_budget)
            if raw_fallback is not None
            else None
        )

    @staticmethod
    def _validate_raw_response(
        raw_response: str,
        response_schema: type[SchemaT],
    ) -> SchemaT:
        """Normalize, parse, and validate provider text using the shared sync/async contract."""
        norm = normalize_json_response(raw_response)
        if norm.outcome != "succeeded" or norm.parsed_object is None:
            parse_json_object(raw_response, schema_name=response_schema.__name__)
            raise LLMMalformedJSONError("Model response could not be parsed as valid JSON.")
        try:
            return response_schema.model_validate(norm.parsed_object)
        except ValidationError as exc:
            val_err = LLMOutputValidationError(
                f"Model response failed {response_schema.__name__} schema validation.",
                validation_details=extract_pydantic_validation_details(exc),
            )
            val_err._raw_response = raw_response  # type: ignore[attr-defined]
            val_err._parsed_object = norm.parsed_object  # type: ignore[attr-defined]
            val_err._normalization_result = norm  # type: ignore[attr-defined]
            raise val_err from exc

    @staticmethod
    def _provider_usage(provider: Any) -> dict[str, int] | None:
        raw_provider = getattr(provider, "wrapped_provider", provider)
        usage = getattr(raw_provider, "last_usage", None)
        if not isinstance(usage, dict):
            return None
        safe_usage = {
            key: value
            for key, value in usage.items()
            if isinstance(key, str) and isinstance(value, int) and not isinstance(value, bool)
        }
        return safe_usage or None

    async def _ainvoke_and_validate(
        self,
        provider: Any,
        *,
        prompt: str,
        system_instruction: str | None,
        response_schema: type[SchemaT],
        temperature: float,
    ) -> tuple[SchemaT, dict[str, int] | None]:
        """Call the bounded native async provider and use shared parse/validation logic."""
        provider_name = getattr(provider, "provider_name", "gemini")
        remaining = remaining_llm_budget()
        if remaining is not None and (
            remaining <= 0.0 or remaining < self._minimum_attempt_budget_seconds
        ):
            error = LLMConcurrencyTimeoutError(provider_name, max(0.0, remaining))
            error.request_started = False
            error.skipped_reason = "insufficient_remaining_budget"
            error.permit_wait_ms = 0
            raise error

        try:
            # Use the absolute deadline so time between budget calculation and
            # entering this context cannot extend the provider attempt window.
            deadline = current_llm_deadline()
            timeout_context = (
                asyncio.timeout_at(deadline)
                if deadline is not None
                else asyncio.timeout(None)
            )
            async with timeout_context:
                raw_response = await provider.agenerate_json(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    temperature=temperature,
                )
        except asyncio.CancelledError:
            raise
        except LLMConcurrencyTimeoutError:
            raise
        except TimeoutError as exc:
            timeout_error: Exception
            if provider_name == "groq":
                timeout_error = GroqTimeoutError("Groq request exceeded the active deadline.")
            else:
                timeout_error = GeminiTimeoutError(
                    "Gemini request exceeded the active deadline."
                )
            raise timeout_error from exc
        except (GeminiEmptyResponseError, GroqInvalidResponseError) as exc:
            empty_error = LLMEmptyOutputError("Model response was empty.")
            empty_error._provider_usage = self._provider_usage(provider)  # type: ignore[attr-defined]
            raise empty_error from exc

        usage = self._provider_usage(provider)
        try:
            validated = self._validate_raw_response(raw_response, response_schema)
        except (LLMInvalidOutputError, LLMOutputValidationError) as exc:
            exc._provider_usage = usage  # type: ignore[attr-defined]
            raise
        return validated, usage

    def _compute_retry_delay_seconds(self, retry_number: int, exc: Exception) -> float:
        """Compute bounded exponential backoff with jitter, honoring Retry-After when present."""
        if self._retry_base_delay_seconds <= 0.0 or self._retry_max_delay_seconds <= 0.0:
            return 0.0
        retry_after = getattr(exc, "retry_after_seconds", None)
        if (
            isinstance(retry_after, (int, float))
            and not isinstance(retry_after, bool)
            and math.isfinite(float(retry_after))
            and float(retry_after) > 0.0
        ):
            # Honor provider Retry-After up to a bounded 8s cap (never exceeding workflow budget).
            return min(max(self._retry_max_delay_seconds, 8.0), float(retry_after))
        category = _classify_provider_failure_category(exc)
        multiplier = 1.5 if category == "rate_limit" else 1.0
        raw_delay = self._retry_base_delay_seconds * multiplier * (2 ** max(0, retry_number - 1))
        capped = min(raw_delay, self._retry_max_delay_seconds)
        if self._retry_jitter_ratio > 0.0 and capped > 0.0:
            jitter_span = capped * self._retry_jitter_ratio
            capped = capped + random.uniform(-jitter_span, jitter_span)
        return min(self._retry_max_delay_seconds, max(0.0, capped))

    def _can_retry_with_budget(self, delay_seconds: float) -> bool:
        """Return True iff cancellation has not been requested and remaining budget allows retry."""
        cancel_event = current_llm_cancel_event()
        if cancel_event is not None and cancel_event.is_set():
            return False
        remaining = remaining_llm_budget()
        if remaining is not None:
            return remaining >= delay_seconds + self._minimum_attempt_budget_seconds
        return True

    def _sleep_sync_with_cancel(self, delay_seconds: float) -> bool:
        """Sleep synchronously in short slices, aborting early on cancel or budget exhaustion."""
        if delay_seconds <= 0.0:
            return self._can_retry_with_budget(0.0)
        end_at = perf_counter() + delay_seconds
        while True:
            cancel_event = current_llm_cancel_event()
            if cancel_event is not None and cancel_event.is_set():
                return False
            remaining_budget = remaining_llm_budget()
            if (
                remaining_budget is not None
                and remaining_budget < self._minimum_attempt_budget_seconds
            ):
                return False
            remaining_sleep = end_at - perf_counter()
            if remaining_sleep <= 0.0:
                return True
            time.sleep(min(0.05, remaining_sleep))

    def _invoke_provider_with_retries_sync(
        self,
        provider: StructuredLLMProvider,
        *,
        prompt: str,
        system_instruction: str | None,
        response_schema: type[SchemaT],
        temperature: float,
        operation: str | None,
        attempt_details: list[dict[str, Any]],
    ) -> SchemaT:
        """Invoke a single sync provider with bounded transient retries + backoff + jitter."""
        last_exc: Exception | None = None
        for attempt_num in range(1, self._max_provider_attempts + 1):
            is_retry = attempt_num > 1
            started = perf_counter()
            try:
                validated = self._invoke_and_validate(
                    provider,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    temperature=temperature,
                )
                duration_ms = max(0, round((perf_counter() - started) * 1000))
                attempt_details.append(
                    self._record_async_attempt(
                        provider,
                        "success",
                        usage=self._provider_usage(provider),
                        duration_ms=duration_ms,
                        operation=operation,
                        attempt_number=attempt_num,
                        is_retry=is_retry,
                    )
                )
                return validated
            except (
                GeminiProviderError,
                GroqProviderError,
                LLMConcurrencyTimeoutError,
                LLMInvalidOutputError,
                LLMOutputValidationError,
            ) as exc:
                last_exc = exc
                duration_ms = max(0, round((perf_counter() - started) * 1000))
                attempt_details.append(
                    self._record_async_attempt(
                        provider,
                        _classify_error(exc),
                        usage=self._provider_usage(provider),
                        duration_ms=duration_ms,
                        error=exc,
                        operation=operation,
                        attempt_number=attempt_num,
                        is_retry=is_retry,
                    )
                )
                if (
                    attempt_num < self._max_provider_attempts
                    and _is_transient_provider_error(exc)
                ):
                    delay = self._compute_retry_delay_seconds(attempt_num, exc)
                    if self._can_retry_with_budget(delay) and self._sleep_sync_with_cancel(delay):
                        continue
                raise
        assert last_exc is not None
        raise last_exc

    async def _ainvoke_provider_with_retries_async(
        self,
        provider: Any,
        *,
        prompt: str,
        system_instruction: str | None,
        response_schema: type[SchemaT],
        temperature: float,
        operation: str | None,
        attempt_details: list[dict[str, Any]],
        has_fallback: bool = False,
    ) -> tuple[SchemaT, dict[str, int] | None]:
        """Invoke a single async provider with bounded transient retries + backoff + jitter."""
        last_exc: Exception | None = None
        for attempt_num in range(1, self._max_provider_attempts + 1):
            is_retry = attempt_num > 1
            started = perf_counter()
            try:
                validated, usage = await self._ainvoke_and_validate(
                    provider,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    temperature=temperature,
                )
                duration_ms = max(0, round((perf_counter() - started) * 1000))
                attempt_details.append(
                    self._record_async_attempt(
                        provider,
                        "success",
                        usage=usage,
                        duration_ms=duration_ms,
                        operation=operation,
                        attempt_number=attempt_num,
                        is_retry=is_retry,
                    )
                )
                return validated, usage
            except asyncio.CancelledError:
                raise
            except (
                GeminiProviderError,
                GroqProviderError,
                LLMConcurrencyTimeoutError,
                LLMInvalidOutputError,
                LLMOutputValidationError,
            ) as exc:
                last_exc = exc
                duration_ms = max(0, round((perf_counter() - started) * 1000))
                attempt_details.append(
                    self._record_async_attempt(
                        provider,
                        _classify_error(exc),
                        usage=getattr(exc, "_provider_usage", None),
                        duration_ms=duration_ms,
                        error=exc,
                        operation=operation,
                        attempt_number=attempt_num,
                        is_retry=is_retry,
                    )
                )
                # When a primary provider times out and a fallback provider is available,
                # fail over immediately instead of burning another 30s timeout window.
                if (
                    has_fallback
                    and _classify_provider_failure_category(exc) == "provider_timeout"
                ):
                    raise
                if (
                    attempt_num < self._max_provider_attempts
                    and _is_transient_provider_error(exc)
                ):
                    delay = self._compute_retry_delay_seconds(attempt_num, exc)
                    if self._can_retry_with_budget(delay):
                        if delay > 0.0:
                            await asyncio.sleep(delay)
                        if self._can_retry_with_budget(0.0):
                            continue
                raise
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _record_async_attempt(
        provider: Any,
        classification: str,
        *,
        usage: dict[str, int] | None = None,
        duration_ms: int | None = None,
        error: Exception | None = None,
        operation: str | None = None,
        attempt_number: int | None = None,
        is_retry: bool = False,
    ) -> dict[str, Any]:
        details = (
            getattr(error, "_llm_attempt_details", None)
            or getattr(provider, "last_attempt_metadata", None)
            or {}
        )
        http_status = getattr(error, "http_status", None) if error is not None else None
        if not isinstance(http_status, int):
            http_status = details.get("http_status")
        request_started = details.get(
            "request_started",
            getattr(error, "request_started", error is None),
        )
        skipped_reason = details.get(
            "skipped_reason", getattr(error, "skipped_reason", None) if error else None
        )
        permit_wait_ms = details.get(
            "permit_wait_ms", getattr(error, "permit_wait_ms", None) if error else None
        )
        model_name = provider.get_model() if hasattr(provider, "get_model") else None
        attempt_status: Literal["succeeded", "failed", "skipped"] = (
            "succeeded"
            if error is None
            else ("skipped" if skipped_reason else "failed")
        )
        failure_category = (
            _classify_provider_failure_category(error) if error is not None else None
        )
        return {
            "provider": getattr(provider, "provider_name", "unknown"),
            "model": model_name if isinstance(model_name, str) else None,
            "operation": operation,
            "attempt_number": attempt_number,
            "is_retry": bool(is_retry),
            "attempt_status": attempt_status,
            "classification": classification,
            "failure_category": failure_category,
            "retryable": _is_transient_provider_error(error) if error is not None else None,
            "request_started": bool(request_started),
            "skipped_reason": skipped_reason,
            "http_status": http_status if isinstance(http_status, int) else None,
            "duration_ms": duration_ms,
            "permit_wait_ms": permit_wait_ms if isinstance(permit_wait_ms, int) else None,
            "usage": dict(usage) if usage else None,
        }

    def _invoke_and_validate(
        self,
        provider: StructuredLLMProvider,
        *,
        prompt: str,
        system_instruction: str | None,
        response_schema: type[SchemaT],
        temperature: float,
    ) -> SchemaT:
        # The synchronous Agent 02 recovery planner runs in a worker thread, so
        # it cannot use asyncio.timeout_at(). Refuse attempts outside the shared
        # Phase B deadline and do not accept responses that arrive after it.
        remaining = remaining_llm_budget()
        if remaining is not None and remaining <= 0.0:
            raise LLMConcurrencyTimeoutError(
                getattr(provider, "provider_name", "unknown"), remaining
            )
        try:
            raw_response = provider.generate_json(
                prompt=prompt,
                system_instruction=system_instruction,
                response_schema=response_schema,
                temperature=temperature,
            )
        except GeminiEmptyResponseError as exc:
            raise LLMEmptyOutputError("Model response was empty.") from exc
        remaining = remaining_llm_budget()
        if remaining is not None and remaining <= 0.0:
            raise LLMConcurrencyTimeoutError(
                getattr(provider, "provider_name", "unknown"), remaining
            )
        return self._validate_raw_response(raw_response, response_schema)

    def _recover_structured_failure_sync(
        self,
        *,
        repair_provider: StructuredLLMProvider,
        initial_exc: Exception,
        response_schema: type[SchemaT],
        primary_name: str,
        primary_attempt_status: str,
        fallback_name: str | None,
        fallback_attempt_status: str | None,
        attempted_providers: list[str],
        attempt_details: list[dict[str, Any]],
        total_started: float,
        allow_repair: bool,
        allow_partial_recovery: bool,
    ) -> tuple[StructuredGenerationResult[SchemaT] | None, StructuredOutputDiagnostics]:
        """Run at most one bounded repair attempt and/or safe partial recovery (sync)."""
        repair_attempted = False
        repair_provider_name: str | None = None
        repair_result: Literal["not_attempted", "succeeded", "failed", "skipped_budget"] = (
            "not_attempted"
        )
        final_exc: Exception = initial_exc
        candidate_parsed: dict[str, Any] | None = getattr(initial_exc, "_parsed_object", None)
        raw_response: str | None = getattr(initial_exc, "_raw_response", None)

        if (
            allow_repair
            and isinstance(initial_exc, (LLMInvalidOutputError, LLMOutputValidationError))
            and isinstance(raw_response, str)
            and raw_response.strip()
        ):
            repair_provider_name = getattr(repair_provider, "provider_name", primary_name)
            remaining = remaining_llm_budget()
            if remaining is not None and (
                remaining <= 0.0 or remaining < self._minimum_attempt_budget_seconds
            ):
                repair_result = "skipped_budget"
            else:
                repair_attempted = True
                repair_prompt = build_repair_prompt(
                    malformed_response=raw_response,
                    response_schema=response_schema,
                    error_summary_lines=format_safe_validation_errors_for_repair(initial_exc),
                )
                repair_started = perf_counter()
                try:
                    repaired = self._invoke_and_validate(
                        repair_provider,
                        prompt=repair_prompt,
                        system_instruction=REPAIR_SYSTEM_INSTRUCTION,
                        response_schema=response_schema,
                        temperature=0.0,
                    )
                    repair_duration_ms = max(0, round((perf_counter() - repair_started) * 1000))
                    attempt_details.append(
                        self._record_async_attempt(
                            repair_provider,
                            "repair_success",
                            usage=self._provider_usage(repair_provider),
                            duration_ms=repair_duration_ms,
                        )
                    )
                    model_name = (
                        repair_provider.get_model()
                        if hasattr(repair_provider, "get_model")
                        else "unknown"
                    )
                    diag = build_structured_output_diagnostics(
                        primary_provider=primary_name,
                        model=model_name,
                        primary_attempt_status=primary_attempt_status,
                        fallback_provider=fallback_name,
                        fallback_attempt_status=fallback_attempt_status,
                        initial_error=initial_exc,
                        succeeded=True,
                        repair_attempted=True,
                        repair_provider=repair_provider_name,
                        repair_result="succeeded",
                        total_generation_duration_ms=max(
                            0, round((perf_counter() - total_started) * 1000)
                        ),
                    )
                    metadata = LLMExecutionMetadata(
                        provider=repair_provider_name,
                        model=model_name,
                        fallback_used=fallback_name is not None,
                        attempted_providers=list(attempted_providers),
                        fallback_reason=primary_attempt_status if fallback_name else None,
                    )
                    metadata._attempt_details = attempt_details
                    metadata._structured_output_diagnostics = diag
                    return StructuredGenerationResult(data=repaired, metadata=metadata), diag
                except (
                    GeminiProviderError,
                    GroqProviderError,
                    LLMConcurrencyTimeoutError,
                    LLMInvalidOutputError,
                    LLMOutputValidationError,
                ) as repair_exc:
                    repair_result = "failed"
                    final_exc = repair_exc
                    repair_parsed = getattr(repair_exc, "_parsed_object", None)
                    if isinstance(repair_parsed, dict):
                        candidate_parsed = repair_parsed
                    attempt_details.append(
                        self._record_async_attempt(
                            repair_provider,
                            f"repair_{_classify_error(repair_exc)}",
                            usage=self._provider_usage(repair_provider),
                            duration_ms=max(0, round((perf_counter() - repair_started) * 1000)),
                            error=repair_exc,
                        )
                    )

        partial_res: PartialRecoveryResult | None = None
        if allow_partial_recovery and isinstance(candidate_parsed, dict):
            partial_res = recover_partial_structured_output(candidate_parsed, response_schema)
            if partial_res.recovered and partial_res.model is not None:
                model_name = (
                    repair_provider.get_model()
                    if hasattr(repair_provider, "get_model")
                    else "unknown"
                )
                provider_name = getattr(repair_provider, "provider_name", primary_name)
                diag = build_structured_output_diagnostics(
                    primary_provider=primary_name,
                    model=model_name,
                    primary_attempt_status=primary_attempt_status,
                    fallback_provider=fallback_name,
                    fallback_attempt_status=fallback_attempt_status,
                    initial_error=initial_exc,
                    final_error=final_exc,
                    succeeded=False,
                    repair_attempted=repair_attempted,
                    repair_provider=repair_provider_name,
                    repair_result=repair_result,
                    partial_recovery=partial_res,
                    total_generation_duration_ms=max(
                        0, round((perf_counter() - total_started) * 1000)
                    ),
                )
                metadata = LLMExecutionMetadata(
                    provider=provider_name,
                    model=model_name,
                    fallback_used=fallback_name is not None,
                    attempted_providers=list(attempted_providers),
                    fallback_reason=primary_attempt_status if fallback_name else None,
                )
                metadata._attempt_details = attempt_details
                metadata._structured_output_diagnostics = diag
                return (
                    StructuredGenerationResult(
                        data=partial_res.model,  # type: ignore[arg-type]
                        metadata=metadata,
                    ),
                    diag,
                )

        model_name = (
            repair_provider.get_model() if hasattr(repair_provider, "get_model") else None
        )
        diag = build_structured_output_diagnostics(
            primary_provider=primary_name,
            model=model_name if isinstance(model_name, str) else None,
            primary_attempt_status=primary_attempt_status,
            fallback_provider=fallback_name,
            fallback_attempt_status=fallback_attempt_status,
            initial_error=initial_exc,
            final_error=final_exc,
            succeeded=False,
            repair_attempted=repair_attempted,
            repair_provider=repair_provider_name,
            repair_result=repair_result,
            partial_recovery=partial_res,
            total_generation_duration_ms=max(0, round((perf_counter() - total_started) * 1000)),
        )
        return None, diag

    async def _recover_structured_failure_async(
        self,
        *,
        repair_provider: Any,
        initial_exc: Exception,
        response_schema: type[SchemaT],
        primary_name: str,
        primary_attempt_status: str,
        fallback_name: str | None,
        fallback_attempt_status: str | None,
        attempted_providers: list[str],
        attempt_details: list[dict[str, Any]],
        total_started: float,
        allow_repair: bool,
        allow_partial_recovery: bool,
    ) -> tuple[StructuredGenerationResult[SchemaT] | None, StructuredOutputDiagnostics]:
        """Run at most one bounded repair attempt and/or safe partial recovery (async)."""
        repair_attempted = False
        repair_provider_name: str | None = None
        repair_result: Literal["not_attempted", "succeeded", "failed", "skipped_budget"] = (
            "not_attempted"
        )
        final_exc: Exception = initial_exc
        candidate_parsed: dict[str, Any] | None = getattr(initial_exc, "_parsed_object", None)
        raw_response: str | None = getattr(initial_exc, "_raw_response", None)

        if (
            allow_repair
            and isinstance(initial_exc, (LLMInvalidOutputError, LLMOutputValidationError))
            and isinstance(raw_response, str)
            and raw_response.strip()
        ):
            repair_provider_name = getattr(repair_provider, "provider_name", primary_name)
            remaining = remaining_llm_budget()
            if remaining is not None and (
                remaining <= 0.0 or remaining < self._minimum_attempt_budget_seconds
            ):
                repair_result = "skipped_budget"
            else:
                repair_attempted = True
                repair_prompt = build_repair_prompt(
                    malformed_response=raw_response,
                    response_schema=response_schema,
                    error_summary_lines=format_safe_validation_errors_for_repair(initial_exc),
                )
                repair_started = perf_counter()
                try:
                    repaired, usage = await self._ainvoke_and_validate(
                        repair_provider,
                        prompt=repair_prompt,
                        system_instruction=REPAIR_SYSTEM_INSTRUCTION,
                        response_schema=response_schema,
                        temperature=0.0,
                    )
                    repair_duration_ms = max(0, round((perf_counter() - repair_started) * 1000))
                    attempt_details.append(
                        self._record_async_attempt(
                            repair_provider,
                            "repair_success",
                            usage=usage,
                            duration_ms=repair_duration_ms,
                        )
                    )
                    model_name = (
                        repair_provider.get_model()
                        if hasattr(repair_provider, "get_model")
                        else "unknown"
                    )
                    diag = build_structured_output_diagnostics(
                        primary_provider=primary_name,
                        model=model_name,
                        primary_attempt_status=primary_attempt_status,
                        fallback_provider=fallback_name,
                        fallback_attempt_status=fallback_attempt_status,
                        initial_error=initial_exc,
                        succeeded=True,
                        repair_attempted=True,
                        repair_provider=repair_provider_name,
                        repair_result="succeeded",
                        total_generation_duration_ms=max(
                            0, round((perf_counter() - total_started) * 1000)
                        ),
                    )
                    metadata = LLMExecutionMetadata(
                        provider=repair_provider_name,
                        model=model_name,
                        fallback_used=fallback_name is not None,
                        attempted_providers=list(attempted_providers),
                        fallback_reason=primary_attempt_status if fallback_name else None,
                    )
                    metadata._attempt_details = attempt_details
                    metadata._structured_output_diagnostics = diag
                    return StructuredGenerationResult(data=repaired, metadata=metadata), diag
                except asyncio.CancelledError:
                    raise
                except (
                    GeminiProviderError,
                    GroqProviderError,
                    LLMConcurrencyTimeoutError,
                    LLMInvalidOutputError,
                    LLMOutputValidationError,
                ) as repair_exc:
                    repair_result = "failed"
                    final_exc = repair_exc
                    repair_parsed = getattr(repair_exc, "_parsed_object", None)
                    if isinstance(repair_parsed, dict):
                        candidate_parsed = repair_parsed
                    attempt_details.append(
                        self._record_async_attempt(
                            repair_provider,
                            f"repair_{_classify_error(repair_exc)}",
                            usage=getattr(repair_exc, "_provider_usage", None),
                            duration_ms=max(0, round((perf_counter() - repair_started) * 1000)),
                            error=repair_exc,
                        )
                    )

        partial_res: PartialRecoveryResult | None = None
        if allow_partial_recovery and isinstance(candidate_parsed, dict):
            partial_res = recover_partial_structured_output(candidate_parsed, response_schema)
            if partial_res.recovered and partial_res.model is not None:
                model_name = (
                    repair_provider.get_model()
                    if hasattr(repair_provider, "get_model")
                    else "unknown"
                )
                provider_name = getattr(repair_provider, "provider_name", primary_name)
                diag = build_structured_output_diagnostics(
                    primary_provider=primary_name,
                    model=model_name,
                    primary_attempt_status=primary_attempt_status,
                    fallback_provider=fallback_name,
                    fallback_attempt_status=fallback_attempt_status,
                    initial_error=initial_exc,
                    final_error=final_exc,
                    succeeded=False,
                    repair_attempted=repair_attempted,
                    repair_provider=repair_provider_name,
                    repair_result=repair_result,
                    partial_recovery=partial_res,
                    total_generation_duration_ms=max(
                        0, round((perf_counter() - total_started) * 1000)
                    ),
                )
                metadata = LLMExecutionMetadata(
                    provider=provider_name,
                    model=model_name,
                    fallback_used=fallback_name is not None,
                    attempted_providers=list(attempted_providers),
                    fallback_reason=primary_attempt_status if fallback_name else None,
                )
                metadata._attempt_details = attempt_details
                metadata._structured_output_diagnostics = diag
                return (
                    StructuredGenerationResult(
                        data=partial_res.model,  # type: ignore[arg-type]
                        metadata=metadata,
                    ),
                    diag,
                )

        model_name = (
            repair_provider.get_model() if hasattr(repair_provider, "get_model") else None
        )
        diag = build_structured_output_diagnostics(
            primary_provider=primary_name,
            model=model_name if isinstance(model_name, str) else None,
            primary_attempt_status=primary_attempt_status,
            fallback_provider=fallback_name,
            fallback_attempt_status=fallback_attempt_status,
            initial_error=initial_exc,
            final_error=final_exc,
            succeeded=False,
            repair_attempted=repair_attempted,
            repair_provider=repair_provider_name,
            repair_result=repair_result,
            partial_recovery=partial_res,
            total_generation_duration_ms=max(0, round((perf_counter() - total_started) * 1000)),
        )
        return None, diag

    def generate_structured(
        self,
        *,
        prompt: str,
        system_instruction: str | None,
        response_schema: type[SchemaT],
        temperature: float = 0.2,
        allow_repair: bool | None = None,
        allow_partial_recovery: bool | None = None,
        operation: str | None = None,
    ) -> StructuredGenerationResult[SchemaT]:
        """Generate and validate a Pydantic schema using Gemini primary and Groq fallback."""
        use_repair = self._enable_repair if allow_repair is None else allow_repair
        use_partial = (
            self._enable_partial_recovery
            if allow_partial_recovery is None
            else allow_partial_recovery
        )
        primary_name = getattr(self._primary, "provider_name", "gemini")
        attempts: list[dict[str, str]] = []
        attempt_details: list[dict[str, Any]] = []
        total_started = perf_counter()

        try:
            validated = self._invoke_provider_with_retries_sync(
                self._primary,
                prompt=prompt,
                system_instruction=system_instruction,
                response_schema=response_schema,
                temperature=temperature,
                operation=operation,
                attempt_details=attempt_details,
            )
            total_duration_ms = max(0, round((perf_counter() - total_started) * 1000))
            model_name = (
                self._primary.get_model() if hasattr(self._primary, "get_model") else "unknown"
            )
            total_att, retry_cnt = _count_provider_attempts_and_retries(attempt_details)
            metadata = LLMExecutionMetadata(
                provider=primary_name,
                model=model_name,
                fallback_used=False,
                attempted_providers=[primary_name],
                fallback_reason=None,
                operation=operation,
                total_attempts=total_att,
                retry_count=retry_cnt,
                elapsed_ms=total_duration_ms,
            )
            metadata._attempt_details = attempt_details
            metadata._structured_output_diagnostics = build_structured_output_diagnostics(
                primary_provider=primary_name,
                model=model_name,
                primary_attempt_status="succeeded",
                succeeded=True,
                total_generation_duration_ms=total_duration_ms,
            )
            return StructuredGenerationResult(data=validated, metadata=metadata)
        except (
            GeminiProviderError,
            GroqProviderError,
            LLMConcurrencyTimeoutError,
            LLMInvalidOutputError,
            LLMOutputValidationError,
        ) as primary_exc:
            primary_error_type = _classify_error(primary_exc)
            attempts.append({"provider": primary_name, "error_type": primary_error_type})

            if isinstance(primary_exc, LLMConcurrencyTimeoutError):
                if not self._fallback_on_concurrency_timeout or self._fallback is None:
                    timeout_err = GeminiTimeoutError(
                        "Timed out waiting for Gemini concurrency capacity."
                    )
                    timeout_err.attempt_details = attempt_details  # type: ignore[attr-defined]
                    timeout_err.structured_output_diagnostics = (  # type: ignore[attr-defined]
                        build_structured_output_diagnostics(
                            primary_provider=primary_name,
                            primary_attempt_status=primary_error_type,
                            final_error=primary_exc,
                            total_generation_duration_ms=max(
                                0, round((perf_counter() - total_started) * 1000)
                            ),
                        )
                    )
                    raise timeout_err from primary_exc
            elif self._fallback is None or not _is_retryable_primary_error(
                primary_exc,
                fallback_on_invalid_output=self._fallback_on_invalid_output,
            ):
                if isinstance(primary_exc, (LLMInvalidOutputError, LLMOutputValidationError)):
                    recovered, diag = self._recover_structured_failure_sync(
                        repair_provider=self._primary,
                        initial_exc=primary_exc,
                        response_schema=response_schema,
                        primary_name=primary_name,
                        primary_attempt_status=primary_error_type,
                        fallback_name=None,
                        fallback_attempt_status=None,
                        attempted_providers=[primary_name],
                        attempt_details=attempt_details,
                        total_started=total_started,
                        allow_repair=use_repair,
                        allow_partial_recovery=use_partial,
                    )
                    if recovered is not None:
                        return recovered
                    primary_exc.attempt_details = attempt_details  # type: ignore[attr-defined]
                    primary_exc.structured_output_diagnostics = diag  # type: ignore[attr-defined]
                    raise
                primary_exc.attempt_details = attempt_details  # type: ignore[attr-defined]
                primary_exc.structured_output_diagnostics = (  # type: ignore[attr-defined]
                    build_structured_output_diagnostics(
                        primary_provider=primary_name,
                        primary_attempt_status=primary_error_type,
                        final_error=primary_exc,
                        total_generation_duration_ms=max(
                            0, round((perf_counter() - total_started) * 1000)
                        ),
                    )
                )
                raise

            fallback_name = getattr(self._fallback, "provider_name", "groq")
            try:
                validated = self._invoke_provider_with_retries_sync(
                    self._fallback,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    temperature=temperature,
                    operation=operation,
                    attempt_details=attempt_details,
                )
                total_duration_ms = max(0, round((perf_counter() - total_started) * 1000))
                fallback_model = (
                    self._fallback.get_model()
                    if hasattr(self._fallback, "get_model")
                    else "unknown"
                )
                total_att, retry_cnt = _count_provider_attempts_and_retries(attempt_details)
                metadata = LLMExecutionMetadata(
                    provider=fallback_name,
                    model=fallback_model,
                    fallback_used=True,
                    attempted_providers=[primary_name, fallback_name],
                    fallback_reason=primary_error_type,
                    operation=operation,
                    total_attempts=total_att,
                    retry_count=retry_cnt,
                    elapsed_ms=total_duration_ms,
                )
                metadata._attempt_details = attempt_details
                metadata._structured_output_diagnostics = build_structured_output_diagnostics(
                    primary_provider=primary_name,
                    model=fallback_model,
                    primary_attempt_status=primary_error_type,
                    fallback_provider=fallback_name,
                    fallback_attempt_status="succeeded",
                    succeeded=True,
                    total_generation_duration_ms=total_duration_ms,
                )
                return StructuredGenerationResult(data=validated, metadata=metadata)
            except LLMOutputValidationError as fallback_val_exc:
                attempts.append({"provider": fallback_name, "error_type": "validation_error"})
                recovered, diag = self._recover_structured_failure_sync(
                    repair_provider=self._fallback,
                    initial_exc=fallback_val_exc,
                    response_schema=response_schema,
                    primary_name=primary_name,
                    primary_attempt_status=primary_error_type,
                    fallback_name=fallback_name,
                    fallback_attempt_status="validation_error",
                    attempted_providers=[primary_name, fallback_name],
                    attempt_details=attempt_details,
                    total_started=total_started,
                    allow_repair=use_repair,
                    allow_partial_recovery=use_partial,
                )
                if recovered is not None:
                    return recovered
                val_err = LLMOutputValidationError(
                    f"Fallback provider '{fallback_name}' output failed "
                    f"{response_schema.__name__} schema validation.",
                    attempts=attempts,
                    validation_details=fallback_val_exc.validation_details,
                )
                val_err.attempt_details = attempt_details  # type: ignore[attr-defined]
                val_err.structured_output_diagnostics = diag  # type: ignore[attr-defined]
                raise val_err from fallback_val_exc
            except LLMInvalidOutputError as fallback_json_exc:
                fallback_error_type = _classify_error(fallback_json_exc)
                attempts.append({"provider": fallback_name, "error_type": fallback_error_type})
                # Prefer repairing a parsed primary response if fallback failed JSON parsing.
                repair_target_exc: Exception = fallback_json_exc
                repair_target_provider: StructuredLLMProvider = self._fallback
                if (
                    getattr(fallback_json_exc, "_parsed_object", None) is None
                    and getattr(primary_exc, "_parsed_object", None) is not None
                ):
                    repair_target_exc = primary_exc
                    repair_target_provider = self._primary
                recovered, diag = self._recover_structured_failure_sync(
                    repair_provider=repair_target_provider,
                    initial_exc=repair_target_exc,
                    response_schema=response_schema,
                    primary_name=primary_name,
                    primary_attempt_status=primary_error_type,
                    fallback_name=fallback_name,
                    fallback_attempt_status=fallback_error_type,
                    attempted_providers=[primary_name, fallback_name],
                    attempt_details=attempt_details,
                    total_started=total_started,
                    allow_repair=use_repair,
                    allow_partial_recovery=use_partial,
                )
                if recovered is not None:
                    return recovered
                json_err = LLMInvalidOutputError(
                    f"Fallback provider '{fallback_name}' returned unreadable JSON.",
                    attempts=attempts,
                )
                json_err.attempt_details = attempt_details  # type: ignore[attr-defined]
                json_err.structured_output_diagnostics = diag  # type: ignore[attr-defined]
                raise json_err from fallback_json_exc
            except (
                GroqProviderError,
                GeminiProviderError,
                LLMConcurrencyTimeoutError,
            ) as fallback_exc:
                fallback_error_type = _classify_error(fallback_exc)
                attempts.append({"provider": fallback_name, "error_type": fallback_error_type})
                # If primary returned a malformed/schema-invalid output and fallback failed
                # with a provider error, we can still attempt repair/partial recovery on primary!
                if isinstance(primary_exc, (LLMInvalidOutputError, LLMOutputValidationError)):
                    recovered, diag = self._recover_structured_failure_sync(
                        repair_provider=self._primary,
                        initial_exc=primary_exc,
                        response_schema=response_schema,
                        primary_name=primary_name,
                        primary_attempt_status=primary_error_type,
                        fallback_name=fallback_name,
                        fallback_attempt_status=fallback_error_type,
                        attempted_providers=[primary_name, fallback_name],
                        attempt_details=attempt_details,
                        total_started=total_started,
                        allow_repair=use_repair,
                        allow_partial_recovery=use_partial,
                    )
                    if recovered is not None:
                        return recovered
                all_err = LLMAllProvidersFailedError(
                    "All configured LLM providers failed to fulfill the request.",
                    attempts=attempts,
                    http_status=_determine_combined_http_status(attempts),
                    attempt_details=attempt_details,
                )
                all_err.structured_output_diagnostics = (  # type: ignore[attr-defined]
                    build_structured_output_diagnostics(
                        primary_provider=primary_name,
                        primary_attempt_status=primary_error_type,
                        fallback_provider=fallback_name,
                        fallback_attempt_status=fallback_error_type,
                        final_error=fallback_exc,
                        total_generation_duration_ms=max(
                            0, round((perf_counter() - total_started) * 1000)
                        ),
                    )
                )
                raise all_err from fallback_exc

    async def agenerate_structured(
        self,
        *,
        prompt: str,
        system_instruction: str | None,
        response_schema: type[SchemaT],
        temperature: float = 0.2,
        allow_repair: bool | None = None,
        allow_partial_recovery: bool | None = None,
        operation: str | None = None,
    ) -> StructuredGenerationResult[SchemaT]:
        """Generate and validate structured output using native async providers."""
        use_repair = self._enable_repair if allow_repair is None else allow_repair
        use_partial = (
            self._enable_partial_recovery
            if allow_partial_recovery is None
            else allow_partial_recovery
        )
        primary = self._async_primary
        fallback = self._async_fallback
        primary_name = getattr(primary, "provider_name", "gemini")
        attempts: list[dict[str, str]] = []
        attempt_details: list[dict[str, Any]] = []
        total_started = perf_counter()

        try:
            validated, usage = await self._ainvoke_provider_with_retries_async(
                primary,
                prompt=prompt,
                system_instruction=system_instruction,
                response_schema=response_schema,
                temperature=temperature,
                operation=operation,
                attempt_details=attempt_details,
                has_fallback=fallback is not None,
            )
        except asyncio.CancelledError:
            raise
        except (
            GeminiProviderError,
            GroqProviderError,
            LLMConcurrencyTimeoutError,
            LLMInvalidOutputError,
            LLMOutputValidationError,
        ) as primary_exc:
            primary_error_type = _classify_error(primary_exc)
            attempts.append({"provider": primary_name, "error_type": primary_error_type})

            if isinstance(primary_exc, LLMConcurrencyTimeoutError):
                if not self._fallback_on_concurrency_timeout or fallback is None:
                    timeout_error = GeminiTimeoutError(
                        "Timed out waiting for Gemini concurrency capacity."
                    )
                    timeout_error.attempt_details = attempt_details
                    timeout_error.structured_output_diagnostics = (  # type: ignore[attr-defined]
                        build_structured_output_diagnostics(
                            primary_provider=primary_name,
                            primary_attempt_status=primary_error_type,
                            final_error=primary_exc,
                            total_generation_duration_ms=max(
                                0, round((perf_counter() - total_started) * 1000)
                            ),
                        )
                    )
                    raise timeout_error from primary_exc
            elif fallback is None or not _is_retryable_primary_error(
                primary_exc,
                fallback_on_invalid_output=self._fallback_on_invalid_output,
            ):
                if isinstance(primary_exc, (LLMInvalidOutputError, LLMOutputValidationError)):
                    recovered, diag = await self._recover_structured_failure_async(
                        repair_provider=primary,
                        initial_exc=primary_exc,
                        response_schema=response_schema,
                        primary_name=primary_name,
                        primary_attempt_status=primary_error_type,
                        fallback_name=None,
                        fallback_attempt_status=None,
                        attempted_providers=[primary_name],
                        attempt_details=attempt_details,
                        total_started=total_started,
                        allow_repair=use_repair,
                        allow_partial_recovery=use_partial,
                    )
                    if recovered is not None:
                        return recovered
                    primary_exc.attempt_details = attempt_details
                    primary_exc.structured_output_diagnostics = diag  # type: ignore[attr-defined]
                    raise
                primary_exc.attempt_details = attempt_details
                primary_exc.structured_output_diagnostics = (  # type: ignore[attr-defined]
                    build_structured_output_diagnostics(
                        primary_provider=primary_name,
                        primary_attempt_status=primary_error_type,
                        final_error=primary_exc,
                        total_generation_duration_ms=max(
                            0, round((perf_counter() - total_started) * 1000)
                        ),
                    )
                )
                raise

            fallback_name = getattr(fallback, "provider_name", "groq")
            remaining = remaining_llm_budget()
            if remaining is not None and (
                remaining <= 0.0 or remaining < self._minimum_attempt_budget_seconds
            ):
                # If primary had a parsed object and partial recovery is enabled, recover safely
                # without making any additional LLM call!
                if use_partial and isinstance(
                    primary_exc, (LLMInvalidOutputError, LLMOutputValidationError)
                ):
                    recovered, _ = await self._recover_structured_failure_async(
                        repair_provider=primary,
                        initial_exc=primary_exc,
                        response_schema=response_schema,
                        primary_name=primary_name,
                        primary_attempt_status=primary_error_type,
                        fallback_name=fallback_name,
                        fallback_attempt_status="skipped",
                        attempted_providers=[primary_name],
                        attempt_details=attempt_details,
                        total_started=total_started,
                        allow_repair=False,
                        allow_partial_recovery=True,
                    )
                    if recovered is not None:
                        return recovered
                fallback_timeout = LLMConcurrencyTimeoutError(
                    fallback_name, max(0.0, remaining)
                )
                fallback_timeout.request_started = False
                fallback_timeout.skipped_reason = "insufficient_remaining_budget"
                fallback_timeout.permit_wait_ms = 0
                attempts.append(
                    {"provider": fallback_name, "error_type": _classify_error(fallback_timeout)}
                )
                attempt_details.append(
                    self._record_async_attempt(
                        fallback,
                        _classify_error(fallback_timeout),
                        duration_ms=0,
                        error=fallback_timeout,
                    )
                )
                error = LLMAllProvidersFailedError(
                    "Primary provider failed and the fallback could not start before the deadline.",
                    attempts=attempts,
                    http_status=_determine_combined_http_status(attempts),
                    attempt_details=attempt_details,
                )
                error.structured_output_diagnostics = (  # type: ignore[attr-defined]
                    build_structured_output_diagnostics(
                        primary_provider=primary_name,
                        primary_attempt_status=primary_error_type,
                        fallback_provider=fallback_name,
                        fallback_attempt_status="skipped",
                        final_error=fallback_timeout,
                        total_generation_duration_ms=max(
                            0, round((perf_counter() - total_started) * 1000)
                        ),
                    )
                )
                raise error from primary_exc

            try:
                validated, usage = await self._ainvoke_provider_with_retries_async(
                    fallback,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    temperature=temperature,
                    operation=operation,
                    attempt_details=attempt_details,
                )
                fallback_model = (
                    fallback.get_model() if hasattr(fallback, "get_model") else "unknown"
                )
                total_duration_ms = max(0, round((perf_counter() - total_started) * 1000))
                total_att, retry_cnt = _count_provider_attempts_and_retries(attempt_details)
                metadata = LLMExecutionMetadata(
                    provider=fallback_name,
                    model=fallback_model,
                    fallback_used=True,
                    attempted_providers=[primary_name, fallback_name],
                    fallback_reason=primary_error_type,
                    operation=operation,
                    total_attempts=total_att,
                    retry_count=retry_cnt,
                    elapsed_ms=total_duration_ms,
                )
                metadata._attempt_details = attempt_details
                metadata._structured_output_diagnostics = build_structured_output_diagnostics(
                    primary_provider=primary_name,
                    model=fallback_model,
                    primary_attempt_status=primary_error_type,
                    fallback_provider=fallback_name,
                    fallback_attempt_status="succeeded",
                    succeeded=True,
                    total_generation_duration_ms=total_duration_ms,
                )
                return StructuredGenerationResult(data=validated, metadata=metadata)
            except asyncio.CancelledError:
                raise
            except LLMOutputValidationError as fallback_val_exc:
                attempts.append({"provider": fallback_name, "error_type": "validation_error"})
                recovered, diag = await self._recover_structured_failure_async(
                    repair_provider=fallback,
                    initial_exc=fallback_val_exc,
                    response_schema=response_schema,
                    primary_name=primary_name,
                    primary_attempt_status=primary_error_type,
                    fallback_name=fallback_name,
                    fallback_attempt_status="validation_error",
                    attempted_providers=[primary_name, fallback_name],
                    attempt_details=attempt_details,
                    total_started=total_started,
                    allow_repair=use_repair,
                    allow_partial_recovery=use_partial,
                )
                if recovered is not None:
                    return recovered
                error = LLMOutputValidationError(
                    f"Fallback provider '{fallback_name}' output failed "
                    f"{response_schema.__name__} schema validation.",
                    attempts=attempts,
                    validation_details=fallback_val_exc.validation_details,
                )
                error.attempt_details = attempt_details
                error.structured_output_diagnostics = diag  # type: ignore[attr-defined]
                raise error from fallback_val_exc
            except LLMInvalidOutputError as fallback_json_exc:
                fallback_error_type = _classify_error(fallback_json_exc)
                attempts.append({"provider": fallback_name, "error_type": fallback_error_type})
                repair_target_exc_async: Exception = fallback_json_exc
                repair_target_provider_async: Any = fallback
                if (
                    getattr(fallback_json_exc, "_parsed_object", None) is None
                    and getattr(primary_exc, "_parsed_object", None) is not None
                ):
                    repair_target_exc_async = primary_exc
                    repair_target_provider_async = primary
                recovered, diag = await self._recover_structured_failure_async(
                    repair_provider=repair_target_provider_async,
                    initial_exc=repair_target_exc_async,
                    response_schema=response_schema,
                    primary_name=primary_name,
                    primary_attempt_status=primary_error_type,
                    fallback_name=fallback_name,
                    fallback_attempt_status=fallback_error_type,
                    attempted_providers=[primary_name, fallback_name],
                    attempt_details=attempt_details,
                    total_started=total_started,
                    allow_repair=use_repair,
                    allow_partial_recovery=use_partial,
                )
                if recovered is not None:
                    return recovered
                error = LLMInvalidOutputError(
                    f"Fallback provider '{fallback_name}' returned unreadable JSON.",
                    attempts=attempts,
                )
                error.attempt_details = attempt_details
                error.structured_output_diagnostics = diag  # type: ignore[attr-defined]
                raise error from fallback_json_exc
            except (
                GeminiProviderError,
                GroqProviderError,
                LLMConcurrencyTimeoutError,
            ) as fallback_exc:
                fallback_error_type = _classify_error(fallback_exc)
                attempts.append({"provider": fallback_name, "error_type": fallback_error_type})
                if isinstance(primary_exc, (LLMInvalidOutputError, LLMOutputValidationError)):
                    recovered, diag = await self._recover_structured_failure_async(
                        repair_provider=primary,
                        initial_exc=primary_exc,
                        response_schema=response_schema,
                        primary_name=primary_name,
                        primary_attempt_status=primary_error_type,
                        fallback_name=fallback_name,
                        fallback_attempt_status=fallback_error_type,
                        attempted_providers=[primary_name, fallback_name],
                        attempt_details=attempt_details,
                        total_started=total_started,
                        allow_repair=use_repair,
                        allow_partial_recovery=use_partial,
                    )
                    if recovered is not None:
                        return recovered
                error = LLMAllProvidersFailedError(
                    "All configured LLM providers failed to fulfill the request.",
                    attempts=attempts,
                    http_status=_determine_combined_http_status(attempts),
                    attempt_details=attempt_details,
                )
                error.structured_output_diagnostics = (  # type: ignore[attr-defined]
                    build_structured_output_diagnostics(
                        primary_provider=primary_name,
                        primary_attempt_status=primary_error_type,
                        fallback_provider=fallback_name,
                        fallback_attempt_status=fallback_error_type,
                        final_error=fallback_exc,
                        total_generation_duration_ms=max(
                            0, round((perf_counter() - total_started) * 1000)
                        ),
                    )
                )
                raise error from fallback_exc
        else:
            model_name = primary.get_model() if hasattr(primary, "get_model") else "unknown"
            total_duration_ms = max(0, round((perf_counter() - total_started) * 1000))
            total_att, retry_cnt = _count_provider_attempts_and_retries(attempt_details)
            metadata = LLMExecutionMetadata(
                provider=primary_name,
                model=model_name,
                fallback_used=False,
                attempted_providers=[primary_name],
                fallback_reason=None,
                operation=operation,
                total_attempts=total_att,
                retry_count=retry_cnt,
                elapsed_ms=total_duration_ms,
            )
            metadata._attempt_details = attempt_details
            metadata._structured_output_diagnostics = build_structured_output_diagnostics(
                primary_provider=primary_name,
                model=model_name,
                primary_attempt_status="succeeded",
                succeeded=True,
                total_generation_duration_ms=total_duration_ms,
            )
            return StructuredGenerationResult(data=validated, metadata=metadata)
