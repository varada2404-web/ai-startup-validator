"""Shared, machine-readable research operation diagnostic schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


ProviderFailureCategory = Literal[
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
]


class LLMProviderAttemptDetail(BaseModel):
    """Sanitized per-provider attempt telemetry safe for final execution metadata."""

    provider: str
    model: str | None = None
    operation: str | None = None
    attempt_number: int | None = Field(default=None, ge=1)
    is_retry: bool = False
    attempt_status: Literal["succeeded", "failed", "skipped"] | None = None
    classification: str
    failure_category: ProviderFailureCategory | None = None
    retryable: bool | None = None
    request_started: bool = False
    skipped_reason: str | None = None
    http_status: int | None = None
    duration_ms: int | None = Field(default=None, ge=0)
    permit_wait_ms: int | None = Field(default=None, ge=0)
    usage: dict[str, int] | None = None


class ResearchOperationDiagnostic(BaseModel):
    """Structured, secret-free diagnostic record for a single agent search operation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=1)
    research_category: str = Field(..., min_length=1)
    search_provider: str = Field(..., min_length=1)
    results_retrieved: int = Field(default=0, ge=0)
    results_retained: int = Field(default=0, ge=0)
    sources_extracted: int = Field(default=0, ge=0)
    sources_rejected: int = Field(default=0, ge=0)
    rejection_or_failure_reasons: list[str] = Field(default_factory=list)
    provider_error_type: str | None = None
    provider_error_message: str | None = None
    timed_out: bool = False
    timeout_seconds: float | None = Field(default=None, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    duration_ms: int | None = Field(default=None, ge=0)


class AgentResearchDiagnostics(BaseModel):
    """Per-agent research capability, run-level summary, and per-query operation diagnostics."""

    model_config = ConfigDict(str_strip_whitespace=True)

    agent: str = Field(..., min_length=1, max_length=64)
    research_enabled: bool
    research_availability: Literal["available", "unavailable"]
    availability_note: str | None = None
    operations: list[ResearchOperationDiagnostic] = Field(default_factory=list)

    # Stage 4 additive run-level research diagnostics (optional/defaulted for compatibility)
    research_requested: bool = False
    research_objective: str | None = None
    research_status: Literal[
        "completed",
        "partial",
        "reused_only",
        "skipped",
        "failed",
        "budget_exhausted",
        "unavailable",
    ] | None = None
    queries_generated: list[str] = Field(default_factory=list)
    search_provider: str | None = None
    results_retrieved: int = Field(default=0, ge=0)
    relevant_results: int = Field(default=0, ge=0)
    existing_evidence_reused: int = Field(default=0, ge=0)
    reused_source_ids: list[str] = Field(default_factory=list)
    new_sources_discovered: int = Field(default=0, ge=0)
    duplicate_sources_skipped: int = Field(default=0, ge=0)
    evidence_retained: int = Field(default=0, ge=0)
    evidence_rejected: int = Field(default=0, ge=0)
    rejection_reasons: list[str] = Field(default_factory=list)
    research_rounds_performed: int = Field(default=0, ge=0)
    research_budget_consumed: int = Field(default=0, ge=0)
    total_duration_ms: int | None = Field(default=None, ge=0)
    provider_errors: list[str] = Field(default_factory=list)
    stop_reason: str | None = None
    identified_gaps: list[str] = Field(default_factory=list)
    remaining_gaps: list[str] = Field(default_factory=list)
    gap_coverage_reasons: dict[str, str] = Field(default_factory=dict)
    requested_geography: str | None = None


__all__ = [
    "AgentResearchDiagnostics",
    "LLMProviderAttemptDetail",
    "ProviderFailureCategory",
    "ResearchOperationDiagnostic",
]
