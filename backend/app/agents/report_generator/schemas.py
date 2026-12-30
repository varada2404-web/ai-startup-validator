"""Pydantic request and response contracts for Agent 08 (Executive Report Generator)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ReportStatus = Literal["completed", "fallback"]
ReportVerdict = Literal["GO", "VALIDATE", "PIVOT"]


class ReportGenerationRequest(BaseModel):
    """Optional request body for POST /api/v1/evaluations/{evaluation_id}/report/generate."""

    model_config = ConfigDict(extra="ignore")

    advisor_session: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional Agent 07 Advisor session payload (initial_assessment / history) "
            "already loaded in the frontend."
        ),
    )


class ReportEvidenceSource(BaseModel):
    """Verified canonical Evidence Library source safe for executive report output."""

    model_config = ConfigDict(str_strip_whitespace=True)

    source_id: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=300)
    url: str | None = Field(default=None, max_length=2048)
    domain: str | None = Field(default=None, max_length=255)
    reliability: str | None = Field(default=None, max_length=64)


class ReportKeyMetric(BaseModel):
    """Optional compact key-value metric displayed inside an executive report section."""

    model_config = ConfigDict(str_strip_whitespace=True)

    label: str = Field(..., min_length=1, max_length=120)
    value: str = Field(..., min_length=1, max_length=240)


class ExecutiveReportSection(BaseModel):
    """One ordered section of the synthesized executive report."""

    model_config = ConfigDict(str_strip_whitespace=True)

    key: str = Field(..., min_length=1, max_length=64)
    number: str = Field(..., min_length=1, max_length=8)
    title: str = Field(..., min_length=1, max_length=160)
    summary: str = Field(..., min_length=1, max_length=2400)
    bullets: list[str] = Field(default_factory=list, max_length=12)
    metrics: list[ReportKeyMetric] = Field(default_factory=list, max_length=6)
    supporting_source_ids: list[str] = Field(default_factory=list)


class ExecutiveReportResponse(BaseModel):
    """Response for POST /api/v1/evaluations/{evaluation_id}/report/generate."""

    model_config = ConfigDict(str_strip_whitespace=True)

    evaluation_id: str
    generated_at: str
    report_status: ReportStatus = "completed"
    provider: str | None = None
    model: str | None = None
    title: str = Field(..., min_length=1, max_length=240)
    subtitle: str = Field(default="", max_length=400)
    verdict: ReportVerdict | None = None
    executive_summary: str = Field(..., min_length=1, max_length=3000)
    sections: list[ExecutiveReportSection] = Field(..., min_length=1, max_length=12)
    evidence_sources: list[ReportEvidenceSource] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal Strict LLM Output Schema
# ---------------------------------------------------------------------------


class _LLMReportSectionOutput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    key: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=160)
    summary: str = Field(..., min_length=1, max_length=2400)
    bullets: list[str] = Field(default_factory=list, max_length=10)
    metrics: list[ReportKeyMetric] = Field(default_factory=list, max_length=6)
    supporting_source_ids: list[str] = Field(default_factory=list)


class _LLMExecutiveReportOutput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(..., min_length=1, max_length=240)
    subtitle: str = Field(default="", max_length=400)
    verdict: ReportVerdict | None = None
    executive_summary: str = Field(..., min_length=1, max_length=3000)
    sections: list[_LLMReportSectionOutput] = Field(..., min_length=9, max_length=9)
