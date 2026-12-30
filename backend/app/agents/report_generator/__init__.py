"""Agent 08 — On-Demand Executive Report Generator."""

from app.agents.report_generator.agent import (
    ReportGeneratorService,
    build_deterministic_report_fallback,
    load_evaluation_payload,
)
from app.agents.report_generator.schemas import (
    ExecutiveReportResponse,
    ExecutiveReportSection,
    ReportEvidenceSource,
    ReportGenerationRequest,
)

__all__ = [
    "ExecutiveReportResponse",
    "ExecutiveReportSection",
    "ReportEvidenceSource",
    "ReportGenerationRequest",
    "ReportGeneratorService",
    "build_deterministic_report_fallback",
    "load_evaluation_payload",
]
