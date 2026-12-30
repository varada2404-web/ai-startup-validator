"""FastAPI router for Agent 08 — On-Demand Executive Report Generator."""

from __future__ import annotations

from fastapi import APIRouter, Body, HTTPException, Request, status

from app.agents.report_generator.agent import (
    ReportGeneratorService,
    load_evaluation_payload,
)
from app.agents.report_generator.schemas import (
    ExecutiveReportResponse,
    ReportGenerationRequest,
)
from app.providers.llm_router import LLMFallbackService

router = APIRouter(tags=["Report Generator (Agent 08)"])


def _build_report_service(request: Request) -> ReportGeneratorService:
    """Resolve shared Gemini/Groq LLMFallbackService without altering Agents 01-07."""
    from app.main import (
        get_gemini_provider,
        get_groq_provider,
        get_llm_service,
        get_shared_llm_service,
    )

    config = getattr(request.app.state, "config", None)
    mode = "live" if (config is not None and getattr(config, "mode", "demo") == "live") else "demo"
    shared_llm: LLMFallbackService | None = None
    if mode == "live":
        try:
            gemini_provider = get_gemini_provider(request)
            groq_provider = get_groq_provider(request)
            llm_service = get_llm_service(
                gemini_provider=gemini_provider,
                groq_provider=groq_provider,
            )
            shared_llm = get_shared_llm_service(request, llm_service=llm_service)
        except Exception:  # noqa: BLE001
            shared_llm = None
    return ReportGeneratorService(mode=mode, llm_service=shared_llm)


@router.post(
    "/api/v1/evaluations/{evaluation_id}/report/generate",
    response_model=ExecutiveReportResponse,
    status_code=status.HTTP_200_OK,
)
async def generate_executive_report(
    evaluation_id: str,
    request: Request,
    payload: ReportGenerationRequest | None = Body(default=None),
) -> ExecutiveReportResponse:
    """Synthesize a persisted evaluation into an executive-ready 9-section report JSON."""
    run_store = getattr(request.app.state, "run_store", None)
    if run_store is None or not hasattr(run_store, "get_evaluation"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "evaluation_store_unavailable",
                "message": "Evaluation persistence store is not available.",
            },
        )
    evaluation_payload = load_evaluation_payload(run_store, evaluation_id)
    if evaluation_payload is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "evaluation_not_found",
                "message": (
                    "No persisted evaluation was found for this evaluation_id. "
                    "Run a startup evaluation first before generating a report."
                ),
            },
        )
    service = _build_report_service(request)
    advisor_session = payload.advisor_session if payload is not None else None
    return await service.generate_report(
        evaluation_id=evaluation_id,
        evaluation_payload=evaluation_payload,
        advisor_session=advisor_session,
    )
