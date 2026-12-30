"""FastAPI application entry point for the AI Startup Idea Validator."""

import asyncio
import logging
import os
import threading
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from app.agents.competitor_analysis.agent import CompetitorDiscoveryAgent
from app.agents.final_evaluation.schemas import FinalEvaluationResponse
from app.agents.market_analysis import (
    MarketAnalysisAgent,
    MarketAnalysisRequest,
    MarketAnalysisResponse,
)
from app.agents.orchestrator.runner import SequentialAgentOrchestrator
from app.agents.orchestrator.schemas import OrchestrationResponse, StartupSubmission
from app.agents.startup_advisor import (
    AdvisorMessageRequest,
    AdvisorMessageResponse,
    AdvisorSessionResponse,
    StartupAdvisorService,
    load_advisor_context,
)
from app.agents.web_search.agent1_runner import (
    Agent1Runner,
    Agent1SearchFailedError,
)
from app.agents.web_search.evidence_packager import EvidencePackager
from app.agents.web_search.idea_analyzer import (
    IdeaAnalyzer,
    IdeaValidationError,
    InvalidModelOutputError,
)
from app.agents.web_search.query_planner import (
    InvalidQueryPlanOutputError,
    QueryPlanner,
    QueryPlanValidationError,
)
from app.agents.web_search.search_executor import SearchExecutor
from app.config.settings import load_backend_env
from app.core.errors import RequestBodySizeLimitMiddleware
from app.graph.builder import (
    SHADOW_AGENT1_MAX_CONCURRENT_SEARCHES,
    FinalEvaluationInvalidError,
    FinalEvaluationMissingError,
    LangGraphAgentOrchestrator,
)
from app.graph.policies import policy_for_config
from app.providers.gemini import (
    GeminiAuthError,
    GeminiConfigError,
    GeminiInvalidResponseError,
    GeminiProvider,
    GeminiTimeoutError,
    GeminiUnavailableError,
)
from app.providers.groq import GroqProvider
from app.providers.legacy_demo import (
    DemoIdeaAnalyzer,
    DemoLegacySearchProvider,
    DemoQueryPlanner,
)
from app.providers.llm_budget import (
    BoundedCompetitorAnalysisProvider,
    BoundedStructuredLLMProvider,
    LLMConcurrencyBudget,
)
from app.providers.llm_router import (
    LLMAllProvidersFailedError,
    LLMExecutionMetadata,
    LLMFallbackService,
)
from app.providers.search.base import SemaphoreBoundedSearchProvider
from app.providers.search.budget import UnifiedProviderCallBudget
from app.providers.tavily import (
    BoundedSyncSearchProvider,
    TavilyAuthError,
    TavilyConfigError,
    TavilyProvider,
    TavilyProviderError,
)
from app.schemas.agent1 import Agent1RunResponse
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief, StartupIdeaInput, StartupIdeaResponse
from app.schemas.research import (
    ResearchPlanResponse,
    ResearchQueryPlan,
    SearchExecutionReport,
)
from app.services.input_validator import (
    SubmissionValidationResult,
    build_validation_http_error_detail,
    validate_submission,
)
from app.services.shared_research import SharedResearchService

# Load environment variables from backend/.env relative to settings.py (independent of CWD).
load_backend_env(override=True)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="PitchCheck — AI Startup Idea Validator",
    description="Backend API for the Agent 1 startup research and validation system",
    version="1.0.0",
)

_FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
_FRONTEND_INDEX = _FRONTEND_DIR / "index.html"

_EXTRA_CORS_ORIGINS = [
    origin.strip() for origin in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",") if origin.strip()
]

app.add_middleware(RequestBodySizeLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        *_EXTRA_CORS_ORIGINS,
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:8011",
        "http://localhost:8011",
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

if (_FRONTEND_DIR / "css").is_dir():
    app.mount("/css", StaticFiles(directory=_FRONTEND_DIR / "css"), name="frontend-css")
if (_FRONTEND_DIR / "js").is_dir():
    app.mount("/js", StaticFiles(directory=_FRONTEND_DIR / "js"), name="frontend-js")


class HealthResponse(BaseModel):
    """Response model for the root health check endpoint."""

    message: str = Field(..., description="API availability status message.")


class ApiHealthResponse(BaseModel):
    """Structured health response for frontend and monitoring clients."""

    status: str = Field(default="ok", description="Service health indicator.")
    message: str = Field(..., description="API availability status message.")
    agent1_endpoint: str = Field(
        default="/api/v1/agent1/run",
        description="Primary unified Agent 1 execution endpoint.",
    )
    mode: str = Field(default="DEMO", description="Active application mode.")
    live_research: bool = Field(default=False, description="Whether live research is enabled.")
    live_providers_enabled: bool = Field(
        default=False,
        description="Whether provider dependencies may construct or call live services.",
    )


def _apply_llm_metadata_headers(
    response: Response,
    metadata: LLMExecutionMetadata | None,
) -> None:
    """Attach safe, secret-free LLM execution metadata to HTTP response headers."""
    if metadata is None:
        return
    response.headers["X-LLM-Provider"] = metadata.provider
    response.headers["X-LLM-Model"] = metadata.model
    response.headers["X-LLM-Fallback-Used"] = str(metadata.fallback_used).lower()


def _app_provider_init_lock(request: Request) -> threading.Lock:
    """Return an app-scoped lock protecting lazy LIVE provider wrapper initialization."""
    lock = getattr(request.app.state, "_provider_init_lock", None)
    if lock is None:
        lock = threading.Lock()
        request.app.state._provider_init_lock = lock
    return lock


def get_gemini_provider(request: Request) -> GeminiProvider | BoundedStructuredLLMProvider | None:
    """Return the app-scoped bounded Gemini provider in LIVE mode, or None in DEMO mode."""
    if request.app.state.config.mode == "demo":
        return None
    cached = getattr(request.app.state, "shared_gemini_provider", None)
    if cached is not None:
        return cached
    with _app_provider_init_lock(request):
        cached = getattr(request.app.state, "shared_gemini_provider", None)
        if cached is not None:
            return cached
        provider = GeminiProvider()
        llm_budget = getattr(request.app.state, "llm_concurrency_budget", None)
        wrapped = (
            BoundedStructuredLLMProvider(provider, llm_budget, provider_name="gemini")
            if isinstance(llm_budget, LLMConcurrencyBudget)
            else provider
        )
        request.app.state.shared_gemini_provider = wrapped
        return wrapped


def get_groq_provider(request: Request) -> GroqProvider | BoundedStructuredLLMProvider | None:
    """Return the app-scoped bounded Groq fallback in LIVE mode, or None in DEMO mode."""
    if request.app.state.config.mode == "demo":
        return None
    cached = getattr(request.app.state, "shared_groq_provider", None)
    if cached is not None:
        return cached
    with _app_provider_init_lock(request):
        cached = getattr(request.app.state, "shared_groq_provider", None)
        if cached is not None:
            return cached
        provider = GroqProvider()
        llm_budget = getattr(request.app.state, "llm_concurrency_budget", None)
        wrapped = (
            BoundedStructuredLLMProvider(provider, llm_budget, provider_name="groq")
            if isinstance(llm_budget, LLMConcurrencyBudget)
            else provider
        )
        request.app.state.shared_groq_provider = wrapped
        return wrapped


def get_llm_service(
    gemini_provider: GeminiProvider | None = Depends(get_gemini_provider),
    groq_provider: GroqProvider | None = Depends(get_groq_provider),
) -> LLMFallbackService | None:
    """Build the LIVE Gemini -> Groq service, or return None for local DEMO providers."""
    if gemini_provider is None:
        return None
    return LLMFallbackService(
        primary_provider=gemini_provider,
        fallback_provider=groq_provider,
        enable_fallback=groq_provider is not None,
    )


def get_shared_llm_service(
    request: Request,
    llm_service: LLMFallbackService | None = Depends(get_llm_service),
) -> LLMFallbackService | None:
    """Return the app-scoped shared LLMFallbackService in LIVE mode, preserving test overrides."""
    if llm_service is None:
        return None
    default_gemini = getattr(request.app.state, "shared_gemini_provider", None)
    default_groq = getattr(request.app.state, "shared_groq_provider", None)
    # If dependencies were overridden in tests with custom providers, return the injected service.
    if llm_service._primary is not default_gemini or llm_service._fallback is not default_groq:
        return llm_service
    cached = getattr(request.app.state, "shared_llm_service", None)
    if isinstance(cached, LLMFallbackService):
        return cached
    with _app_provider_init_lock(request):
        cached = getattr(request.app.state, "shared_llm_service", None)
        if isinstance(cached, LLMFallbackService):
            return cached
        request.app.state.shared_llm_service = llm_service
        return llm_service


def get_idea_analyzer(
    request: Request,
    llm_service: LLMFallbackService | None = Depends(get_llm_service),
) -> IdeaAnalyzer | DemoIdeaAnalyzer:
    """Select local deterministic interpretation in DEMO and the existing provider path in LIVE."""
    if request.app.state.config.mode == "demo" and llm_service is None:
        return DemoIdeaAnalyzer()
    if llm_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "live_provider_configuration_missing",
                "message": "LIVE idea analysis providers are not configured.",
            },
        )
    return IdeaAnalyzer(llm_service=llm_service)


def get_query_planner(
    request: Request,
    llm_service: LLMFallbackService | None = Depends(get_llm_service),
) -> QueryPlanner | DemoQueryPlanner:
    """Select local bounded planning in DEMO and the existing LLM planner in LIVE."""
    if request.app.state.config.mode == "demo" and llm_service is None:
        return DemoQueryPlanner()
    if llm_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "live_provider_configuration_missing",
                "message": "LIVE research planning providers are not configured.",
            },
        )
    return QueryPlanner(llm_service=llm_service)


def get_tavily_provider(
    request: Request,
) -> TavilyProvider | BoundedSyncSearchProvider | DemoLegacySearchProvider:
    """Select local deterministic search in DEMO and semaphore-bounded Tavily in LIVE."""
    if request.app.state.config.mode == "demo":
        return DemoLegacySearchProvider()
    provider = TavilyProvider()
    sync_semaphore = getattr(request.app.state, "sync_provider_semaphore", None)
    if isinstance(sync_semaphore, (threading.BoundedSemaphore, UnifiedProviderCallBudget)):
        return BoundedSyncSearchProvider(provider, sync_semaphore)
    return provider


def get_search_executor(
    provider: TavilyProvider | DemoLegacySearchProvider = Depends(get_tavily_provider),
) -> SearchExecutor:
    """Dependency provider for the SearchExecutor instance."""
    return SearchExecutor(provider=provider)


def get_evidence_packager() -> EvidencePackager:
    """Dependency provider for the deterministic EvidencePackager instance."""
    return EvidencePackager()


def get_agent1_runner(
    idea_analyzer: IdeaAnalyzer = Depends(get_idea_analyzer),
    query_planner: QueryPlanner = Depends(get_query_planner),
    search_executor: SearchExecutor = Depends(get_search_executor),
    evidence_packager: EvidencePackager = Depends(get_evidence_packager),
) -> Agent1Runner:
    """Dependency provider for the per-request Agent1Runner orchestrator."""
    return Agent1Runner(
        idea_analyzer=idea_analyzer,
        query_planner=query_planner,
        search_executor=search_executor,
        evidence_packager=evidence_packager,
    )


def get_market_analysis_agent(
    llm_service: LLMFallbackService | None = Depends(get_llm_service),
    tavily_provider: TavilyProvider | DemoLegacySearchProvider = Depends(get_tavily_provider),
) -> MarketAnalysisAgent:
    """Dependency provider for the per-request Agent 2 MarketAnalysisAgent."""
    return MarketAnalysisAgent(
        llm_service=llm_service,
        tavily_provider=tavily_provider,
    )


async def get_sequential_agent_orchestrator(
    request: Request,
    agent1_runner: Agent1Runner = Depends(get_agent1_runner),
    agent2_agent: MarketAnalysisAgent = Depends(get_market_analysis_agent),
) -> AsyncIterator[LangGraphAgentOrchestrator]:
    """Build the per-request parallel Phase 1 LangGraph orchestrator with safe provider lifecycle.

    Preserves the dependency name for backward compatibility with callers and test
    overrides while running START -> prepare_context -> parallel [Agent 1, Agent 2,
    Agent 3] -> research_join -> END under a unified process-wide provider call
    budget, deadline/timeout policies, and bounded LIVE retries.
    """
    config = request.app.state.config
    # App-scoped search provider is owned and closed by the app lifespan, never here.
    raw_search_provider = request.app.state.pipeline_runner.provider
    provider_semaphore = getattr(request.app.state.pipeline_runner, "provider_semaphore", None)
    search_provider = (
        SemaphoreBoundedSearchProvider(raw_search_provider, provider_semaphore)
        if config.mode == "live"
        and isinstance(provider_semaphore, (asyncio.Semaphore, UnifiedProviderCallBudget))
        else raw_search_provider
    )
    orchestrator_search_concurrency = max(
        1,
        min(SHADOW_AGENT1_MAX_CONCURRENT_SEARCHES, config.max_concurrent_provider_calls),
    )

    # Enable bounded concurrent searches for Agent 1 on the orchestrator path without
    # altering standalone /api/v1/agent1/run defaults or injected test doubles.
    effective_agent1_runner = agent1_runner
    if (
        isinstance(agent1_runner, Agent1Runner)
        and isinstance(getattr(agent1_runner, "_search_executor", None), SearchExecutor)
        and agent1_runner._search_executor.max_concurrent_searches == 1
        and orchestrator_search_concurrency > 1
    ):
        base_executor = agent1_runner._search_executor
        effective_agent1_runner = Agent1Runner(
            idea_analyzer=agent1_runner._idea_analyzer,
            query_planner=agent1_runner._query_planner,
            search_executor=SearchExecutor(
                provider=base_executor._provider,
                max_results_per_query=base_executor._max_results_per_query,
                search_depth=base_executor._search_depth,
                min_content_length=base_executor._min_content_length,
                min_relevance_score=base_executor._min_relevance_score,
                max_concurrent_searches=orchestrator_search_concurrency,
            ),
            evidence_packager=agent1_runner._evidence_packager,
        )

    llm_provider = None
    if config.mode == "live":
        from app.providers.llm.competitor_analysis import GeminiCompetitorAnalysisProvider

        raw_llm_provider = GeminiCompetitorAnalysisProvider(config)
        llm_budget = getattr(request.app.state, "llm_concurrency_budget", None)
        llm_provider = (
            BoundedCompetitorAnalysisProvider(raw_llm_provider, llm_budget)
            if isinstance(llm_budget, LLMConcurrencyBudget)
            else raw_llm_provider
        )
    agent3_agent = CompetitorDiscoveryAgent(
        search_provider=search_provider,
        llm_provider=llm_provider,
        max_concurrent_searches=orchestrator_search_concurrency,
    )
    execution_policy = policy_for_config(
        config,
        enable_live_retries=config.mode == "live",
    )
    orchestrator = LangGraphAgentOrchestrator(
        agent1_runner=effective_agent1_runner,
        agent2_agent=agent2_agent,
        agent3_agent=agent3_agent,
        policy=execution_policy,
        topology="parallel",
    )
    try:
        yield orchestrator
    finally:
        close = getattr(llm_provider, "aclose", None)
        if callable(close):
            await close()


get_orchestrator = get_sequential_agent_orchestrator


async def get_two_phase_evaluation_orchestrator(
    request: Request,
    agent1_runner: Agent1Runner = Depends(get_agent1_runner),
    agent2_agent: MarketAnalysisAgent = Depends(get_market_analysis_agent),
    tavily_provider: TavilyProvider | DemoLegacySearchProvider = Depends(get_tavily_provider),
    shared_llm_service: LLMFallbackService | None = Depends(get_shared_llm_service),
) -> AsyncIterator[LangGraphAgentOrchestrator]:
    """Build the opt-in two-phase (6-agent + final composer) LangGraph orchestrator.

    Reuses the application-scoped search provider, search call budget, LLM
    concurrency budget, and shared `LLMFallbackService` without altering the
    existing Phase 1 `/api/v1/orchestrator/run` endpoint.
    """
    config = request.app.state.config
    if config.mode == "live" and shared_llm_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "live_provider_configuration_missing",
                "message": "LIVE evaluation providers are not configured.",
            },
        )

    raw_search_provider = request.app.state.pipeline_runner.provider
    provider_semaphore = getattr(request.app.state.pipeline_runner, "provider_semaphore", None)
    search_provider = (
        SemaphoreBoundedSearchProvider(raw_search_provider, provider_semaphore)
        if config.mode == "live"
        and isinstance(provider_semaphore, (asyncio.Semaphore, UnifiedProviderCallBudget))
        else raw_search_provider
    )
    orchestrator_search_concurrency = max(
        1,
        min(SHADOW_AGENT1_MAX_CONCURRENT_SEARCHES, config.max_concurrent_provider_calls),
    )

    effective_agent1_runner = agent1_runner
    if (
        isinstance(agent1_runner, Agent1Runner)
        and isinstance(getattr(agent1_runner, "_search_executor", None), SearchExecutor)
        and agent1_runner._search_executor.max_concurrent_searches == 1
        and orchestrator_search_concurrency > 1
    ):
        base_executor = agent1_runner._search_executor
        effective_agent1_runner = Agent1Runner(
            idea_analyzer=agent1_runner._idea_analyzer,
            query_planner=agent1_runner._query_planner,
            search_executor=SearchExecutor(
                provider=base_executor._provider,
                max_results_per_query=base_executor._max_results_per_query,
                search_depth=base_executor._search_depth,
                min_content_length=base_executor._min_content_length,
                min_relevance_score=base_executor._min_relevance_score,
                max_concurrent_searches=orchestrator_search_concurrency,
            ),
            evidence_packager=agent1_runner._evidence_packager,
        )

    llm_provider = None
    if config.mode == "live":
        from app.providers.llm.competitor_analysis import GeminiCompetitorAnalysisProvider

        raw_llm_provider = GeminiCompetitorAnalysisProvider(config)
        llm_budget = getattr(request.app.state, "llm_concurrency_budget", None)
        llm_provider = (
            BoundedCompetitorAnalysisProvider(raw_llm_provider, llm_budget)
            if isinstance(llm_budget, LLMConcurrencyBudget)
            else raw_llm_provider
        )
    agent3_agent = CompetitorDiscoveryAgent(
        search_provider=search_provider,
        llm_provider=llm_provider,
        max_concurrent_searches=orchestrator_search_concurrency,
    )
    shared_research_service = SharedResearchService(
        sync_provider=tavily_provider,
        async_provider=search_provider,
    )
    execution_policy = policy_for_config(
        config,
        enable_live_retries=config.mode == "live",
    )
    try:
        orchestrator = LangGraphAgentOrchestrator(
            agent1_runner=effective_agent1_runner,
            agent2_agent=agent2_agent,
            agent3_agent=agent3_agent,
            policy=execution_policy,
            topology="two_phase",
            strategic_mode="live" if config.mode == "live" else "demo",
            strategic_llm_service=shared_llm_service if config.mode == "live" else None,
            shared_research_service=shared_research_service,
        )
    except Exception as exc:
        close = getattr(llm_provider, "aclose", None)
        if callable(close):
            await close()
        logger.exception("Failed to construct two-phase evaluation orchestrator.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "evaluation_graph_construction_failed",
                "message": "The evaluation workflow could not be initialized.",
            },
        ) from exc

    try:
        yield orchestrator
    finally:
        close = getattr(llm_provider, "aclose", None)
        if callable(close):
            await close()


@app.get("/", response_model=HealthResponse, tags=["Health"])
def read_root(request: Request) -> Response | HealthResponse:
    """Serve the PitchCheck landing page for browsers and JSON health for API clients."""
    accept = request.headers.get("accept", "").lower()
    if "text/html" in accept and _FRONTEND_INDEX.is_file():
        return FileResponse(_FRONTEND_INDEX, media_type="text/html")
    return HealthResponse(message="AI Startup Idea Validator API is running")


@app.get("/api/v1/health", response_model=ApiHealthResponse, tags=["Health"])
def api_health(request: Request) -> ApiHealthResponse:
    """Return structured health metadata confirming the Agent 1 API is ready."""
    mode = request.app.state.config.mode
    return ApiHealthResponse(
        status="ok",
        message="AI Startup Idea Validator API is running",
        agent1_endpoint="/api/v1/agent1/run",
        mode=mode.upper(),
        live_research=mode == "live",
        live_providers_enabled=mode == "live",
    )


def validate_startup_idea_input(payload: StartupIdeaInput) -> StartupIdeaInput:
    """Validate StartupIdeaInput semantics BEFORE constructing LLM or search providers."""
    validation = validate_submission(payload.idea, payload.target_geography)
    if not validation.valid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=build_validation_http_error_detail(validation),
        )
    if (
        validation.normalized_geography
        and validation.normalized_geography != payload.target_geography
    ):
        return payload.model_copy(update={"target_geography": validation.normalized_geography})
    return payload


def validate_market_analysis_request(
    payload: MarketAnalysisRequest,
) -> MarketAnalysisRequest:
    """Validate MarketAnalysisRequest semantics BEFORE constructing Agent 2 providers."""
    validation = validate_submission(
        payload.idea,
        payload.target_geography,
        payload.target_customer,
    )
    if not validation.valid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=build_validation_http_error_detail(validation),
        )
    if (
        validation.normalized_geography
        and validation.normalized_geography != payload.target_geography
    ):
        return payload.model_copy(update={"target_geography": validation.normalized_geography})
    return payload


@app.post("/api/v1/ideas", response_model=StartupIdeaResponse, tags=["Ideas"])
def submit_startup_idea(
    payload: StartupIdeaInput = Depends(validate_startup_idea_input),
) -> StartupIdeaResponse:
    """Accept and validate a startup idea submission."""
    return StartupIdeaResponse(
        message="Startup idea received successfully",
        idea=payload.idea,
        target_geography=payload.target_geography,
    )


@app.post("/api/v1/ideas/analyze", response_model=IdeaBrief, tags=["Ideas"])
def analyze_startup_idea_endpoint(
    response: Response,
    payload: StartupIdeaInput = Depends(validate_startup_idea_input),
    analyzer: IdeaAnalyzer = Depends(get_idea_analyzer),
) -> IdeaBrief:
    """Analyze a submitted startup idea using Gemini (with Groq fallback) and return IdeaBrief."""
    try:
        brief = analyzer.analyze(payload)
        _apply_llm_metadata_headers(response, analyzer.last_execution_metadata)
        return brief
    except LLMAllProvidersFailedError as exc:
        raise HTTPException(
            status_code=exc.http_status,
            detail={
                "error": "all_llm_providers_failed",
                "message": "Both primary and fallback AI analysis providers failed.",
                "attempts": exc.attempts,
            },
        ) from exc
    except GeminiConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI analysis service is not configured. Ensure GEMINI_API_KEY is set.",
        ) from exc
    except GeminiAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI analysis service authentication failed.",
        ) from exc
    except GeminiTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="The AI analysis request timed out. Please try again.",
        ) from exc
    except GeminiUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The AI analysis service is currently unavailable. Please try again later.",
        ) from exc
    except (GeminiInvalidResponseError, InvalidModelOutputError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI analysis service returned an unreadable response.",
        ) from exc
    except IdeaValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI analysis response did not match the expected IdeaBrief schema.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during /api/v1/ideas/analyze.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "internal_server_error",
                "message": "An unexpected internal error occurred during idea analysis.",
            },
        ) from exc


@app.post("/api/v1/ideas/plan-research", response_model=ResearchPlanResponse, tags=["Ideas"])
def plan_research_endpoint(
    response: Response,
    payload: StartupIdeaInput = Depends(validate_startup_idea_input),
    analyzer: IdeaAnalyzer = Depends(get_idea_analyzer),
    planner: QueryPlanner = Depends(get_query_planner),
) -> ResearchPlanResponse:
    """Analyze a startup idea and generate a structured ResearchQueryPlan for Agent 1."""
    try:
        idea_brief = analyzer.analyze(payload)
        research_plan = planner.plan(idea_brief)
        _apply_llm_metadata_headers(response, planner.last_execution_metadata)
        return ResearchPlanResponse(
            idea_brief=idea_brief,
            research_plan=research_plan,
        )
    except LLMAllProvidersFailedError as exc:
        raise HTTPException(
            status_code=exc.http_status,
            detail={
                "error": "all_llm_providers_failed",
                "message": "Both primary and fallback AI research planning providers failed.",
                "attempts": exc.attempts,
            },
        ) from exc
    except GeminiConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI research planning service is not configured. Ensure GEMINI_API_KEY is set.",
        ) from exc
    except GeminiAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI research planning service authentication failed.",
        ) from exc
    except GeminiTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="The AI research planning request timed out. Please try again.",
        ) from exc
    except GeminiUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "The AI research planning service is currently unavailable. Please try again later."
            ),
        ) from exc
    except (
        GeminiInvalidResponseError,
        InvalidModelOutputError,
        InvalidQueryPlanOutputError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI research planning service returned an unreadable response.",
        ) from exc
    except (IdeaValidationError, QueryPlanValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI research planning response did not match the expected schema.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during /api/v1/ideas/plan-research.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "internal_server_error",
                "message": "An unexpected internal error occurred during research planning.",
            },
        ) from exc


@app.post("/api/v1/ideas/search", response_model=SearchExecutionReport, tags=["Ideas"])
def execute_research_search_endpoint(
    payload: ResearchQueryPlan,
    executor: SearchExecutor = Depends(get_search_executor),
) -> SearchExecutionReport:
    """Execute a validated ResearchQueryPlan via Tavily and return deduplicated sources."""
    try:
        return executor.execute(payload)
    except TavilyConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Web search service is not configured. Ensure TAVILY_API_KEY is set.",
        ) from exc
    except TavilyAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Web search service authentication failed.",
        ) from exc
    except TavilyProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Web search service is currently unavailable. Please try again later.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during /api/v1/ideas/search.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "internal_server_error",
                "message": "An unexpected internal error occurred during web search.",
            },
        ) from exc


@app.post("/api/v1/ideas/package-evidence", response_model=EvidencePackage, tags=["Ideas"])
def package_evidence_endpoint(
    payload: SearchExecutionReport,
    packager: EvidencePackager = Depends(get_evidence_packager),
) -> EvidencePackage:
    """Deterministically normalize, deduplicate, and group SearchExecutionReport sources."""
    try:
        return packager.package(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "evidence_packaging_failed",
                "message": "An unexpected internal error occurred while packaging evidence.",
            },
        ) from exc


@app.post("/api/v1/agent1/run", response_model=Agent1RunResponse, tags=["Agent 1"])
def run_agent1_endpoint(
    payload: StartupIdeaInput = Depends(validate_startup_idea_input),
    runner: Agent1Runner = Depends(get_agent1_runner),
) -> Agent1RunResponse:
    """Execute the complete Agent 1 pipeline: Idea Analysis -> Query Planning -> Web Search."""
    try:
        return runner.run(payload)
    except LLMAllProvidersFailedError as exc:
        raise HTTPException(
            status_code=exc.http_status,
            detail={
                "error": "all_llm_providers_failed",
                "message": (
                    "Both primary and fallback AI providers failed during Agent 1 execution."
                ),
                "attempts": exc.attempts,
            },
        ) from exc
    except GeminiConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "llm_not_configured",
                "message": "AI service is not configured. Ensure GEMINI_API_KEY is set.",
            },
        ) from exc
    except GeminiAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error": "llm_auth_failed",
                "message": "AI service authentication failed during Agent 1 execution.",
            },
        ) from exc
    except GeminiTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail={
                "error": "llm_timeout",
                "message": "The AI request timed out during Agent 1 execution. Please try again.",
            },
        ) from exc
    except GeminiUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "llm_unavailable",
                "message": "The AI service is currently unavailable. Please try again later.",
            },
        ) from exc
    except (
        GeminiInvalidResponseError,
        InvalidModelOutputError,
        InvalidQueryPlanOutputError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error": "invalid_llm_output",
                "message": (
                    "The AI service returned an unreadable response during Agent 1 execution."
                ),
            },
        ) from exc
    except (IdeaValidationError, QueryPlanValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error": "llm_schema_validation_failed",
                "message": "The AI response did not match the required Agent 1 schema.",
            },
        ) from exc
    except TavilyConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "search_not_configured",
                "message": "Web search service is not configured. Ensure TAVILY_API_KEY is set.",
            },
        ) from exc
    except TavilyAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error": "search_auth_failed",
                "message": "Web search service authentication failed.",
            },
        ) from exc
    except Agent1SearchFailedError as exc:
        raise HTTPException(
            status_code=exc.http_status,
            detail={
                "error": "web_search_failed",
                "message": "All planned web search queries failed during Agent 1 execution.",
                "errors": [err.model_dump(mode="json") for err in exc.errors],
            },
        ) from exc
    except TavilyProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "search_unavailable",
                "message": "Web search service is currently unavailable. Please try again later.",
            },
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "internal_server_error",
                "message": "An unexpected internal error occurred while running Agent 1.",
            },
        ) from exc


@app.post(
    "/api/v1/agent2/market-analysis",
    response_model=MarketAnalysisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Agent 2 — Market Analysis"],
)
def run_agent2_market_analysis(
    response: Response,
    payload: MarketAnalysisRequest = Depends(validate_market_analysis_request),
    agent: MarketAnalysisAgent = Depends(get_market_analysis_agent),
) -> MarketAnalysisResponse:
    """Run Agent 2 independently: market research, evidence extraction, and TAM/SAM/SOM sizing."""
    try:
        result = agent.run(payload)
        primary_llm_meta = (
            result.execution_metadata.llm_calls.get("evidence_analysis")
            or result.execution_metadata.llm_calls.get("query_planning")
            or result.execution_metadata.llm_calls.get("market_identification")
        )
        _apply_llm_metadata_headers(response, primary_llm_meta)
        return result
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "internal_server_error",
                "message": "An unexpected internal error occurred while running Agent 2.",
            },
        ) from exc


async def acquire_live_run_slot(request: Request) -> AsyncIterator[None]:
    """Enforce unified process-wide LIVE admission control before constructing providers.

    Acquires a slot under ``live_submission_lock`` shared with ``/api/v1/validations``
    and always releases it synchronously in ``finally`` so exceptions, timeouts, and
    task cancellations cannot leak capacity.
    """
    config = request.app.state.config
    acquired = False
    if config.mode == "live":
        async with request.app.state.live_submission_lock:
            active_tasks = sum(not task.done() for task in request.app.state.tasks.values())
            active_orchestrations = getattr(request.app.state, "active_live_orchestrations", 0)
            if active_tasks + active_orchestrations >= config.max_active_live_runs:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail={
                        "code": "live_run_limit",
                        "message": (
                            "The maximum number of active LIVE validations has been reached. "
                            "Wait for the active run to finish, then try again."
                        ),
                    },
                )
            request.app.state.active_live_orchestrations = active_orchestrations + 1
            acquired = True
    try:
        yield
    finally:
        if acquired:
            current = getattr(request.app.state, "active_live_orchestrations", 1)
            request.app.state.active_live_orchestrations = max(0, current - 1)


def validate_evaluation_submission(payload: StartupSubmission) -> StartupSubmission:
    """Validate submission semantics BEFORE live-run admission, graph construction, or API calls."""
    validation = validate_submission(
        payload.idea,
        payload.target_geography,
        payload.target_customer,
    )
    if not validation.valid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=build_validation_http_error_detail(validation),
        )
    if (
        validation.normalized_geography
        and validation.normalized_geography != payload.target_geography
    ):
        return payload.model_copy(update={"target_geography": validation.normalized_geography})
    return payload


async def acquire_active_run_guard(
    request: Request,
    payload: StartupSubmission = Depends(validate_evaluation_submission),
) -> AsyncIterator[None]:
    """Prevent concurrent duplicate execution for the same active run_id.

    Releases the run_id unconditionally in `finally` so completed or failed runs
    can be safely retried while independent run_ids execute concurrently.
    """
    active_ids: set[str] | None = getattr(request.app.state, "active_run_ids", None)
    if active_ids is None:
        active_ids = set()
        request.app.state.active_run_ids = active_ids
    lock = getattr(request.app.state, "live_submission_lock", None)

    acquired_id = False
    if lock is not None:
        async with lock:
            if payload.run_id in active_ids:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "code": "duplicate_active_run_id",
                        "message": (
                            "An evaluation with this run_id is already in progress. "
                            "Wait for it to complete or submit a new run_id."
                        ),
                    },
                )
            active_ids.add(payload.run_id)
            acquired_id = True
    else:
        if payload.run_id in active_ids:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "duplicate_active_run_id",
                    "message": (
                        "An evaluation with this run_id is already in progress. "
                        "Wait for it to complete or submit a new run_id."
                    ),
                },
            )
        active_ids.add(payload.run_id)
        acquired_id = True

    try:
        yield
    finally:
        if acquired_id:
            active_ids.discard(payload.run_id)


@app.post(
    "/api/v1/orchestrator/run",
    response_model=OrchestrationResponse,
    status_code=status.HTTP_200_OK,
    tags=["Orchestration"],
)
async def run_sequential_orchestration(
    payload: StartupSubmission = Depends(validate_evaluation_submission),
    _run_guard: None = Depends(acquire_active_run_guard),
    _live_slot: None = Depends(acquire_live_run_slot),
    orchestrator: LangGraphAgentOrchestrator | SequentialAgentOrchestrator = Depends(
        get_sequential_agent_orchestrator
    ),
) -> OrchestrationResponse:
    """Run parallel Phase 1 (Agent 1, Agent 2, Agent 3) + join via LangGraph orchestration."""
    try:
        return await orchestrator.run(payload)
    except HTTPException:
        raise
    except Exception as exc:
        # Keep unexpected request-level failures safe for clients. Agent-specific
        # failures are normally represented in the typed orchestration response.
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "orchestration_request_failed",
                "message": "The orchestration request could not be completed.",
            },
        ) from exc


class EvaluationValidationRequest(BaseModel):
    """Permissive pre-flight validation payload so semantic checks run before length rejection."""

    idea: str | None = None
    target_geography: str | None = None
    target_customer: str | None = None


@app.post(
    "/api/v2/evaluations/validate",
    response_model=SubmissionValidationResult,
    status_code=status.HTTP_200_OK,
    tags=["Evaluations (v2)"],
)
def validate_evaluation_input_endpoint(
    payload: EvaluationValidationRequest,
) -> SubmissionValidationResult:
    """Deterministic pre-flight input validation (zero live-run slots, zero LLM/Tavily calls)."""
    return validate_submission(
        payload.idea,
        payload.target_geography,
        payload.target_customer,
    )


@app.post(
    "/api/v2/evaluations",
    response_model=FinalEvaluationResponse,
    status_code=status.HTTP_200_OK,
    tags=["Evaluations (v2)"],
)
async def run_two_phase_evaluation(
    request: Request,
    payload: StartupSubmission = Depends(validate_evaluation_submission),
    _run_guard: None = Depends(acquire_active_run_guard),
    _live_slot: None = Depends(acquire_live_run_slot),
    orchestrator: LangGraphAgentOrchestrator = Depends(
        get_two_phase_evaluation_orchestrator
    ),
) -> FinalEvaluationResponse:
    """Execute the complete two-phase 6-agent LangGraph workflow and return FinalEvaluationResponse.

    Additive v2 contract preserving `/api/v1/orchestrator/run` unchanged.
    Partial agent failures and insufficient-evidence outcomes are returned inside
    the validated `FinalEvaluationResponse` rather than converted into HTTP 500.
    """
    try:
        result = await orchestrator.run_evaluation(payload)
    except asyncio.CancelledError:
        raise
    except HTTPException:
        raise
    except FinalEvaluationMissingError as exc:
        logger.warning("Two-phase evaluation completed without final_evaluation output.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "final_evaluation_unavailable",
                "message": "The evaluation workflow did not produce a final evaluation report.",
            },
        ) from exc
    except FinalEvaluationInvalidError as exc:
        logger.warning("Two-phase evaluation produced an invalid final_evaluation output.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "final_evaluation_invalid",
                "message": "The evaluation workflow produced an invalid final report.",
            },
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during two-phase evaluation request.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "evaluation_request_failed",
                "message": "The evaluation request could not be completed.",
            },
        ) from exc

    try:
        # Verify concrete response JSON-serializability before returning.
        serialized_eval = result.model_dump(mode="json")
    except (TypeError, ValueError, ValidationError) as exc:
        logger.exception("Failed to serialize FinalEvaluationResponse.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "evaluation_serialization_failed",
                "message": "The evaluation report could not be serialized.",
            },
        ) from exc

    # Persist completed evaluation so optional Agent 07 Advisor can load it by evaluation_id
    # without ever rerunning Agents 01–06.
    run_store = getattr(request.app.state, "run_store", None)
    if run_store is not None and hasattr(run_store, "save_evaluation"):
        try:
            run_store.save_evaluation(
                evaluation_id=result.metadata.evaluation_id,
                run_id=result.metadata.run_id,
                payload_dict=serialized_eval,
                created_at=(
                    result.metadata.generated_at.isoformat()
                    if result.metadata.generated_at
                    else None
                ),
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "Could not persist completed evaluation %s to run_store; continuing response.",
                result.metadata.evaluation_id,
            )

    return result


# ---------------------------------------------------------------------------
# Agent 07 — Optional Dual-Mode Startup Advisor Endpoints
# ---------------------------------------------------------------------------


def get_startup_advisor_service(
    request: Request,
    shared_llm_service: LLMFallbackService | None = Depends(get_shared_llm_service),
) -> StartupAdvisorService:
    """Build the optional Agent 07 StartupAdvisorService reusing shared Gemini/Groq wiring."""
    config = getattr(request.app.state, "config", None)
    mode = "live" if (config is not None and getattr(config, "mode", "demo") == "live") else "demo"
    return StartupAdvisorService(
        mode=mode,
        llm_service=shared_llm_service if mode == "live" else None,
    )


@app.post(
    "/api/v1/evaluations/{evaluation_id}/advisor/session",
    response_model=AdvisorSessionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Startup Advisor (Agent 07)"],
)
async def create_advisor_session(
    evaluation_id: str,
    request: Request,
    advisor_service: StartupAdvisorService = Depends(get_startup_advisor_service),
) -> AdvisorSessionResponse:
    """Load a persisted evaluation by evaluation_id and generate the initial Advisor brief."""
    run_store = getattr(request.app.state, "run_store", None)
    if run_store is None or not hasattr(run_store, "get_evaluation"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "evaluation_store_unavailable",
                "message": "Evaluation persistence store is not available.",
            },
        )
    context = load_advisor_context(run_store, evaluation_id)
    if context is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "evaluation_not_found",
                "message": (
                    "No persisted evaluation was found for this evaluation_id. "
                    "Run a startup evaluation first before starting the Advisor."
                ),
            },
        )
    return await advisor_service.create_session(context)


@app.post(
    "/api/v1/evaluations/{evaluation_id}/advisor/message",
    response_model=AdvisorMessageResponse,
    status_code=status.HTTP_200_OK,
    tags=["Startup Advisor (Agent 07)"],
)
async def send_advisor_message(
    evaluation_id: str,
    payload: AdvisorMessageRequest,
    request: Request,
    advisor_service: StartupAdvisorService = Depends(get_startup_advisor_service),
) -> AdvisorMessageResponse:
    """Answer a founder question grounded strictly in the persisted evaluation."""
    run_store = getattr(request.app.state, "run_store", None)
    if run_store is None or not hasattr(run_store, "get_evaluation"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "evaluation_store_unavailable",
                "message": "Evaluation persistence store is not available.",
            },
        )
    context = load_advisor_context(run_store, evaluation_id)
    if context is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "evaluation_not_found",
                "message": (
                    "No persisted evaluation was found for this evaluation_id. "
                    "Run a startup evaluation first before chatting with the Advisor."
                ),
            },
        )
    return await advisor_service.answer_message(context, payload)


# Preserve this app's Agent 1 and Agent 2 handlers as we compose them with staging's M1/M2
# routes and lifecycle.
_agent1_app = app


def create_app(db_path: Path | None = None, config=None) -> FastAPI:
    """Create the combined staging research API and PitchCheck Agent 1 & Agent 2 API."""
    from fastapi import APIRouter, Request
    from fastapi.exception_handlers import (
        http_exception_handler,
        request_validation_exception_handler,
    )
    from fastapi.exceptions import RequestValidationError
    from fastapi.routing import APIRoute
    from starlette.routing import Mount

    from app.api.report import router as report_generator_router
    from app.staging_main import create_app as create_staging_app

    combined = create_staging_app(db_path=db_path, config=config)

    feature_prefixes = ("/api/v1/ideas", "/api/v1/agent1/", "/api/v1/agent2/", "/api/search")

    async def merged_http_error(request: Request, exc: HTTPException):
        if request.url.path.startswith(feature_prefixes):
            return await http_exception_handler(request, exc)
        from app.core.errors import http_error_handler

        return await http_error_handler(request, exc)

    async def merged_validation_error(request: Request, exc: RequestValidationError):
        if request.url.path.startswith(feature_prefixes):
            return await request_validation_exception_handler(request, exc)
        from app.core.errors import validation_error_handler

        return await validation_error_handler(request, exc)

    combined.add_exception_handler(HTTPException, merged_http_error)
    combined.add_exception_handler(RequestValidationError, merged_validation_error)
    feature_routes = [
        route
        for route in _agent1_app.router.routes
        if isinstance(route, APIRoute)
        and route.path.startswith(("/api/v1/", "/api/v2/"))
        and route.path != "/api/v1/health"
    ]
    mount_index = next(
        (index for index, route in enumerate(combined.router.routes)
         if isinstance(route, Mount) and route.path in {"", "/"}),
        len(combined.router.routes),
    )
    before_count = len(combined.router.routes)
    combined.include_router(APIRouter(routes=feature_routes))
    combined.include_router(report_generator_router)
    added_routes = combined.router.routes[before_count:]
    del combined.router.routes[before_count:]
    for offset, route in enumerate(added_routes):
        combined.router.routes.insert(mount_index + offset, route)

    @combined.get("/", response_model=HealthResponse)
    def pitchcheck_root(request: Request):
        return read_root(request)

    # Register the content-negotiated root before the frontend catch-all mount.
    root_route = combined.router.routes.pop()
    combined.router.routes.insert(mount_index, root_route)
    return combined


app = create_app()
