"""
Competitor Discovery and Comparison Agent (Milestone 2)
---------------------------------------------------------
Part of: AI-Based Startup Idea Validator with Market Analysis Assistance

Discovers existing players in the market for a startup idea, compares their
offerings, and identifies gaps.

In LIVE mode: Tavily retrieves real web snippets; Gemini reasons over them to
produce structured competitor profiles, gap analysis, and a summary.

Without an analysis provider, retrieved snippets are returned as evidence
with a degraded/insufficient status; heuristics are not promoted to facts.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import ValidationError

from app.agents.competitor_analysis.schemas import (
    CandidateCompetitorAlternative,
    CompetitorAnalysisDiagnostics,
    CompetitorProfile,
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceClaim,
    EvidenceSource,
    RejectedCompetitorDiagnostic,
    RejectionClassification,
    SourceExcerpt,
    SourceOccurrence,
    _canonical_identity_excerpt,
    _classification_basis_is_valid,
    _contains_exact_name,
    _evidence_domain,
    _has_affirmative_identity_evidence,
    _has_affirmative_offering_evidence,
    _is_explicit_official_ownership,
    _looks_like_third_party_metadata,
    _normalize_http_url,
    _official_url_has_conflict,
)
from app.agents.market_analysis.schemas import MarketOverview
from app.providers.llm.errors import ProviderFailure
from app.providers.search.base import SearchProvider, SearchResult
from app.providers.tavily import TavilyProviderError
from app.schemas.diagnostics import ResearchOperationDiagnostic

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from app.agents.orchestrator.schemas import Agent3Context
    from app.providers.llm.competitor_analysis import GeminiCompetitorAnalysisProvider

# ---------------------------------------------------------------------------
# Query templates
# ---------------------------------------------------------------------------

COMPETITOR_QUERY_TEMPLATES: list[tuple[str, str]] = [
    ("{idea} competitors{customer_phrase}{scope_phrase}", "direct_competitors"),
    (
        "{idea} local and regional competitors{customer_serving_phrase}{geography_phrase}",
        "direct_competitors",
    ),
    (
        "{idea} emerging startups new market entrants{market_context_phrase}"
        "{geography_phrase} {year}",
        "direct_competitors",
    ),
    (
        "{idea} manual workflows spreadsheets traditional services legacy alternatives"
        "{customer_alternative_phrase}{geography_phrase}",
        "alternatives",
    ),
    (
        "{idea} products platforms providers{market_context_phrase}"
        "{customer_serving_phrase}{geography_phrase}",
        "direct_competitors",
    ),
    (
        "{idea} competitor pricing reviews weaknesses unmet needs"
        "{customer_serving_phrase}{geography_phrase}",
        "negative_evidence",
    ),
]


MAX_COMPETITOR_SEARCH_QUERIES = len(COMPETITOR_QUERY_TEMPLATES)
MAX_AGENT1_LEAD_QUERIES = 2
MIN_CONCURRENT_SEARCHES = 1
MAX_CONCURRENT_SEARCHES = 4
DEFAULT_MAX_CONCURRENT_SEARCHES = 1

_NON_BRAND_LEADING_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "ai",
        "b2b",
        "b2c",
        "b2g",
        "d2c",
        "saas",
        "mobile",
        "online",
        "digital",
        "smart",
        "on-demand",
        "cloud",
        "web",
        "local",
        "automated",
        "platform",
        "app",
        "software",
        "marketplace",
        "service",
        "services",
        "tool",
        "system",
        "startup",
        "company",
        "building",
        "creating",
        "developing",
    }
)

_GENERIC_TITLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "top",
        "best",
        "leading",
        "india",
        "indian",
        "global",
        "market",
        "report",
        "analysis",
        "industry",
        "trends",
        "startups",
        "companies",
        "competitors",
        "alternatives",
        "review",
        "reviews",
        "pricing",
        "guide",
        "overview",
        "list",
        "how",
        "why",
        "what",
        "the",
        "for",
        "and",
        "with",
        "from",
        "your",
        "our",
        "new",
        "online",
        "app",
        "service",
        "services",
        "platform",
        "platforms",
        "startup",
        "business",
    }
)

# Generic cross-industry structural synonym pairs (no vertical-specific hardcoding).
_STRUCTURAL_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("on-demand", "doorstep"),
    ("app", "platform"),
    ("saas", "software"),
    ("b2b", "enterprise"),
    ("marketplace", "aggregator"),
    ("subscription", "recurring"),
)


def _extract_startup_brand_and_category(
    idea: str,
    *,
    target_geography: str | None = None,
    target_customer: str | None = None,
) -> tuple[str | None, str]:
    """Separate an optional leading startup brand name from its core service/product category."""
    cleaned = re.sub(r"\s+", " ", idea.strip())
    if not cleaned:
        return None, ""

    startup_name: str | None = None
    remainder = cleaned

    # Pattern 1: "QuickWash is an on-demand ..." / "QuickWash — an on-demand ..." / "QuickWash: ..."
    intro_match = re.match(
        r"^(?P<brand>[A-Z][A-Za-z0-9.&'-]{1,30}(?:\s+[A-Z][A-Za-z0-9.&'-]{1,20})?)"
        r"\s*(?:(?:is\s+(?:a|an|the)\b)|[:—–-]\s+)(?P<rest>.+)$",
        cleaned,
    )
    if intro_match:
        candidate_brand = intro_match.group("brand").strip()
        first_word = candidate_brand.split()[0].casefold()
        if first_word not in _NON_BRAND_LEADING_WORDS:
            startup_name = candidate_brand
            remainder = intro_match.group("rest").strip()
    else:
        # Pattern 2: "A startup/app/platform named/called QuickWash that ..."
        named_match = re.search(
            r"\b(?:called|named)\s+(?P<brand>[A-Z][A-Za-z0-9.&'-]{1,30})\b",
            cleaned,
        )
        if named_match:
            candidate_brand = named_match.group("brand").strip()
            if candidate_brand.casefold() not in _NON_BRAND_LEADING_WORDS:
                startup_name = candidate_brand
                remainder = re.sub(
                    r"\b(?:called|named)\s+" + re.escape(candidate_brand) + r"\b",
                    "",
                    cleaned,
                ).strip()

    # Strip leading generic articles/intro fillers from the category phrase.
    category = re.sub(
        r"^(?:a|an|the)\s+(?:new\s+|innovative\s+|modern\s+)?",
        "",
        remainder,
        flags=re.IGNORECASE,
    ).strip()
    if target_geography and target_geography.strip():
        category = re.sub(
            r"\b(?:in|across|for)\s+" + re.escape(target_geography.strip()) + r"\b",
            "",
            category,
            flags=re.IGNORECASE,
        ).strip()
    if target_customer and target_customer.strip():
        category = re.sub(
            r"\b(?:for|targeting|serving)\s+" + re.escape(target_customer.strip()) + r"\b",
            "",
            category,
            flags=re.IGNORECASE,
        ).strip()

    # Trim to a focused search-friendly category phrase (first clause, <= 10 words).
    category = re.split(r"[.;!?]|\b(?:that|which|designed to|aimed at)\b", category, maxsplit=1)[0]
    category = re.sub(r"\s+", " ", category).strip(" ,:-")
    words = category.split()
    if len(words) > 10:
        category = " ".join(words[:10])
    if not category:
        category = " ".join(cleaned.split()[:10])
    return startup_name, category


def _apply_structural_synonym(phrase: str) -> str | None:
    """Return one generic structural synonym variant when applicable."""
    lowered = phrase.casefold()
    for src, dst in _STRUCTURAL_SYNONYMS:
        if re.search(rf"\b{re.escape(src)}\b", lowered):
            return re.sub(rf"\b{re.escape(src)}\b", dst, phrase, count=1, flags=re.IGNORECASE)
    return None


def _is_near_duplicate_query(candidate: str, existing_token_sets: list[set[str]]) -> bool:
    tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", candidate.casefold())
        if len(tok) > 1
    }
    if not tokens:
        return True
    for prior in existing_token_sets:
        union = tokens | prior
        if union and (len(tokens & prior) / len(union)) >= 0.8:
            return True
    return False


def _extract_agent1_leads(
    context: Agent3Context | None,
    explicit_leads: list[str] | tuple[str, ...] | None = None,
    *,
    startup_name: str | None = None,
) -> list[str]:
    """Extract unverified candidate company leads from Agent 01 evidence or explicit leads."""
    leads: list[str] = []
    seen: set[str] = set()
    startup_key = startup_name.casefold() if startup_name else ""

    def _add_lead(raw_name: str) -> None:
        cleaned = re.sub(r"\s+", " ", raw_name).strip(" ,:-–—|")
        key = cleaned.casefold()
        if (
            not cleaned
            or len(cleaned) < 2
            or len(cleaned) > 40
            or key in seen
            or key == startup_key
            or key in _GENERIC_TITLE_STOPWORDS
        ):
            return
        seen.add(key)
        leads.append(cleaned)

    for raw in explicit_leads or ():
        if isinstance(raw, str):
            _add_lead(raw)

    if context is not None:
        for ref in getattr(context, "agent1_evidence", ()) or ():
            cats = {
                str(c).casefold()
                for c in (
                    ([ref.category] if getattr(ref, "category", None) else [])
                    + list(getattr(ref, "matched_categories", ()) or ())
                )
            }
            if cats and not (cats & {"competitors", "existing_solutions", "market_players"}):
                continue
            title = (getattr(ref, "title", None) or "").strip()
            if not title:
                continue
            # Extract leading brand/company segment before " - ", " | ", or ":" in titles.
            head = re.split(r"\s+[-|—–:]\s+", title, maxsplit=1)[0].strip()
            head_words = head.split()
            if (
                1 <= len(head_words) <= 3
                and all(w[0].isupper() for w in head_words if w and w[0].isalpha())
                and not any(w.casefold() in _GENERIC_TITLE_STOPWORDS for w in head_words)
            ):
                _add_lead(head)

    return leads[:4]

# Expected provider/query failures isolated per query so sibling queries still run.
# asyncio.CancelledError and unexpected programming errors (TypeError, KeyError,
# AttributeError, etc.) are intentionally excluded and propagate out of TaskGroup,
# cancelling and joining all sibling tasks cleanly.
_EXPECTED_QUERY_EXCEPTIONS: tuple[type[Exception], ...] = (
    ProviderFailure,
    TavilyProviderError,
    httpx.HTTPError,
    TimeoutError,
    ConnectionError,
    OSError,
    RuntimeError,
)


@dataclass(frozen=True)
class _SearchQueryOutcome:
    """Immutable per-query search outcome used for deterministic ordered reduction."""

    index: int
    query: str
    category: str
    results: tuple[SearchResult, ...] = ()
    error: str | None = None
    provider_error_type: str | None = None
    provider_error_message: str | None = None
    timed_out: bool = False
    retry_count: int = 0
    duration_ms: int | None = None


def _resolve_async_search_provider_name(provider: object) -> str:
    inner = getattr(provider, "_provider", provider)
    explicit = getattr(inner, "provider_name", None)
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    cls_name = type(inner).__name__.lower()
    if "tavily" in cls_name:
        return "tavily"
    if "mock" in cls_name or "demo" in cls_name:
        return "mock"
    return cls_name or "unknown"


def _resolve_async_search_timeout_seconds(provider: object) -> float | None:
    inner = getattr(provider, "_provider", provider)
    value = getattr(inner, "configured_timeout_seconds", None)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0.0:
        return float(value)
    return None


def _classify_search_query_exception(exc: Exception) -> tuple[str, str, bool, int]:
    """Return safe (error_type, error_message, timed_out, retry_count) for Agent 3 search."""
    retry_count = int(getattr(exc, "retry_count", 0) or 0)
    if isinstance(exc, ProviderFailure):
        code = (exc.error.code or "provider_error").strip().lower()
        msg = exc.error.message or "Search provider request failed."
        return code, msg, code == "timeout", retry_count
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "timeout", "Search request timed out.", True, retry_count
    if isinstance(exc, (ConnectionError, httpx.ConnectError)):
        return "network_error", "Search provider could not be reached.", False, retry_count
    if isinstance(exc, (httpx.HTTPError, OSError)):
        return "network_error", "Search provider transport error.", False, retry_count
    return "provider_error", "Search provider request failed.", False, retry_count


def _validate_max_concurrent_searches(value: object) -> int:
    """Validate bounded per-run search concurrency in [1, 4], rejecting bools/non-ints."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"max_concurrent_searches must be an integer between "
            f"{MIN_CONCURRENT_SEARCHES} and {MAX_CONCURRENT_SEARCHES}."
        )
    if not (MIN_CONCURRENT_SEARCHES <= value <= MAX_CONCURRENT_SEARCHES):
        raise ValueError(
            f"max_concurrent_searches must be between "
            f"{MIN_CONCURRENT_SEARCHES} and {MAX_CONCURRENT_SEARCHES}."
        )
    return value


def _reduce_search_outcomes(
    outcomes: list[_SearchQueryOutcome],
) -> tuple[list[SearchResult], list[str], list[str]]:
    """Deterministically reduce indexed search outcomes strictly in original query order."""
    ordered = sorted(outcomes, key=lambda outcome: outcome.index)
    all_results: list[SearchResult] = []
    queries_used: list[str] = []
    errors: list[str] = []
    for outcome in ordered:
        if outcome.error is not None:
            errors.append(outcome.error)
        else:
            all_results.extend(outcome.results)
            queries_used.append(outcome.query)
    return all_results, queries_used, errors


def _build_queries(
    idea: str,
    target_geography: str | None = None,
    target_customer: str | None = None,
    market_overview: MarketOverview | None = None,
    *,
    idea_brief: object | None = None,
    agent1_leads: list[str] | tuple[str, ...] | None = None,
) -> list[tuple[str, str]]:
    """Build a bounded, category-oriented search plan from structured market context.

    Prioritizes industry, sub-industry, service category, business model, target
    customer, and target geography over the startup's own brand name so brand-name
    collisions cannot hijack competitor discovery.
    """
    year = str(datetime.now().year)
    geography = (
        target_geography.strip()
        if target_geography and target_geography.strip()
        else None
    )
    customer = target_customer.strip() if target_customer and target_customer.strip() else None
    startup_name, category_phrase = _extract_startup_brand_and_category(
        idea,
        target_geography=geography,
        target_customer=customer,
    )

    industry = (
        (market_overview.industry.strip() if market_overview and market_overview.industry else "")
        or (getattr(idea_brief, "industry", "") or "").strip()
    )
    sub_industry = (
        (
            market_overview.sub_industry.strip()
            if market_overview and market_overview.sub_industry
            else ""
        )
        or (getattr(idea_brief, "sub_industry", "") or "").strip()
    )
    business_model = (
        (
            market_overview.business_model.strip()
            if market_overview and market_overview.business_model
            else ""
        )
        or (getattr(idea_brief, "business_model", "") or "").strip()
    )

    primary_category = sub_industry or industry or category_phrase
    secondary_category = (
        industry
        if industry and industry.casefold() != primary_category.casefold()
        else category_phrase
    )
    synonym_category = _apply_structural_synonym(category_phrase) or primary_category

    scope_phrase = f" in {geography}" if geography else " globally"
    geography_phrase = f" in {geography}" if geography else ""
    customer_serving = f" for {customer}" if customer else ""
    bm_prefix = f"{business_model} " if business_model else ""

    planned_specs: list[tuple[str, str]] = [
        (
            f"{primary_category} companies startups{scope_phrase}",
            "direct_competitors",
        ),
        (
            f"leading {secondary_category} platforms providers{geography_phrase}",
            "direct_competitors",
        ),
        (
            f"{category_phrase} providers{customer_serving}{geography_phrase}"
            if customer
            else f"{category_phrase} local and regional providers{geography_phrase}",
            "direct_competitors",
        ),
        (
            f"{bm_prefix}{synonym_category} competitors{geography_phrase} {year}",
            "direct_competitors",
        ),
        (
            f"alternatives to {category_phrase}{customer_serving}{geography_phrase}",
            "alternatives",
        ),
        (
            f"{primary_category} competitor pricing reviews weaknesses unmet needs"
            f"{customer_serving}{geography_phrase}",
            "negative_evidence",
        ),
    ]

    # Use the startup name only for a single bounded brand-disambiguation query,
    # keeping at least 5 of the 6 core slots strictly category-oriented.
    if startup_name:
        planned_specs[3] = (
            f"{startup_name} {primary_category}{geography_phrase} competitors",
            "direct_competitors",
        )

    queries: list[tuple[str, str]] = []
    seen_token_sets: list[set[str]] = []

    def _append_unique(raw_query: str, category: str) -> bool:
        query = re.sub(r"\s+", " ", raw_query).strip()
        if len(query) > 300:
            query = query[:300].rsplit(" ", 1)[0].strip() or query[:300].strip()
        if not query or _is_near_duplicate_query(query, seen_token_sets):
            return False
        tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]+", query.casefold())
            if len(tok) > 1
        }
        queries.append((query, category))
        seen_token_sets.append(tokens)
        return True

    for raw_query, category in planned_specs:
        _append_unique(raw_query, category)
        if len(queries) >= MAX_COMPETITOR_SEARCH_QUERIES:
            break

    # Append up to MAX_AGENT1_LEAD_QUERIES targeted independent verification queries
    # for candidate company leads surfaced by Agent 01.
    lead_queries_added = 0
    for lead in agent1_leads or ():
        if lead_queries_added >= MAX_AGENT1_LEAD_QUERIES:
            break
        lead_query = f"{lead} {primary_category}{geography_phrase} services offerings"
        if _append_unique(lead_query, "direct_competitors"):
            lead_queries_added += 1

    return queries


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class CompetitorDiscoveryAgent:
    """
    Discovers competitors and compares their offerings for a given startup idea.

    In live mode an LLM provider is required so that Gemini can reason over
    the raw Tavily search snippets to produce structured output. Without an
    LLM provider, the report retains sources without asserting competitor facts.

    Usage (live):
        agent = CompetitorDiscoveryAgent(search_provider=tavily, llm_provider=gemini_competitor)
        report = await agent.run("AI resume screener for HR teams")

    Usage (demo):
        agent = CompetitorDiscoveryAgent(search_provider=mock_provider)
        report = await agent.run("AI resume screener for HR teams")
    """

    def __init__(
        self,
        search_provider: SearchProvider,
        llm_provider: GeminiCompetitorAnalysisProvider | None = None,
        *,
        max_concurrent_searches: int = DEFAULT_MAX_CONCURRENT_SEARCHES,
    ) -> None:
        self._search = search_provider
        self._llm = llm_provider
        self._max_concurrent_searches = _validate_max_concurrent_searches(
            max_concurrent_searches
        )

    @property
    def max_concurrent_searches(self) -> int:
        """Configured per-run concurrency limit for planned search queries (1..4)."""
        return self._max_concurrent_searches

    async def _execute_single_query(
        self, index: int, query_str: str, category: str
    ) -> _SearchQueryOutcome:
        started = time.perf_counter()
        try:
            results = await self._search.search(
                query=query_str,
                category=category,  # type: ignore[arg-type]
                round_number=1,
            )
            inner = getattr(self._search, "_provider", self._search)
            retry_count = int(getattr(inner, "last_retry_count", 0) or 0)
            return _SearchQueryOutcome(
                index=index,
                query=query_str,
                category=category,
                results=tuple(results),
                retry_count=retry_count,
                duration_ms=max(0, round((time.perf_counter() - started) * 1000)),
            )
        except _EXPECTED_QUERY_EXCEPTIONS as exc:
            error_type, safe_msg, timed_out, retry_count = _classify_search_query_exception(exc)
            return _SearchQueryOutcome(
                index=index,
                query=query_str,
                category=category,
                error=f"Query failed '{query_str}': search provider request failed.",
                provider_error_type=error_type,
                provider_error_message=safe_msg,
                timed_out=timed_out,
                retry_count=retry_count,
                duration_ms=max(0, round((time.perf_counter() - started) * 1000)),
            )

    async def _execute_searches(
        self, queries: list[tuple[str, str]]
    ) -> list[_SearchQueryOutcome]:
        """Run planned searches with per-run bounded concurrency and structured cleanup.

        Uses a fresh per-run asyncio.Semaphore (never shared across event loops)
        and asyncio.TaskGroup so external cancellation, timeouts, or unexpected
        programming errors cancel and join all sibling tasks before exiting.
        """
        if not queries:
            return []

        if self._max_concurrent_searches == 1:
            return [
                await self._execute_single_query(index, query_str, category)
                for index, (query_str, category) in enumerate(queries)
            ]

        semaphore = asyncio.Semaphore(self._max_concurrent_searches)

        async def _bounded_query(
            index: int, query_str: str, category: str
        ) -> _SearchQueryOutcome:
            async with semaphore:
                return await self._execute_single_query(index, query_str, category)

        tasks: list[asyncio.Task[_SearchQueryOutcome]] = []
        async with asyncio.TaskGroup() as tg:
            for index, (query_str, category) in enumerate(queries):
                tasks.append(tg.create_task(_bounded_query(index, query_str, category)))

        outcomes = [task.result() for task in tasks]
        outcomes.sort(key=lambda outcome: outcome.index)
        return outcomes

    async def run(
        self,
        idea: str,
        *,
        context: Agent3Context | None = None,
        target_geography: str | None = None,
        target_customer: str | None = None,
        agent1_leads: list[str] | tuple[str, ...] | None = None,
    ) -> CompetitorReport:
        """
        Run competitor discovery for the given startup idea.

        Args:
            idea: Plain-text startup idea description.

        Returns:
            CompetitorReport with competitors, gap analysis, and summary.
        """
        if context is not None:
            target_geography = target_geography or context.target_geography
            target_customer = target_customer or context.target_customer
        startup_name, _ = _extract_startup_brand_and_category(
            idea,
            target_geography=target_geography,
            target_customer=target_customer,
        )
        resolved_leads = _extract_agent1_leads(
            context,
            agent1_leads,
            startup_name=startup_name,
        )
        queries = _build_queries(
            idea,
            target_geography,
            target_customer,
            context.market_overview if context is not None else None,
            idea_brief=context.idea_brief if context is not None else None,
            agent1_leads=resolved_leads,
        )
        outcomes = await self._execute_searches(queries)
        all_results, queries_used, errors = _reduce_search_outcomes(outcomes)

        search_status = (
            CompetitorSearchStatus.FAILED
            if not queries_used
            else CompetitorSearchStatus.PARTIAL
            if errors
            else CompetitorSearchStatus.SUCCEEDED
        )

        evidence_sources = _prepare_sources(all_results)
        search_operations = _build_search_operation_diagnostics(
            outcomes,
            search_provider=_resolve_async_search_provider_name(self._search),
            timeout_seconds=_resolve_async_search_timeout_seconds(self._search),
        )
        search_failures_count = sum(1 for o in outcomes if o.error is not None)
        provider_failures: list[str] = list(
            dict.fromkeys(
                f"{o.provider_error_type}: {o.provider_error_message}"
                for o in outcomes
                if o.provider_error_type and o.provider_error_message
            )
        )
        diagnostics: dict[str, object] = {
            "analysis_status": "not_configured" if self._llm is None else "not_started",
            "analysis_call_started": False,
            "analysis_call_completed": False,
            "queries_generated": [q for q, _ in queries],
            "queries_executed": len(outcomes),
            "search_failures": search_failures_count,
            "sources_collected": len(evidence_sources),
            "agent1_leads_considered": list(resolved_leads),
            "provider_failures": provider_failures,
            "search_operations": search_operations,
        }
        if self._llm is None:
            diagnostics["failure_category"] = "provider_not_configured"

        # In live mode, hand identified snippets to Gemini for analysis.
        if self._llm is not None and all_results:
            diagnostics["analysis_status"] = "started"
            diagnostics["analysis_call_started"] = True
            try:
                return await self._run_llm_analysis(
                    idea,
                    evidence_sources,
                    queries_used,
                    errors,
                    search_status=search_status,
                    context=context,
                    diagnostics=diagnostics,
                )
            except Exception as exc:  # noqa: BLE001
                # If the LLM call fails, record a sanitized error and return degraded evidence.
                failure_category = _analysis_failure_category(exc)
                failure_phase = diagnostics.get("execution_phase")
                logger.warning(
                    "Agent 3 LLM competitor analysis failed in phase=%s (%s): %s",
                    failure_phase,
                    failure_category,
                    type(exc).__name__,
                    exc_info=exc,
                )
                errors.append(
                    f"LLM competitor analysis failed ({failure_category}); "
                    "returned retrieved evidence only."
                )
                diagnostics["analysis_status"] = "failed"
                diagnostics["failure_category"] = failure_category
                diagnostics["failure_phase"] = failure_phase
                provider_failures.append(f"llm_{failure_category}")
                diagnostics["provider_failures"] = list(dict.fromkeys(provider_failures))
                diagnostics["final_degradation_reason"] = (
                    f"Collected {len(evidence_sources)} source(s) across "
                    f"{len(queries_used)}/{len(outcomes)} "
                    f"queries, but Gemini competitor analysis failed ({failure_category})."
                )
                if failure_category == "unexpected_error":
                    diagnostics["failure_exception_type"] = type(exc).__name__

        # Demo mode (or LLM fallback): retain sources without heuristic claims.
        return self._run_evidence_safe_fallback(
            idea,
            evidence_sources,
            queries_used,
            errors,
            search_status=search_status,
            diagnostics=diagnostics,
        )

    # ------------------------------------------------------------------
    # LLM-based path (live mode)
    # ------------------------------------------------------------------

    async def _run_llm_analysis(
        self,
        idea: str,
        evidence_sources: list[EvidenceSource],
        queries_used: list[str],
        errors: list[str],
        *,
        search_status: CompetitorSearchStatus = CompetitorSearchStatus.UNKNOWN,
        context: Agent3Context | None = None,
        diagnostics: dict[str, object] | None = None,
    ) -> CompetitorReport:
        """Pass search snippets to Gemini and map its output to CompetitorReport."""
        if diagnostics is not None:
            diagnostics["execution_phase"] = "source_serialization"
        snippets = [source.model_dump(mode="json") for source in evidence_sources]

        if diagnostics is not None:
            diagnostics["execution_phase"] = "provider_input_preparation"
        analyse = self._llm.analyse  # type: ignore[union-attr]
        analyse_kwargs: dict[str, object] = {}
        if context is not None:
            analyse_kwargs["context"] = context
        if diagnostics is not None and _supports_keyword(analyse, "diagnostics"):
            analyse_kwargs["diagnostics"] = diagnostics
        analysis = await analyse(idea, snippets, **analyse_kwargs)
        if diagnostics is not None:
            diagnostics["analysis_call_completed"] = True
            diagnostics["execution_phase"] = "candidate_validation"

        source_index = {source.source_id: source for source in evidence_sources}
        sources_by_url: dict[str, list[EvidenceSource]] = {}
        for source in evidence_sources:
            normalized_url = _canonicalize_url(source.url)
            if normalized_url:
                sources_by_url.setdefault(normalized_url, []).append(source)

        competitors: list[CompetitorProfile] = []
        candidate_alternatives: list[CandidateCompetitorAlternative] = []
        seen_alternative_names: set[str] = set()
        rejected_candidates = 0
        dropped_claims = 0
        has_inference = False
        rejection_counts: dict[str, int] = {}
        rejected_candidates_detail: list[RejectedCompetitorDiagnostic] = []
        candidates_discovered: list[str] = []

        _LIMITATION_BY_REASON: dict[str, str] = {
            "identity_evidence_missing": (
                "Mentioned in retrieved sources without strict affirmative "
                "entity-identity phrasing."
            ),
            "candidate_source_url_mismatch": (
                "Candidate URL did not match the retrieved identity source URL."
            ),
            "no_attributed_offering": (
                "Missing direct verbatim offering attribution in retrieved snippets."
            ),
            "profile_validation_error": (
                "Candidate failed full CompetitorProfile schema verification."
            ),
        }

        def retain_alternative(
            cand_name: str,
            cand_type: str,
            cand_basis: str,
            id_sources: list[EvidenceSource],
            reason: str,
            *,
            candidate_url: str | None = None,
        ) -> None:
            cleaned_name = cand_name.strip()
            key = cleaned_name.casefold()
            if not cleaned_name or not id_sources or key in seen_alternative_names:
                return
            seen_alternative_names.add(key)
            ordered_id_sources = sorted(id_sources, key=lambda s: s.source_id)
            primary = ordered_id_sources[0]
            resolved_type: Literal["direct", "indirect", "substitute", "unknown"] = (
                cand_type
                if cand_type in {"direct", "indirect", "substitute", "unknown"}
                else "unknown"
            )
            cand_category: Literal["potential", "adjacent"] = (
                "adjacent" if resolved_type in {"indirect", "substitute"} else "potential"
            )
            # Only surface a website when it matches an actual retrieved source URL
            # (never fabricated).
            source_urls = list(dict.fromkeys(s.url for s in ordered_id_sources))
            verified_website: str | None = None
            if candidate_url and candidate_url.strip():
                norm_cand = _canonicalize_url(candidate_url)
                for u in source_urls:
                    if norm_cand and _canonicalize_url(u) == norm_cand:
                        verified_website = u
                        break
            limitations_list = [
                _LIMITATION_BY_REASON.get(
                    reason,
                    f"Retained pending verification ({reason.replace('_', ' ')}).",
                ),
                "Not independently verified as a confirmed competitor profile.",
            ]
            if verified_website is None:
                limitations_list.append("Official website not independently verified.")
            candidate_alternatives.append(
                CandidateCompetitorAlternative(
                    name=cleaned_name,
                    candidate_category=cand_category,
                    competitor_type=resolved_type,
                    website=verified_website,
                    evidence_classification=(
                        "partially_supported" if len(ordered_id_sources) >= 2 else "inferred"
                    ),
                    classification_basis=(
                        cand_basis.strip()
                        if cand_basis and cand_basis.strip()
                        else (
                            "Analytical inference: Mentioned in retrieved sources, retained as "
                            "a possible competitor/alternative pending direct offering "
                            "verification."
                        )
                    ),
                    retention_reason=reason,
                    verification_limitations=limitations_list,
                    source_ids=[s.source_id for s in ordered_id_sources],
                    source_urls=source_urls,
                    supporting_excerpt=primary.text[:500],
                )
            )

        def reject_candidate(
            reason: str,
            claims_count: int,
            *,
            cand_name: str = "",
            classification: RejectionClassification = "insufficient_evidence",
            source_ids: list[str] | None = None,
        ) -> None:
            nonlocal rejected_candidates, dropped_claims
            rejected_candidates += 1
            dropped_claims += max(1, claims_count)
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
            if cand_name.strip():
                rejected_candidates_detail.append(
                    RejectedCompetitorDiagnostic(
                        name=cand_name.strip(),
                        rejection_classification=classification,
                        reason=reason,
                        source_ids=list(source_ids or []),
                    )
                )

        for candidate in analysis.competitors:
            if candidate.name.strip() and candidate.name.strip() not in candidates_discovered:
                candidates_discovered.append(candidate.name.strip())
            normalized_url = _canonicalize_url(candidate.url)
            matching_url_sources = sources_by_url.get(normalized_url or "", [])
            identity_sources = [
                source for source in evidence_sources
                if _has_affirmative_identity_evidence(source.text, candidate.name)
            ]
            if not candidate.name.strip():
                reject_candidate(
                    "invalid_candidate_name",
                    len(candidate.claims),
                    classification="not_a_competitor",
                )
                continue
            if not identity_sources:
                mention_sources = [
                    source
                    for source in evidence_sources
                    if _contains_exact_name(source.text, candidate.name)
                ]
                if mention_sources:
                    retain_alternative(
                        candidate.name,
                        candidate.competitor_type,
                        candidate.classification_basis,
                        mention_sources,
                        "identity_evidence_missing",
                    )
                reject_candidate(
                    "identity_evidence_missing",
                    len(candidate.claims),
                    cand_name=candidate.name,
                    classification=(
                        "unverified_candidate" if mention_sources else "insufficient_evidence"
                    ),
                    source_ids=[s.source_id for s in mention_sources],
                )
                continue
            if not any(source.source_id in {item.source_id for item in identity_sources}
                       for source in matching_url_sources):
                retain_alternative(
                    candidate.name,
                    candidate.competitor_type,
                    candidate.classification_basis,
                    identity_sources,
                    "candidate_source_url_mismatch",
                )
                reject_candidate(
                    "candidate_source_url_mismatch",
                    len(candidate.claims),
                    cand_name=candidate.name,
                    classification="unverified_candidate",
                    source_ids=[s.source_id for s in identity_sources],
                )
                continue

            verified_claims, rejected_claims = _validate_claims(
                candidate.claims,
                source_index,
                required_phrase=candidate.name,
            )
            official_url, official_claims, rejected_official_claims = _validate_official_url(
                candidate.official_url,
                verified_claims,
                candidate.name,
                source_index,
                evidence_sources,
            )
            verified_claims = [
                claim for claim in verified_claims if claim.field != "official_website"
            ] + official_claims
            dropped_claims += rejected_claims
            dropped_claims += rejected_official_claims
            rejected_profile_claims = rejected_claims + rejected_official_claims
            if rejected_profile_claims:
                rejection_counts["profile_claim_validation"] = (
                    rejection_counts.get("profile_claim_validation", 0)
                    + rejected_profile_claims
                )
            has_inference |= any(claim.claim_type == "inference" for claim in verified_claims)
            classification_basis = candidate.classification_basis
            competitor_type = candidate.competitor_type
            if not _classification_basis_is_valid(competitor_type, classification_basis):
                competitor_type = "unknown"
                classification_basis = (
                    "Analytical inference: No acceptable classification basis was supplied; "
                    "the competitor relationship remains unknown."
                )
            # Classification is a model judgment even when its factual claims are attributed.
            has_inference = True
            if not any(
                claim.claim_type == "source_attributed"
                and claim.field == "offering"
                for claim in verified_claims
            ):
                retain_alternative(
                    candidate.name,
                    competitor_type,
                    classification_basis,
                    identity_sources,
                    "no_attributed_offering",
                )
                reject_candidate(
                    "no_attributed_offering",
                    0,
                    cand_name=candidate.name,
                    classification="unverified_candidate",
                    source_ids=[s.source_id for s in identity_sources],
                )
                continue

            identity_claims = [
                EvidenceClaim(
                    field="competitor_identity",
                    text=source.text,
                    claim_type="source_attributed",
                    source_ids=[source.source_id],
                    source_excerpts=[
                        SourceExcerpt(
                            source_id=source.source_id,
                            excerpt=source.text,
                            source_url=source.url,
                            source_title=source.title,
                        )
                    ],
                )
                for source in sorted(identity_sources, key=lambda source: source.source_id)
            ]
            claims = [*identity_claims, *verified_claims]
            representative_excerpt = _canonical_identity_excerpt(
                identity_claims, candidate.name, source_index
            )
            representative_source = source_index[representative_excerpt.source_id]
            profile_source_ids = list(dict.fromkeys(
                source_id for claim in claims for source_id in claim.source_ids
            ))
            profile_sources = [source_index[source_id] for source_id in profile_source_ids]
            verified_url = representative_source.url
            attributed_claims = [
                claim for claim in verified_claims if claim.claim_type == "source_attributed"
            ]
            evidence_source_count = len(set(profile_source_ids + [
                source_id
                for claim in attributed_claims
                for source_id in claim.source_ids
            ]))
            available_fields = {claim.field for claim in attributed_claims}
            try:
                profile = CompetitorProfile(
                    name=candidate.name.strip(),
                    url=verified_url,
                    official_url=official_url,
                    competitor_type=competitor_type,
                    classification_basis=classification_basis,
                    domain=_evidence_domain(verified_url) or "",
                    description="; ".join(
                        _attributed_claim_text(claim)
                        for claim in attributed_claims
                        if claim.field == "description"
                    ),
                    source_urls=list(dict.fromkeys(source.url for source in profile_sources)),
                    offerings=[
                        _attributed_claim_text(claim)
                        for claim in attributed_claims
                        if claim.field == "offering"
                    ],
                    strengths=[
                        _attributed_claim_text(claim)
                        for claim in attributed_claims
                        if claim.field == "strength"
                    ],
                    weaknesses=[
                        _attributed_claim_text(claim)
                        for claim in attributed_claims
                        if claim.field == "weakness"
                    ],
                    source_ids=profile_source_ids,
                    claims=claims,
                    evidence_quality=(
                        "multiple_sources" if evidence_source_count > 1 else "single_source"
                    ),
                    unavailable_fields=[
                        field_name
                        for field_name, claim_field in (
                            ("description", "description"),
                            ("offerings", "offering"),
                            ("strengths", "strength"),
                            ("weaknesses", "weakness"),
                        )
                        if claim_field not in available_fields
                    ] + (["official_url"] if official_url is None else []),
                )
            except (ValidationError, ValueError) as exc:
                logger.warning(
                    "Agent 3 candidate '%s' failed CompetitorProfile validation; "
                    "retaining as unverified alternative.",
                    candidate.name.strip(),
                    exc_info=exc,
                )
                retain_alternative(
                    candidate.name,
                    competitor_type,
                    classification_basis,
                    identity_sources,
                    "profile_validation_error",
                )
                reject_candidate(
                    "profile_validation_error",
                    len(claims),
                    cand_name=candidate.name,
                    classification="unverified_candidate",
                    source_ids=profile_source_ids,
                )
                continue
            competitors.append(profile)

        if diagnostics is not None:
            diagnostics["execution_phase"] = "market_gap_validation"

        # Retain any Phase 1 (Agent 01) competitor leads that were not promoted to verified
        # competitors or already retained in candidate_alternatives, strictly as unverified
        # adjacent/potential leads with their real Phase 1 source references (never fabricated).
        if context is not None:
            verified_names = {c.name.casefold() for c in competitors}
            for lead_name in list((diagnostics or {}).get("agent1_leads_considered", [])):
                if not isinstance(lead_name, str) or not lead_name.strip():
                    continue
                lead_key = lead_name.strip().casefold()
                if lead_key in verified_names or lead_key in seen_alternative_names:
                    continue
                lead_a3_sources = [
                    s for s in evidence_sources if _contains_exact_name(s.text, lead_name)
                ]
                if lead_a3_sources:
                    retain_alternative(
                        lead_name,
                        "indirect",
                        "Analytical inference: Competitor lead surfaced in Phase 1 research and "
                        "mentioned in retrieved Agent 03 sources, pending direct offering "
                        "verification.",
                        lead_a3_sources,
                        "phase1_lead_pending_verification",
                    )
                else:
                    matching_refs = [
                        ref
                        for ref in context.agent1_evidence
                        if ref.url
                        and ref.title
                        and _contains_exact_name(ref.title, lead_name)
                    ]
                    if matching_refs:
                        seen_alternative_names.add(lead_key)
                        candidate_alternatives.append(
                            CandidateCompetitorAlternative(
                                name=lead_name.strip(),
                                candidate_category="adjacent",
                                competitor_type="indirect",
                                website=None,
                                evidence_classification="unverified",
                                classification_basis=(
                                    "Surfaced as a competitor lead in Phase 1 (Agent 01) research; "
                                    "retained as an unverified adjacent alternative."
                                ),
                                retention_reason="phase1_lead_not_in_agent3_search",
                                verification_limitations=[
                                    "Surfaced in Phase 1 research; not independently verified "
                                    "by Agent 03.",
                                    "Official website and offering details not verified.",
                                ],
                                source_ids=[],
                                source_urls=list(dict.fromkeys(ref.url for ref in matching_refs)),
                                supporting_excerpt=(matching_refs[0].title or "")[:500],
                            )
                        )

        market_gap_claims, rejected_gaps = _validate_claims(
            analysis.gap_analysis,
            source_index,
            expected_field="market_gap",
            allow_inference=True,
        )
        dropped_claims += rejected_gaps
        has_inference |= any(claim.claim_type == "inference" for claim in market_gap_claims)
        sourced_gaps = [
            claim
            for claim in market_gap_claims
            if claim.claim_type == "source_attributed"
        ]
        rejection_counts["market_gap_claims"] = rejected_gaps
        if rejected_gaps == 0:
            rejection_counts.pop("market_gap_claims")
        diag_ctx = diagnostics or {}
        final_degradation_reason: str | None = None
        if not competitors and candidate_alternatives:
            evidence_status = "partial"
            alt_names = ", ".join(alt.name for alt in candidate_alternatives)
            final_degradation_reason = (
                f"Retrieved {len(evidence_sources)} source(s) and discovered "
                f"{len(candidates_discovered)} candidate(s), but none met full verbatim "
                f"offering-attribution rules; retained {len(candidate_alternatives)} as "
                f"unverified candidate alternative(s)."
            )
            summary = (
                f"No competitor profile met full verbatim offering-attribution rules, "
                f"but retrieved sources mention possible competitor(s)/alternative(s): "
                f"{alt_names}. Retained separately as candidate alternatives with source links."
            )
        elif not competitors:
            evidence_status = "insufficient"
            if len(analysis.competitors) == 0:
                final_degradation_reason = (
                    f"Executed {diag_ctx.get('queries_executed', len(queries_used))} queries "
                    f"and collected {len(evidence_sources)} source(s), but no verifiable "
                    f"competitor candidates were extracted from the retrieved snippets."
                )
            else:
                reason_summary = ", ".join(
                    f"{k}={v}" for k, v in sorted(rejection_counts.items())
                )
                final_degradation_reason = (
                    f"Discovered {len(candidates_discovered)} candidate(s) across "
                    f"{len(evidence_sources)} source(s), but all were rejected during "
                    f"source-grounding checks ({reason_summary})."
                )
            summary = (
                "No competitor profiles passed source-attribution requirements; available "
                "evidence is insufficient for a meaningful profile."
            )
        elif errors or rejected_candidates or dropped_claims or has_inference:
            evidence_status = "partial"
            summary = (
                "Some claims were unsupported or are analytical inferences. Included "
                "source-attributed excerpts reproduce retrieved text; they are not "
                "independent factual verification."
            )
        else:
            evidence_status = "source_attributed"
            names = ", ".join(profile.name for profile in competitors)
            summary = (
                f"Retrieved snippets contain source-attributed excerpts for these candidates: "
                f"{names}. The excerpts are not independent factual verification."
            )

        if diagnostics is not None:
            diagnostics["execution_phase"] = "report_assembly"
        return CompetitorReport(
            idea=idea,
            competitors=competitors,
            candidate_alternatives=candidate_alternatives,
            gap_analysis=[_attributed_claim_text(claim) for claim in sourced_gaps],
            market_gap_claims=market_gap_claims,
            summary=summary,
            search_queries_used=queries_used,
            errors=errors,
            sources=evidence_sources,
            evidence_status=evidence_status,
            search_status=search_status,
            unavailable_information=(
                (["competitor_profiles"] if not competitors else [])
                + (["market_gaps"] if not sourced_gaps else [])
            ),
            unsupported_claims_count=dropped_claims,
            diagnostics=CompetitorAnalysisDiagnostics(
                analysis_status="completed",
                analysis_call_started=True,
                analysis_call_completed=True,
                queries_generated=list(diag_ctx.get("queries_generated", [])),  # type: ignore[arg-type]
                queries_executed=int(diag_ctx.get("queries_executed", len(queries_used))),  # type: ignore[arg-type]
                search_failures=int(diag_ctx.get("search_failures", 0)),  # type: ignore[arg-type]
                sources_collected=len(evidence_sources),
                agent1_leads_considered=list(diag_ctx.get("agent1_leads_considered", [])),  # type: ignore[arg-type]
                candidates_discovered=candidates_discovered,
                candidates_independently_verified=[p.name for p in competitors],
                rejected_candidates_detail=rejected_candidates_detail,
                proposed_competitor_candidates=len(analysis.competitors),
                rejected_competitor_candidates=rejected_candidates,
                accepted_competitor_profiles=len(competitors),
                accepted_market_gaps=len(sourced_gaps),
                rejection_counts=rejection_counts,
                provider_failures=list(diag_ctx.get("provider_failures", [])),  # type: ignore[arg-type]
                provider_attempts=list(diag_ctx.get("provider_attempts", [])),  # type: ignore[arg-type]
                final_degradation_reason=final_degradation_reason,
                search_operations=list(
                    diag_ctx.get("search_operations", [])  # type: ignore[arg-type]
                ),
            ),
        )

    # ------------------------------------------------------------------
    # Evidence-safe fallback (demo mode / LLM fallback)
    # ------------------------------------------------------------------

    def _run_evidence_safe_fallback(
        self,
        idea: str,
        evidence_sources: list[EvidenceSource],
        queries_used: list[str],
        errors: list[str],
        *,
        search_status: CompetitorSearchStatus = CompetitorSearchStatus.UNKNOWN,
        diagnostics: dict[str, object] | None = None,
    ) -> CompetitorReport:
        has_evidence = bool(evidence_sources)
        evidence_status = "degraded" if has_evidence else "insufficient"
        diag_payload = dict(diagnostics or {})
        if not diag_payload.get("final_degradation_reason"):
            if search_status == CompetitorSearchStatus.FAILED:
                diag_payload["final_degradation_reason"] = (
                    f"All {diag_payload.get('queries_executed', 0)} competitor "
                    "search queries failed."
                )
            elif not has_evidence:
                diag_payload["final_degradation_reason"] = (
                    f"Executed {diag_payload.get('queries_executed', len(queries_used))} queries "
                    "but retrieved zero usable sources."
                )
            elif diag_payload.get("analysis_status") == "not_configured":
                diag_payload["final_degradation_reason"] = (
                    f"Collected {len(evidence_sources)} source(s), but LLM competitor analysis "
                    "provider is not configured (demo/offline mode)."
                )
        summary = (
            "No competitor profiles are reported because source-grounded model validation "
            "was unavailable. Retrieved snippets are retained for review."
            if has_evidence
            else _empty_evidence_summary(search_status)
        )

        if diagnostics is not None:
            diagnostics["execution_phase"] = "report_assembly"
        return CompetitorReport(
            idea=idea,
            competitors=[],
            gap_analysis=[],
            summary=summary,
            search_queries_used=queries_used,
            errors=errors,
            sources=evidence_sources,
            evidence_status=evidence_status,
            search_status=search_status,
            unavailable_information=["competitor_profiles", "market_gaps"],
            diagnostics=CompetitorAnalysisDiagnostics(**diag_payload),
        )


# ---------------------------------------------------------------------------
# Evidence validation helpers
# ---------------------------------------------------------------------------


def _build_search_operation_diagnostics(
    outcomes: list[_SearchQueryOutcome],
    *,
    search_provider: str,
    timeout_seconds: float | None,
) -> list[ResearchOperationDiagnostic]:
    """Build per-query machine-readable research diagnostics in original query order."""
    ordered = sorted(outcomes, key=lambda outcome: outcome.index)
    seen_source_ids: set[str] = set()
    operations: list[ResearchOperationDiagnostic] = []
    for outcome in ordered:
        if outcome.error is not None:
            reasons = (
                [outcome.provider_error_type]
                if outcome.provider_error_type
                else ["provider_error"]
            )
            operations.append(
                ResearchOperationDiagnostic(
                    query=outcome.query,
                    research_category=outcome.category,
                    search_provider=search_provider,
                    results_retrieved=0,
                    results_retained=0,
                    sources_extracted=0,
                    sources_rejected=0,
                    rejection_or_failure_reasons=reasons,
                    provider_error_type=outcome.provider_error_type,
                    provider_error_message=outcome.provider_error_message,
                    timed_out=outcome.timed_out,
                    timeout_seconds=timeout_seconds,
                    retry_count=outcome.retry_count,
                    duration_ms=outcome.duration_ms,
                )
            )
            continue

        retrieved = len(outcome.results)
        retained = 0
        extracted = 0
        rejected = 0
        reasons: list[str] = []
        for result in outcome.results:
            text = result.text or result.snippet or ""
            canonical_url = _canonicalize_url(result.url) or result.url.strip()
            if not canonical_url:
                rejected += 1
                if "invalid_url" not in reasons:
                    reasons.append("invalid_url")
                continue
            retained += 1
            identity = json.dumps(
                [canonical_url, result.title or "", text],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            source_id = "src_" + sha256(identity.encode("utf-8")).hexdigest()
            if source_id not in seen_source_ids:
                seen_source_ids.add(source_id)
                extracted += 1
        operations.append(
            ResearchOperationDiagnostic(
                query=outcome.query,
                research_category=outcome.category,
                search_provider=search_provider,
                results_retrieved=retrieved,
                results_retained=retained,
                sources_extracted=extracted,
                sources_rejected=rejected,
                rejection_or_failure_reasons=reasons,
                provider_error_type=None,
                provider_error_message=None,
                timed_out=False,
                timeout_seconds=timeout_seconds,
                retry_count=outcome.retry_count,
                duration_ms=outcome.duration_ms,
            )
        )
    return operations


def _prepare_sources(results: list[SearchResult]) -> list[EvidenceSource]:
    """Deduplicate source content while retaining each query/category occurrence."""
    sources: dict[str, EvidenceSource] = {}
    for result in results:
        text = result.text or result.snippet or ""
        canonical_url = _canonicalize_url(result.url) or result.url.strip()
        identity = json.dumps(
            [canonical_url, result.title or "", text],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        source_id = "src_" + sha256(identity.encode("utf-8")).hexdigest()
        occurrence = SourceOccurrence(
            query=result.query or "",
            category=str(result.category),
            published_at=result.published_at,
            retrieved_at=result.retrieved_at,
            provider_score=result.provider_score,
            provider_metadata=result.provider_metadata,
        )
        if source_id not in sources:
            sources[source_id] = EvidenceSource(
                source_id=source_id,
                url=result.url,
                title=result.title or "",
                query=result.query or "",
                category=str(result.category),
                text=text,
                occurrences=[occurrence],
                published_at=result.published_at,
                retrieved_at=result.retrieved_at,
                provider_score=result.provider_score,
                provider_metadata=result.provider_metadata,
            )
        elif occurrence not in sources[source_id].occurrences:
            sources[source_id].occurrences.append(occurrence)
            existing = sources[source_id]
            if existing.published_at is None:
                existing.published_at = result.published_at
            if existing.retrieved_at is None:
                existing.retrieved_at = result.retrieved_at
            if existing.provider_score is None:
                existing.provider_score = result.provider_score
            if result.provider_metadata:
                merged_metadata = dict(existing.provider_metadata or {})
                for key, value in result.provider_metadata.items():
                    merged_metadata.setdefault(key, value)
                existing.provider_metadata = merged_metadata
    return list(sources.values())


def _validate_official_url(
    proposed_url: str | None,
    claims: list[EvidenceClaim],
    competitor_name: str,
    source_index: dict[str, EvidenceSource],
    all_sources: list[EvidenceSource] | None = None,
) -> tuple[str | None, list[EvidenceClaim], int]:
    """Accept only an exact assertion without recognized conflicts in retrieved evidence."""
    official_claims = [
        claim
        for claim in claims
        if claim.field == "official_website" and claim.claim_type == "source_attributed"
    ]
    if proposed_url is None:
        return None, [], len(official_claims)
    normalized_proposed = _normalize_http_url(proposed_url)
    if not normalized_proposed:
        return None, [], max(1, len(official_claims))

    accepted: list[EvidenceClaim] = []
    for claim in official_claims:
        if len(claim.source_ids) != 1:
            continue
        for citation in claim.source_excerpts:
            source = source_index.get(citation.source_id)
            if source is None or not source.title.strip():
                continue
            if _normalize_http_url(source.url) != normalized_proposed:
                continue
            if _looks_like_third_party_metadata(source.url, source.title):
                continue
            if not _is_explicit_official_ownership(
                competitor_name, proposed_url, citation.excerpt
            ):
                continue
            accepted.append(claim)
            break
    evidence_texts = [source.text for source in (all_sources or list(source_index.values()))]
    if not accepted or _official_url_has_conflict(competitor_name, proposed_url, evidence_texts):
        return None, [], max(1, len(official_claims))
    # The proposed URL is accepted only because it occurs verbatim in a cited excerpt.
    return proposed_url, accepted, len(official_claims) - len(accepted)


def _canonicalize_url(value: str) -> str | None:
    """Normalize URL host casing, default ports, and one trailing path slash."""
    try:
        parsed = urlsplit(value.strip())
        scheme = parsed.scheme.casefold()
        hostname = parsed.hostname
        if (
            scheme not in {"http", "https"}
            or not hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            return None
        port = parsed.port
        hostname = hostname.casefold().rstrip(".")
        host = f"[{hostname}]" if ":" in hostname else hostname
        if port is not None and not (
            (scheme == "http" and port == 80)
            or (scheme == "https" and port == 443)
        ):
            host = f"{host}:{port}"
        path = parsed.path
        if path.endswith("/"):
            path = path[:-1]
        return urlunsplit((scheme, host, path, parsed.query, ""))
    except (ValueError, TypeError):
        return None


def _normalize_text(value: str) -> str:
    return re.sub(r"\W+", " ", value.casefold()).strip()


def _contains_phrase(text: str, phrase: str) -> bool:
    normalized_text = _normalize_text(text)
    normalized_phrase = _normalize_text(phrase)
    return bool(normalized_phrase and f" {normalized_phrase} " in f" {normalized_text} ")


def _validate_claims(
    candidates: list,
    source_index: dict[str, EvidenceSource],
    *,
    expected_field: str | None = None,
    required_phrase: str | None = None,
    allow_inference: bool = True,
) -> tuple[list[EvidenceClaim], int]:
    """Keep only exact full-snippet attributions or relevant, labeled inferences."""
    claims: list[EvidenceClaim] = []
    rejected = 0
    for candidate in candidates:
        text = candidate.text.strip()
        field = candidate.field
        if not text or (expected_field is not None and field != expected_field):
            rejected += 1
            continue
        excerpts = candidate.source_excerpts
        excerpt_ids = [item.source_id for item in excerpts]
        if (
            not candidate.source_ids
            or not excerpts
            or candidate.source_ids != excerpt_ids
            or any(source_id not in source_index for source_id in excerpt_ids)
        ):
            rejected += 1
            continue
        source_attributions: list[tuple[str, str]] = []
        for item in excerpts:
            source = source_index[item.source_id]
            excerpt_is_exact_source = item.excerpt == source.text
            competitor_is_named = (
                required_phrase is None
                or _contains_phrase(item.excerpt, required_phrase)
            )
            offering_is_associated = (
                field != "offering"
                or candidate.claim_type != "source_attributed"
                or required_phrase is None
                or _has_affirmative_offering_evidence(item.excerpt, required_phrase)
            )
            if not excerpt_is_exact_source or not competitor_is_named or not offering_is_associated:
                source_attributions = []
                break
            source_attributions.append((item.source_id, item.excerpt))
        if not source_attributions:
            rejected += 1
            continue

        if candidate.claim_type == "source_attributed":
            if any(text != excerpt for _, excerpt in source_attributions):
                rejected += 1
                continue
            if candidate.inference_basis:
                rejected += 1
                continue
        elif candidate.claim_type == "inference":
            if (
                not allow_inference
                or not text.startswith("Analytical inference:")
                or not (candidate.inference_basis or "").strip()
            ):
                rejected += 1
                continue
        else:
            rejected += 1
            continue

        claims.append(
            EvidenceClaim(
                field=field,
                text=text,
                claim_type=candidate.claim_type,
                source_ids=candidate.source_ids,
                source_excerpts=[
                    SourceExcerpt(
                        source_id=source_id,
                        excerpt=excerpt,
                        source_url=source_index[source_id].url,
                        source_title=source_index[source_id].title,
                    )
                    for source_id, excerpt in source_attributions
                ],
                inference_basis=(
                    candidate.inference_basis
                    if candidate.claim_type == "inference"
                    else None
                ),
            )
        )
    return claims, rejected


def _attributed_claim_text(claim: EvidenceClaim) -> str:
    """Format a quote so legacy string fields retain explicit attribution."""
    source_labels = ", ".join(claim.source_ids)
    return f"Source excerpt [{source_labels}]: \"{claim.text}\""


def _empty_evidence_summary(search_status: CompetitorSearchStatus) -> str:
    """Return an honest summary distinguishing search failures from empty search results."""
    if search_status == CompetitorSearchStatus.FAILED:
        return (
            "Competitor searches failed before usable results could be collected. "
            "No conclusion about the competitive landscape can be drawn."
        )
    if search_status == CompetitorSearchStatus.PARTIAL:
        return (
            "Insufficient retrieved evidence: some competitor searches failed and "
            "no usable competitor evidence was found. This does not establish that "
            "competitors are absent; treat the competitive landscape as unassessed."
        )
    if search_status == CompetitorSearchStatus.SUCCEEDED:
        return (
            "Insufficient retrieved evidence: searches completed, but no usable "
            "competitor evidence was found. This does not establish that competitors "
            "are absent; treat the competitive landscape as unassessed."
        )
    return (
        "Insufficient retrieved evidence: there is not enough search outcome "
        "information to assess the competitive landscape."
    )


def _analysis_failure_category(exc: Exception) -> str:
    """Return a small safe category without persisting provider messages or payloads."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    if isinstance(exc, ProviderFailure):
        code = exc.error.code.casefold()
        if code == "timeout":
            return "timeout"
        if code in {"invalid_json", "malformed_json"}:
            return "invalid_json"
        if code == "schema_validation":
            return "schema_validation"
        if code == "malformed_response":
            return "malformed_response"
        if code in {
            "incomplete_response",
            "sdk_unavailable",
            "configuration_error",
            "client_initialization_failed",
            "sdk_incompatible",
            "authentication_failed",
            "rate_limited",
            "network_error",
            "provider_error",
        }:
            return "provider_invocation_failure"
        return "provider_invocation_failure"
    return "unexpected_error"


def _supports_keyword(callable_obj: object, keyword: str) -> bool:
    try:
        parameters = inspect.signature(callable_obj).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == keyword or parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _extract_domain(url: str) -> str:
    try:
        hostname = urlsplit(url).hostname or ""
        return hostname.encode("idna").decode("ascii").casefold().removeprefix("www.")
    except Exception:  # noqa: BLE001
        return ""
