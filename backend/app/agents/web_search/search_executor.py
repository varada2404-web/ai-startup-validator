"""Tavily Search Executor for Agent 1 with optional bounded concurrency."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from app.providers.tavily import (
    DEFAULT_TAVILY_MAX_RESULTS,
    TavilyAuthError,
    TavilyConfigError,
    TavilyInvalidResponseError,
    TavilyProvider,
    TavilyProviderError,
    TavilyRateLimitError,
    TavilySearchItem,
    TavilyTimeoutError,
    TavilyUnavailableError,
)
from app.schemas.diagnostics import ResearchOperationDiagnostic
from app.schemas.research import (
    ResearchQuery,
    ResearchQueryPlan,
    SearchExecutionReport,
    SearchQueryError,
    SourceRecord,
)

DEFAULT_MIN_CONTENT_LENGTH = 30
DEFAULT_MIN_RELEVANCE_SCORE = 0.15
MIN_CONCURRENT_SEARCHES = 1
MAX_CONCURRENT_SEARCHES = 4
DEFAULT_MAX_CONCURRENT_SEARCHES = 1

_TRACKING_QUERY_PARAMS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "ref_src",
    "yclid",
}

_BOILERPLATE_TITLE_MARKERS = (
    "404 not found",
    "page not found",
    "access denied",
    "403 forbidden",
    "just a moment",
    "attention required",
    "robot or human",
)


def canonicalize_url(url: str) -> str:
    """Return a canonical URL key for deduplication while never mutating the original URL."""
    raw = url.strip()
    parsed = urlsplit(raw)

    scheme = parsed.scheme.lower()
    if scheme == "http":
        scheme = "https"

    host = (parsed.hostname or "").lower().strip()
    if host.startswith("www."):
        host = host[4:]

    port = parsed.port
    if (scheme == "https" and port == 443) or (scheme == "http" and port == 80):
        netloc = host
    elif port is not None:
        netloc = f"{host}:{port}"
    else:
        netloc = host

    path = parsed.path or ""
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    if path == "/":
        path = ""

    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_QUERY_PARAMS
    ]
    filtered_params.sort()
    query = urlencode(filtered_params)

    return urlunsplit((scheme, netloc, path, query, ""))


def _is_valid_source_url(url: str, *, allow_demo_urls: bool = False) -> bool:
    """Accept web URLs, plus the reserved local demo source namespace when enabled."""
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return False
    if parsed.scheme.lower() in {"http", "https"} and bool(parsed.hostname):
        return True
    return (
        allow_demo_urls
        and parsed.scheme.lower() == "mock"
        and parsed.hostname == "demo.invalid"
        and parsed.path.startswith("/legacy/")
        and parsed.username is None
        and parsed.password is None
        and parsed.port is None
    )


def _relevance_rejection_reason(
    item: TavilySearchItem,
    *,
    min_content_length: int,
    min_relevance_score: float | None,
    allow_demo_urls: bool = False,
) -> str | None:
    """Return a structured rejection reason if a result fails filtering, else None."""
    if not item.title or not item.url or not item.content:
        return "missing_required_fields"
    if not _is_valid_source_url(item.url, allow_demo_urls=allow_demo_urls):
        return "invalid_url"
    if len(item.content) < min_content_length:
        return "content_too_short"

    lowered_title = item.title.lower()
    if any(marker in lowered_title for marker in _BOILERPLATE_TITLE_MARKERS):
        return "boilerplate_title"

    if (
        min_relevance_score is not None
        and item.relevance_score is not None
        and item.relevance_score < min_relevance_score
    ):
        return "low_relevance_score"

    return None


def _is_relevant_result(
    item: TavilySearchItem,
    *,
    min_content_length: int,
    min_relevance_score: float | None,
    allow_demo_urls: bool = False,
) -> bool:
    """Filter empty, malformed, boilerplate, or low-relevance search hits."""
    return (
        _relevance_rejection_reason(
            item,
            min_content_length=min_content_length,
            min_relevance_score=min_relevance_score,
            allow_demo_urls=allow_demo_urls,
        )
        is None
    )


def _resolve_search_provider_name(provider: object) -> str:
    inner = getattr(provider, "_provider", provider)
    if bool(getattr(inner, "is_demo_provider", False)):
        return "demo"
    explicit = getattr(inner, "provider_name", None)
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    cls_name = type(inner).__name__.lower()
    if "tavily" in cls_name:
        return "tavily"
    if "mock" in cls_name or "demo" in cls_name:
        return "mock"
    return cls_name or "unknown"


def _resolve_provider_timeout_seconds(provider: object) -> float | None:
    inner = getattr(provider, "_provider", provider)
    getter = getattr(inner, "_get_timeout_seconds", None)
    if callable(getter):
        try:
            value = float(getter())
            return value if value >= 0.0 else None
        except Exception:  # noqa: BLE001
            return None
    return None


def _classify_provider_error(exc: TavilyProviderError) -> tuple[str, str]:
    """Map provider exceptions to safe, secret-free error codes and messages."""
    if isinstance(exc, TavilyRateLimitError):
        return ("rate_limit", "Search provider rate limit exceeded for this query.")
    if isinstance(exc, TavilyTimeoutError):
        return ("timeout", "Search request timed out for this query.")
    if isinstance(exc, TavilyInvalidResponseError):
        return ("invalid_response", "Search provider returned a malformed response.")
    if isinstance(exc, TavilyUnavailableError):
        return ("unavailable", "Search provider was unavailable for this query.")
    return ("provider_error", "Search provider error occurred for this query.")


def _validate_max_concurrent_searches(value: object) -> int:
    """Validate per-run concurrency limit strictly within 1..4, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "max_concurrent_searches must be an integer between "
            f"{MIN_CONCURRENT_SEARCHES} and {MAX_CONCURRENT_SEARCHES}."
        )
    if value < MIN_CONCURRENT_SEARCHES or value > MAX_CONCURRENT_SEARCHES:
        raise ValueError(
            "max_concurrent_searches must be between "
            f"{MIN_CONCURRENT_SEARCHES} and {MAX_CONCURRENT_SEARCHES} (got {value})."
        )
    return value


@dataclass(frozen=True)
class _QuerySearchOutcome:
    """Immutable per-query search outcome collected before deterministic reduction."""

    index: int
    planned_query: ResearchQuery
    raw_items: tuple[TavilySearchItem, ...] = ()
    provider_error: TavilyProviderError | None = None
    fatal_error: BaseException | None = None
    skipped: bool = False
    duration_ms: int | None = None
    retry_count: int = 0


class SearchExecutor:
    """Executes a ResearchQueryPlan through TavilyProvider sequentially or with bounded threads."""

    def __init__(
        self,
        provider: TavilyProvider | None = None,
        *,
        max_results_per_query: int = DEFAULT_TAVILY_MAX_RESULTS,
        search_depth: str | None = None,
        min_content_length: int = DEFAULT_MIN_CONTENT_LENGTH,
        min_relevance_score: float | None = DEFAULT_MIN_RELEVANCE_SCORE,
        max_concurrent_searches: int = DEFAULT_MAX_CONCURRENT_SEARCHES,
    ) -> None:
        self._provider = provider or TavilyProvider()
        self._max_results_per_query = max_results_per_query
        self._search_depth = search_depth
        self._min_content_length = min_content_length
        self._min_relevance_score = min_relevance_score
        self._max_concurrent_searches = _validate_max_concurrent_searches(
            max_concurrent_searches
        )

    @property
    def max_concurrent_searches(self) -> int:
        """Configured per-run concurrency limit for planned search queries (1..4)."""
        return self._max_concurrent_searches

    def _execute_single_query(
        self,
        index: int,
        planned_query: ResearchQuery,
        stop_event: threading.Event,
    ) -> _QuerySearchOutcome:
        """Run one planned query without mutating any shared result collections."""
        if stop_event.is_set():
            return _QuerySearchOutcome(
                index=index,
                planned_query=planned_query,
                skipped=True,
                duration_ms=0,
            )

        started = time.perf_counter()
        try:
            raw_items = self._provider.search(
                planned_query.query,
                max_results=self._max_results_per_query,
                search_depth=self._search_depth,
            )
        except (TavilyConfigError, TavilyAuthError) as exc:
            # Configuration and authentication errors affect all queries; halt queued work.
            stop_event.set()
            return _QuerySearchOutcome(
                index=index,
                planned_query=planned_query,
                fatal_error=exc,
                duration_ms=max(0, round((time.perf_counter() - started) * 1000)),
            )
        except TavilyProviderError as exc:
            return _QuerySearchOutcome(
                index=index,
                planned_query=planned_query,
                provider_error=exc,
                duration_ms=max(0, round((time.perf_counter() - started) * 1000)),
            )
        except BaseException as exc:
            # Unexpected programming errors halt queued work and propagate deterministically.
            stop_event.set()
            return _QuerySearchOutcome(
                index=index,
                planned_query=planned_query,
                fatal_error=exc,
                duration_ms=max(0, round((time.perf_counter() - started) * 1000)),
            )

        return _QuerySearchOutcome(
            index=index,
            planned_query=planned_query,
            raw_items=tuple(raw_items),
            duration_ms=max(0, round((time.perf_counter() - started) * 1000)),
        )

    def _reduce_outcomes(
        self,
        outcomes: list[_QuerySearchOutcome],
    ) -> SearchExecutionReport:
        """Deterministically reduce indexed query outcomes in original plan order."""
        ordered_outcomes = sorted(outcomes, key=lambda outcome: outcome.index)

        for outcome in ordered_outcomes:
            if outcome.fatal_error is not None:
                raise outcome.fatal_error

        total_queries = len(ordered_outcomes)
        successful_queries = 0
        failed_queries = 0
        total_results_retrieved = 0
        errors: list[SearchQueryError] = []
        query_diagnostics: list[ResearchOperationDiagnostic] = []
        deduplicated_sources: dict[str, SourceRecord] = {}
        allow_demo_urls = bool(getattr(self._provider, "is_demo_provider", False))
        provider_name = _resolve_search_provider_name(self._provider)
        timeout_seconds = _resolve_provider_timeout_seconds(self._provider)

        for outcome in ordered_outcomes:
            planned_query = outcome.planned_query
            if outcome.skipped:
                failed_queries += 1
                errors.append(
                    SearchQueryError(
                        query=planned_query.query,
                        category=planned_query.category,
                        error_type="cancelled",
                        message="Search query was cancelled before execution.",
                    )
                )
                query_diagnostics.append(
                    ResearchOperationDiagnostic(
                        query=planned_query.query,
                        research_category=planned_query.category.value,
                        search_provider=provider_name,
                        results_retrieved=0,
                        results_retained=0,
                        sources_extracted=0,
                        sources_rejected=0,
                        rejection_or_failure_reasons=["cancelled_before_execution"],
                        provider_error_type="cancelled",
                        provider_error_message="Search query was cancelled before execution.",
                        timed_out=False,
                        timeout_seconds=timeout_seconds,
                        retry_count=outcome.retry_count,
                        duration_ms=outcome.duration_ms,
                    )
                )
                continue

            if outcome.provider_error is not None:
                failed_queries += 1
                error_type, safe_message = _classify_provider_error(outcome.provider_error)
                errors.append(
                    SearchQueryError(
                        query=planned_query.query,
                        category=planned_query.category,
                        error_type=error_type,
                        message=safe_message,
                    )
                )
                query_diagnostics.append(
                    ResearchOperationDiagnostic(
                        query=planned_query.query,
                        research_category=planned_query.category.value,
                        search_provider=provider_name,
                        results_retrieved=0,
                        results_retained=0,
                        sources_extracted=0,
                        sources_rejected=0,
                        rejection_or_failure_reasons=[error_type],
                        provider_error_type=error_type,
                        provider_error_message=safe_message,
                        timed_out=error_type == "timeout",
                        timeout_seconds=timeout_seconds,
                        retry_count=outcome.retry_count,
                        duration_ms=outcome.duration_ms,
                    )
                )
                continue

            successful_queries += 1
            retrieved_count = len(outcome.raw_items)
            total_results_retrieved += retrieved_count
            retained_count = 0
            extracted_count = 0
            rejected_count = 0
            rejection_reasons: list[str] = []

            for item in outcome.raw_items:
                rejection_reason = _relevance_rejection_reason(
                    item,
                    min_content_length=self._min_content_length,
                    min_relevance_score=self._min_relevance_score,
                    allow_demo_urls=allow_demo_urls,
                )
                if rejection_reason is not None:
                    rejected_count += 1
                    if rejection_reason not in rejection_reasons:
                        rejection_reasons.append(rejection_reason)
                    continue

                retained_count += 1
                canonical_key = canonicalize_url(item.url)
                existing = deduplicated_sources.get(canonical_key)

                if existing is None:
                    extracted_count += 1
                    deduplicated_sources[canonical_key] = SourceRecord(
                        title=item.title,
                        url=item.url,
                        content=item.content,
                        query=planned_query.query,
                        category=planned_query.category,
                        matched_queries=[planned_query.query],
                        matched_categories=[planned_query.category],
                        relevance_score=item.relevance_score,
                        published_date=item.published_date,
                        domain=item.domain,
                    )
                else:
                    # Preserve provenance from additional queries without discarding the source.
                    updated_queries = list(existing.matched_queries)
                    if planned_query.query not in updated_queries:
                        updated_queries.append(planned_query.query)

                    updated_categories = list(existing.matched_categories)
                    if planned_query.category not in updated_categories:
                        updated_categories.append(planned_query.category)

                    best_score = existing.relevance_score
                    if item.relevance_score is not None and (
                        best_score is None or item.relevance_score > best_score
                    ):
                        best_score = item.relevance_score

                    best_content = (
                        item.content
                        if len(item.content) > len(existing.content)
                        else existing.content
                    )
                    best_published_date = existing.published_date or item.published_date

                    deduplicated_sources[canonical_key] = existing.model_copy(
                        update={
                            "matched_queries": updated_queries,
                            "matched_categories": updated_categories,
                            "relevance_score": best_score,
                            "content": best_content,
                            "published_date": best_published_date,
                        }
                    )

            query_diagnostics.append(
                ResearchOperationDiagnostic(
                    query=planned_query.query,
                    research_category=planned_query.category.value,
                    search_provider=provider_name,
                    results_retrieved=retrieved_count,
                    results_retained=retained_count,
                    sources_extracted=extracted_count,
                    sources_rejected=rejected_count,
                    rejection_or_failure_reasons=rejection_reasons,
                    provider_error_type=None,
                    provider_error_message=None,
                    timed_out=False,
                    timeout_seconds=timeout_seconds,
                    retry_count=outcome.retry_count,
                    duration_ms=outcome.duration_ms,
                )
            )

        sources = list(deduplicated_sources.values())
        return SearchExecutionReport(
            total_queries=total_queries,
            successful_queries=successful_queries,
            failed_queries=failed_queries,
            total_results_retrieved=total_results_retrieved,
            unique_sources_count=len(sources),
            sources=sources,
            errors=errors,
            query_diagnostics=query_diagnostics,
        )

    def execute(
        self,
        plan: ResearchQueryPlan,
        *,
        stop_event: threading.Event | None = None,
    ) -> SearchExecutionReport:
        """Execute planned queries with optional per-run bounded concurrency.

        When ``max_concurrent_searches == 1`` (default), queries run strictly
        sequentially. When ``2 <= max_concurrent_searches <= 4``, queries run in
        a per-run ``ThreadPoolExecutor`` bounded to ``max_concurrent_searches``
        workers, all started workers are joined before returning or raising, and
        results are reduced deterministically in original query order.
        """
        # Fail fast if configuration (such as TAVILY_API_KEY) is missing or invalid.
        self._provider.validate_config()

        active_stop_event = stop_event if stop_event is not None else threading.Event()
        if not plan.queries:
            return self._reduce_outcomes([])

        if self._max_concurrent_searches == 1:
            outcomes: list[_QuerySearchOutcome] = []
            for index, planned_query in enumerate(plan.queries):
                outcome = self._execute_single_query(index, planned_query, active_stop_event)
                if outcome.fatal_error is not None:
                    raise outcome.fatal_error
                outcomes.append(outcome)
            return self._reduce_outcomes(outcomes)

        # Per-run bounded executor; context exit always waits/joins all started threads.
        with ThreadPoolExecutor(max_workers=self._max_concurrent_searches) as executor:
            futures = [
                executor.submit(
                    self._execute_single_query,
                    index,
                    planned_query,
                    active_stop_event,
                )
                for index, planned_query in enumerate(plan.queries)
            ]
            outcomes = [future.result() for future in futures]

        return self._reduce_outcomes(outcomes)


def execute_research_plan(
    plan: ResearchQueryPlan,
    provider: TavilyProvider | None = None,
    *,
    max_results_per_query: int = DEFAULT_TAVILY_MAX_RESULTS,
    max_concurrent_searches: int = DEFAULT_MAX_CONCURRENT_SEARCHES,
) -> SearchExecutionReport:
    """Convenience function to execute a ResearchQueryPlan with SearchExecutor."""
    return SearchExecutor(
        provider=provider,
        max_results_per_query=max_results_per_query,
        max_concurrent_searches=max_concurrent_searches,
    ).execute(plan)
