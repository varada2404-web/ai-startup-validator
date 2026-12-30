"""Tavily-backed market search execution with deduplication and safe error handling."""

from __future__ import annotations

import re
import threading
import time
from urllib.parse import urlparse

from app.agents.market_analysis.schemas import (
    MarketQueryCategory,
    MarketQueryPlan,
    MarketSearchError,
    MarketSearchHit,
    MarketSearchQueryOutcome,
    MarketSearchReport,
)
from app.providers.llm_budget import remaining_llm_budget
from app.providers.tavily import (
    DEFAULT_TAVILY_TIMEOUT_SECONDS,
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
from app.services.deduplication import canonicalize_url


def _is_valid_http_url(url: str, *, allow_demo_urls: bool = False) -> bool:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme in {"http", "https"} and bool(parsed.netloc):
        return True
    return (
        allow_demo_urls
        and parsed.scheme == "mock"
        and parsed.hostname == "demo.invalid"
        and parsed.path.startswith("/legacy/")
        and parsed.username is None
        and parsed.password is None
        and parsed.port is None
    )


def _extract_domain(url: str) -> str | None:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    host = (parsed.hostname or "").strip().lower()
    if host.startswith("www."):
        host = host[4:]
    return host or None


def _classify_tavily_error(exc: TavilyProviderError) -> tuple[str, str]:
    """Return a safe, secret-free (error_type, message) pair for Tavily failures."""
    if isinstance(exc, TavilyConfigError):
        return ("config_error", "Web search provider configuration is missing or invalid.")
    if isinstance(exc, TavilyAuthError):
        return ("auth_error", "Web search provider authentication failed.")
    if isinstance(exc, TavilyRateLimitError):
        return ("rate_limit", "Web search provider rate limit was exceeded.")
    if isinstance(exc, TavilyTimeoutError):
        return ("timeout", "Web search request timed out.")
    if isinstance(exc, TavilyInvalidResponseError):
        return ("invalid_response", "Web search provider returned an unreadable response.")
    if isinstance(exc, TavilyUnavailableError):
        return ("unavailable", "Web search provider is temporarily unavailable.")
    return ("provider_error", "Web search provider failed to complete the query.")


_CATEGORY_SUPPORT_TERMS: dict[MarketQueryCategory, tuple[str, ...]] = {
    MarketQueryCategory.GLOBAL_MARKET_SIZE: ("global", "worldwide", "global market"),
    MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE: (
        "market size",
        "market value",
        "market revenue",
    ),
    MarketQueryCategory.INDUSTRY_MARKET_SIZE: ("market size", "market value", "market revenue"),
    MarketQueryCategory.MARKET_GROWTH_CAGR: ("cagr", "growth", "grew", "forecast"),
    MarketQueryCategory.CUSTOMER_SEGMENTS: ("customer segment", "customers", "clinics", "buyers"),
    MarketQueryCategory.CUSTOMER_PAIN_POINTS: ("pain point", "challenge", "problem", "bottleneck"),
    MarketQueryCategory.MARKET_DEMAND: ("demand", "adoption", "willingness to pay", "survey"),
    MarketQueryCategory.INDUSTRY_TRENDS: ("trend", "outlook", "regulatory", "shift"),
    MarketQueryCategory.INDUSTRY_OPPORTUNITIES: (
        "opportunity",
        "market gap",
        "underserved",
        "white space",
    ),
    MarketQueryCategory.OFFICIAL_STATISTICS: (
        "official statistics",
        "government data",
        "census",
        "statistics",
    ),
}


def _supports_duplicate_category(item: TavilySearchItem, category: MarketQueryCategory) -> bool:
    """Conservatively allow duplicate-source category enrichment with textual cues."""
    text = f"{item.title or ''} {item.content or ''}".casefold()
    return any(term in text for term in _CATEGORY_SUPPORT_TERMS[category])


def _resolve_provider_name(provider: object) -> str:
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


class MarketSearchExecutor:
    """Executes MarketQueryPlan queries using the shared TavilyProvider."""

    def __init__(
        self,
        tavily_provider: TavilyProvider | None = None,
        *,
        search_timeout_seconds: float | None = None,
    ) -> None:
        self._provider = tavily_provider or TavilyProvider()
        self._search_timeout_override = search_timeout_seconds

    def configured_search_timeout_seconds(self) -> float:
        """Return the provider's configured per-query timeout for deadline budgeting."""
        if self._search_timeout_override is not None:
            return self._search_timeout_override
        timeout_getter = getattr(self._provider, "_get_timeout_seconds", None)
        if callable(timeout_getter):
            return float(timeout_getter())
        return DEFAULT_TAVILY_TIMEOUT_SECONDS

    def execute(
        self,
        plan: MarketQueryPlan,
        *,
        max_results_per_query: int = 3,
        search_depth: str = "basic",
        prior_report: MarketSearchReport | None = None,
        stop_event: threading.Event | None = None,
    ) -> MarketSearchReport:
        """Execute planned queries, isolate errors, and deduplicate URLs deterministically."""
        deduped_by_url: dict[str, MarketSearchHit] = {
            hit.canonical_url: hit.model_copy(deep=True)
            for hit in (prior_report.hits if prior_report else [])
        }
        prior_source_urls = set(deduped_by_url)
        current_round_source_urls: set[str] = set()
        current_round_valid_result_count = 0
        errors: list[MarketSearchError] = [
            error.model_copy(deep=True) for error in (prior_report.errors if prior_report else [])
        ]
        raw_results_count = prior_report.raw_results_count if prior_report else 0
        valid_url_results_count = (
            prior_report.deduplicated_results_count + prior_report.duplicate_results_count
            if prior_report
            else 0
        )
        successful_queries = prior_report.successful_queries if prior_report else 0
        executed_queries = prior_report.total_queries_executed if prior_report else 0
        queries_with_results = prior_report.queries_with_results if prior_report else 0
        queries_without_results = prior_report.queries_without_results if prior_report else 0
        provider_name = _resolve_provider_name(self._provider)
        search_timeout = self.configured_search_timeout_seconds()
        query_outcomes: list[MarketSearchQueryOutcome] = [
            outcome.model_copy(deep=True)
            for outcome in (prior_report.query_outcomes if prior_report else [])
        ] + [
            MarketSearchQueryOutcome(
                query=planned_query.query,
                category=planned_query.category,
                outcome="not_executed",
                search_provider=provider_name,
                timeout_seconds=search_timeout,
            )
            for planned_query in plan.queries
        ]
        target_geographies = plan.market_overview.target_geography

        prior_outcome_count = len(query_outcomes) - len(plan.queries)
        for local_index, planned_query in enumerate(plan.queries):
            query_index = prior_outcome_count + local_index
            if stop_event is not None and stop_event.is_set():
                query_outcomes[query_index].rejection_reasons.append(
                    "cancelled_by_stop_event"
                )
                break
            if prior_report is not None:
                remaining_budget = remaining_llm_budget()
                if (
                    remaining_budget is not None
                    and remaining_budget < self.configured_search_timeout_seconds()
                ):
                    query_outcomes[query_index].rejection_reasons.append(
                        "insufficient_workflow_budget"
                    )
                    break
            executed_queries += 1
            query_started = time.perf_counter()
            try:
                items: list[TavilySearchItem] = self._provider.search(
                    planned_query.query,
                    max_results=max_results_per_query,
                    search_depth=search_depth,
                )
            except (TavilyConfigError, TavilyAuthError) as fatal_exc:
                duration_ms = max(0, round((time.perf_counter() - query_started) * 1000))
                error_type, safe_message = _classify_tavily_error(fatal_exc)
                errors.append(
                    MarketSearchError(
                        query=planned_query.query,
                        category=planned_query.category,
                        error_type=error_type,
                        message=safe_message,
                    )
                )
                query_outcomes[query_index].outcome = "failed"
                query_outcomes[query_index].provider_error_type = error_type
                query_outcomes[query_index].provider_error_message = safe_message
                query_outcomes[query_index].rejection_reasons.append(error_type)
                query_outcomes[query_index].timed_out = error_type == "timeout"
                query_outcomes[query_index].duration_ms = duration_ms
                # Abort remaining queries immediately on missing config or bad credentials.
                break
            except TavilyProviderError as exc:
                duration_ms = max(0, round((time.perf_counter() - query_started) * 1000))
                error_type, safe_message = _classify_tavily_error(exc)
                errors.append(
                    MarketSearchError(
                        query=planned_query.query,
                        category=planned_query.category,
                        error_type=error_type,
                        message=safe_message,
                    )
                )
                query_outcomes[query_index].outcome = "failed"
                query_outcomes[query_index].provider_error_type = error_type
                query_outcomes[query_index].provider_error_message = safe_message
                query_outcomes[query_index].rejection_reasons.append(error_type)
                query_outcomes[query_index].timed_out = error_type == "timeout"
                query_outcomes[query_index].duration_ms = duration_ms
                continue

            duration_ms = max(0, round((time.perf_counter() - query_started) * 1000))
            successful_queries += 1
            if items:
                queries_with_results += 1
                query_outcomes[query_index].outcome = "results"
            else:
                queries_without_results += 1
                query_outcomes[query_index].outcome = "no_results"
            query_outcomes[query_index].result_count = len(items)
            query_outcomes[query_index].duration_ms = duration_ms
            query_useful_count = 0
            query_retained_count = 0
            query_extracted_count = 0
            query_rejected_count = 0
            query_rejection_reasons: list[str] = []
            geography_matched = False
            for item in items:
                raw_results_count += 1
                item_url = (item.url or "").strip()
                canonical_url = canonicalize_url(item_url) if item_url else None
                valid_url = bool(
                    item_url
                    and _is_valid_http_url(
                        item_url,
                        allow_demo_urls=bool(getattr(self._provider, "is_demo_provider", False)),
                    )
                    and canonical_url
                )
                if valid_url:
                    valid_url_results_count += 1
                    current_round_valid_result_count += 1
                    current_round_source_urls.add(canonical_url)
                    query_retained_count += 1
                    is_new_source = canonical_url not in deduped_by_url
                    if is_new_source:
                        query_extracted_count += 1
                    if (item.title or "").strip() or (item.content or "").strip():
                        query_useful_count += 1
                    result_text = f"{item.title or ''} {item.content or ''}"
                    if any(
                        re.search(rf"\b{re.escape(geography)}\b", result_text, re.IGNORECASE)
                        for geography in target_geographies
                        if geography.strip()
                    ):
                        geography_matched = True
                else:
                    query_rejected_count += 1
                    reason = "missing_url" if not item_url else "invalid_url"
                    if reason not in query_rejection_reasons:
                        query_rejection_reasons.append(reason)
                self._merge_item(
                    deduped_by_url,
                    item=item,
                    query=planned_query.query,
                    category=planned_query.category,
                    allow_demo_urls=bool(getattr(self._provider, "is_demo_provider", False)),
                )
            query_outcomes[query_index].potentially_useful_result_count = query_useful_count
            query_outcomes[query_index].results_retained = query_retained_count
            query_outcomes[query_index].sources_extracted = query_extracted_count
            query_outcomes[query_index].sources_rejected = query_rejected_count
            query_outcomes[query_index].rejection_reasons = query_rejection_reasons
            if geography_matched:
                query_outcomes[query_index].geographic_signal = "matched"

        sorted_hits = sorted(
            (
                hit
                for key, hit in deduped_by_url.items()
                if prior_report is None
                or key not in {old.canonical_url for old in prior_report.hits}
            ),
            key=lambda hit: (
                -(hit.relevance_score if hit.relevance_score is not None else -1.0),
                -len(hit.matched_categories),
                hit.canonical_url,
            ),
        )
        if prior_report is None:
            ordered_hits = sorted_hits
        else:
            # Keep original source ordering stable so evidence source IDs remain stable.
            ordered_hits = [deduped_by_url[hit.canonical_url] for hit in prior_report.hits]
            ordered_hits.extend(sorted_hits)

        retrieved_categories = sorted(
            {category for hit in ordered_hits for category in hit.matched_categories},
            key=lambda category: category.value,
        )
        retrieved_category_set = set(retrieved_categories)
        planned_categories = {query.category for query in plan.queries}
        if prior_report is not None:
            planned_categories.update(prior_report.retrieved_categories)
            planned_categories.update(prior_report.missing_categories)
        missing_categories = [
            category
            for category in MarketQueryCategory
            if category in planned_categories and category not in retrieved_category_set
        ]
        duplicate_results_count = max(0, valid_url_results_count - len(ordered_hits))

        return MarketSearchReport(
            total_queries_planned=(prior_report.total_queries_planned if prior_report else 0)
            + len(plan.queries),
            total_queries_executed=executed_queries,
            successful_queries=successful_queries,
            failed_queries=len(errors),
            raw_results_count=raw_results_count,
            deduplicated_results_count=len(ordered_hits),
            latest_round_raw_results_count=raw_results_count
            - (prior_report.raw_results_count if prior_report else 0),
            latest_round_unique_sources_count=len(current_round_source_urls),
            latest_round_new_sources_count=len(current_round_source_urls - prior_source_urls),
            latest_round_duplicate_results_count=max(
                0,
                current_round_valid_result_count
                - len(current_round_source_urls - prior_source_urls),
            ),
            queries_with_results=queries_with_results,
            queries_without_results=queries_without_results,
            duplicate_results_count=duplicate_results_count,
            duplicate_result_ratio=(
                duplicate_results_count / valid_url_results_count
                if valid_url_results_count
                else 0.0
            ),
            retrieved_categories=retrieved_categories,
            missing_categories=missing_categories,
            query_outcomes=query_outcomes,
            hits=ordered_hits,
            errors=errors,
        )

    @staticmethod
    def _merge_item(
        deduped: dict[str, MarketSearchHit],
        *,
        item: TavilySearchItem,
        query: str,
        category: MarketQueryCategory,
        allow_demo_urls: bool = False,
    ) -> None:
        url = (item.url or "").strip()
        if not url or not _is_valid_http_url(url, allow_demo_urls=allow_demo_urls):
            return

        canonical = canonicalize_url(url)
        if not canonical:
            return

        domain = item.domain or _extract_domain(url)
        existing = deduped.get(canonical)
        if existing is None:
            content = (item.content or "").strip()
            deduped[canonical] = MarketSearchHit(
                title=(item.title or "").strip(),
                url=url,
                canonical_url=canonical,
                content=content,
                content_snippets=[content] if content else [],
                domain=domain,
                published_date=item.published_date,
                relevance_score=item.relevance_score,
                matched_queries=[query],
                matched_categories=[category],
            )
            return

        if query not in existing.matched_queries:
            existing.matched_queries.append(query)
        if (
            category not in existing.matched_categories
            and _supports_duplicate_category(item, category)
        ):
            existing.matched_categories.append(category)

        # Older serialized hits have no content_snippets field (or deserialize it
        # to the default empty list). Seed from their legacy primary content before
        # appending newly retrieved snippets.
        distinct_snippets: list[str] = []
        for snippet in (*existing.content_snippets, existing.content, item.content or ""):
            cleaned_snippet = snippet.strip()
            if cleaned_snippet and cleaned_snippet not in distinct_snippets:
                distinct_snippets.append(cleaned_snippet)
        existing.content_snippets = distinct_snippets

        if not existing.title and item.title:
            existing.title = item.title.strip()
        if distinct_snippets:
            existing.content = max(distinct_snippets, key=len)
        if not existing.published_date and item.published_date:
            existing.published_date = item.published_date
        if item.relevance_score is not None and (
            existing.relevance_score is None or item.relevance_score > existing.relevance_score
        ):
            existing.relevance_score = item.relevance_score
