"""Market identification and targeted research query planning for Agent 2."""

from __future__ import annotations

import re
import threading

from app.agents.market_analysis.schemas import (
    MarketAnalysisRequest,
    MarketIdentificationLLMOutput,
    MarketOverview,
    MarketQueryCategory,
    MarketQueryPlan,
    MarketSearchQuery,
    PlannedQueriesLLMOutput,
)
from app.providers.gemini import GeminiProviderError
from app.providers.groq import GroqProviderError
from app.providers.llm_router import (
    LLMExecutionMetadata,
    LLMFallbackService,
    LLMRouterError,
)

_MARKET_IDENTIFICATION_SYSTEM_PROMPT = """\
You are a senior startup market research analyst.
Given a startup idea and target geography, classify its market context cleanly.

Rules:
1. Return ONLY valid JSON matching the requested schema.
2. Identify the primary industry, sub-industry, business model, target geographies,
   and initial target customer segments.
3. Always include the user's primary target_geography as the first item in target_geography.
4. Respect any explicit user hints (industry_hint, business_model_hint, target_customer)
   when present.
5. Do NOT invent market size numbers, growth rates, URLs, or statistics.
"""

_QUERY_PLANNER_SYSTEM_PROMPT = """\
You are a market research strategist planning web search queries for startup due diligence.
Generate concise, high-signal, non-repetitive search queries to find primary and secondary
market research evidence.

Rules:
1. Return ONLY valid JSON matching the requested schema.
2. Cover these distinct research categories as thoroughly as possible within the query limit:
   - global_market_size
   - target_country_market_size
   - industry_market_size
   - market_growth_cagr
   - customer_segments
   - customer_pain_points
   - market_demand
   - industry_trends
   - industry_opportunities
   - official_statistics
3. Queries must be practical search engine queries (6-16 words), specific to the startup's
   industry, sub-industry, customer segments, and target geography.
4. Do NOT fabricate statistics, URLs, or publisher claims inside queries.
5. Avoid duplicate or near-duplicate queries.
"""

_SOFTWARE_PRICING_CUE_RE = re.compile(
    r"\b(?:saas|software(?:\s+as\s+a\s+service)?|cloud\s+software|"
    r"software\s+platform|software\s+subscription)\b",
    re.IGNORECASE,
)
_NON_SOFTWARE_MODEL_RE = re.compile(
    r"\b(?:marketplace|consulting|agency|hardware|manufacturing|retail|"
    r"transaction[- ]fee|commission[- ]based)\b",
    re.IGNORECASE,
)


def _uses_software_pricing(overview: MarketOverview) -> bool:
    """Only prioritize subscription pricing when the product/business is software-based."""
    if _NON_SOFTWARE_MODEL_RE.search(
        overview.business_model
    ) and not _SOFTWARE_PRICING_CUE_RE.search(overview.business_model):
        return False
    context = " ".join(
        (overview.business_model, overview.industry, overview.sub_industry)
    )
    return bool(_SOFTWARE_PRICING_CUE_RE.search(context))


_MAX_MARKET_SEARCH_QUERY_CHARS = 300


def _condense_search_phrase(value: str, *, max_chars: int) -> str:
    """Shorten a long free-form description to a concise search phrase at word boundaries."""
    cleaned = re.sub(r"\s+", " ", (value or "").strip()).strip(" ,;:-")
    if len(cleaned) <= max_chars:
        return cleaned
    # Prefer the first clause if it is already informative (>= 20 chars).
    first_clause = re.split(r"[.;!?]", cleaned, maxsplit=1)[0].strip(" ,;:-")
    if 20 <= len(first_clause) <= max_chars:
        return first_clause
    sliced = cleaned[:max_chars]
    if " " in sliced:
        word_safe = sliced.rsplit(" ", 1)[0].strip(" ,;:-")
        if word_safe:
            return word_safe
    return sliced.strip(" ,;:-")


def _fit_search_query(
    *parts: str,
    max_length: int = _MAX_MARKET_SEARCH_QUERY_CHARS,
) -> str:
    """Join query parts and guarantee total length <= max_length while preserving search intent."""
    cleaned_parts = [re.sub(r"\s+", " ", p.strip()) for p in parts if p and p.strip()]
    if not cleaned_parts:
        return ""
    joined = " ".join(cleaned_parts)
    if len(joined) <= max_length:
        return joined

    # Shrink the longest descriptive parts first so fixed intent keywords and geography survive.
    working = list(cleaned_parts)
    while len(" ".join(working)) > max_length:
        overflow = len(" ".join(working)) - max_length
        longest_idx = max(range(len(working)), key=lambda i: len(working[i]))
        longest = working[longest_idx]
        if len(longest) <= 12:
            break
        target_len = max(12, len(longest) - overflow)
        shrunk = _condense_search_phrase(longest, max_chars=target_len)
        if len(shrunk) >= len(longest):
            shrunk = longest[:target_len].strip()
        working[longest_idx] = shrunk

    result = re.sub(r"\s+", " ", " ".join(p for p in working if p)).strip()
    if len(result) <= max_length:
        return result
    return _condense_search_phrase(result, max_chars=max_length)[:max_length].strip()


def _build_software_pricing_query(
    request: MarketAnalysisRequest,
    overview: MarketOverview,
    geography: str,
) -> MarketSearchQuery:
    customer = request.target_customer or (
        overview.target_customer_segments[0]
        if overview.target_customer_segments
        else "target businesses"
    )
    pricing_terms = (
        "SaaS subscription pricing tiers monthly annual vendor pricing existing software "
        "spend annual expenditure per business ARPA ARPU willingness-to-pay budget survey benchmark"
    )
    geo_term = _condense_search_phrase(geography, max_chars=45)
    industry_term = _condense_search_phrase(overview.industry, max_chars=35)
    focus_term = _condense_search_phrase(overview.sub_industry, max_chars=35)
    customer_term = _condense_search_phrase(customer, max_chars=45)
    query = _fit_search_query(geo_term, industry_term, focus_term, customer_term, pricing_terms)
    return MarketSearchQuery(
        query=query,
        category=MarketQueryCategory.MARKET_DEMAND,
        rationale=(
            "Retrieve industry and geography-specific software pricing, annual spend, "
            "ARPA/ARPU, and independently reported willingness-to-pay or budget benchmarks."
        ),
        geography_scope=geography,
    )


def _ensure_software_pricing_query(
    selected: list[MarketSearchQuery],
    pricing_query: MarketSearchQuery,
    *,
    max_queries: int,
    previous_queries: list[str] | None = None,
) -> list[MarketSearchQuery]:
    """Use a bounded market-demand slot for targeted pricing coverage."""
    if max_queries <= 0 or _is_near_duplicate_query(
        pricing_query.query, previous_queries or []
    ):
        return selected
    demand_index = next(
        (index for index, query in enumerate(selected)
         if query.category == MarketQueryCategory.MARKET_DEMAND),
        None,
    )
    if demand_index is not None:
        selected[demand_index] = pricing_query
    elif len(selected) < max_queries:
        selected.append(pricing_query)
    elif selected:
        # Pricing is a priority for software businesses, but never expands the cap.
        selected[-1] = pricing_query
    return selected

_KEYWORD_INDUSTRY_MAP: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        (
            "clinic",
            "hospital",
            "patient",
            "telehealth",
            "health",
            "medical",
            "diagnostic",
            "pharma",
        ),
        "Healthcare",
        "Digital Health & Clinical Operations",
    ),
    (
        ("invoice", "payment", "lending", "credit", "gst", "accounting", "tax", "fintech", "bank"),
        "Financial Services",
        "FinTech & Financial Software",
    ),
    (
        ("student", "tutor", "school", "university", "course", "learning", "edtech", "exam"),
        "Education",
        "EdTech & Learning Platforms",
    ),
    (
        ("freight", "fleet", "warehouse", "delivery", "supply chain", "logistics", "shipping"),
        "Logistics & Supply Chain",
        "Logistics Technology",
    ),
    (
        ("kirana", "retail", "store", "ecommerce", "e-commerce", "merchant", "shop", "inventory"),
        "Retail & Commerce",
        "Retail Tech & Commerce Enablement",
    ),
    (
        ("farm", "crop", "agri", "agriculture", "farmer", "mandi", "livestock"),
        "Agriculture",
        "AgriTech",
    ),
    (
        ("solar", "ev", "battery", "climate", "carbon", "energy", "grid", "renewable"),
        "Energy & Climate",
        "CleanTech & Energy Software",
    ),
    (
        ("hiring", "recruit", "payroll", "employee", "hr", "workforce", "talent"),
        "Enterprise Software",
        "HR Tech & Workforce Management",
    ),
    (
        ("legal", "contract", "compliance", "audit", "law", "regulatory"),
        "Legal & Compliance",
        "LegalTech & RegTech",
    ),
)

_STOPWORDS = {
    "a",
    "an",
    "and",
    "app",
    "are",
    "as",
    "at",
    "be",
    "build",
    "building",
    "by",
    "can",
    "create",
    "for",
    "from",
    "help",
    "helps",
    "idea",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "platform",
    "product",
    "service",
    "software",
    "solution",
    "startup",
    "system",
    "that",
    "the",
    "their",
    "this",
    "to",
    "tool",
    "using",
    "we",
    "with",
}


def _normalize_query_key(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip().casefold())


def _is_near_duplicate_query(candidate: str, previous_queries: list[str]) -> bool:
    candidate_words = set(re.findall(r"[a-z0-9]+", candidate.casefold()))
    if not candidate_words:
        return True
    for previous in previous_queries:
        previous_words = set(re.findall(r"[a-z0-9]+", previous.casefold()))
        union = candidate_words | previous_words
        if _normalize_query_key(candidate) == _normalize_query_key(previous):
            return True
        if union and len(candidate_words & previous_words) / len(union) >= 0.8:
            return True
    return False


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _extract_topic_phrase(idea: str, max_words: int = 5) -> str:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/]*", idea)
    filtered = [w for w in words if w.casefold() not in _STOPWORDS and len(w) > 2]
    if not filtered:
        return "startup software market"
    return " ".join(filtered[:max_words])


def _heuristic_identify_market(request: MarketAnalysisRequest) -> MarketOverview:
    """Deterministic fallback market identification when LLM classification is unavailable."""
    lowered = request.idea.casefold()
    industry = request.industry_hint or "Technology & Software"
    sub_industry = request.industry_hint or _extract_topic_phrase(request.idea, max_words=4)

    if not request.industry_hint:
        for keywords, matched_industry, matched_sub in _KEYWORD_INDUSTRY_MAP:
            if any(kw in lowered for kw in keywords):
                industry = matched_industry
                sub_industry = matched_sub
                break

    if request.business_model_hint:
        business_model = request.business_model_hint
    elif "marketplace" in lowered:
        business_model = "Marketplace"
    elif any(term in lowered for term in ("b2b", "sme", "smb", "enterprise", "clinic", "merchant")):
        business_model = "B2B SaaS"
    elif any(term in lowered for term in ("consumer", "d2c", "b2c", "personal", "household")):
        business_model = "B2C Subscription / Digital Service"
    else:
        business_model = "Software / Digital Platform"

    segments: list[str] = []
    if request.target_customer:
        segments.append(request.target_customer)
    elif any(term in lowered for term in ("smb", "sme", "small business", "msme")):
        segments.append("Small and Medium Businesses (SMBs)")
    elif "enterprise" in lowered:
        segments.append("Mid-market and Enterprise Teams")
    elif "clinic" in lowered or "hospital" in lowered:
        segments.append("Independent Clinics and Healthcare Providers")
    else:
        segments.append(f"{sub_industry} buyers in {request.target_geography}")

    geographies = _dedupe_preserve_order([request.target_geography, "Global"])
    return MarketOverview(
        industry=industry,
        sub_industry=sub_industry,
        business_model=business_model,
        target_geography=geographies,
        target_customer_segments=segments,
    )


def _build_deterministic_queries(
    request: MarketAnalysisRequest,
    overview: MarketOverview,
) -> list[MarketSearchQuery]:
    """Build focused, deterministic fallback queries covering all 10 research angles."""
    geo = request.target_geography
    focus = overview.sub_industry
    industry = overview.industry
    default_customer = (
        overview.target_customer_segments[0]
        if overview.target_customer_segments
        else "customers"
    )
    primary_customer = request.target_customer or default_customer
    is_global_target = geo.casefold() in {"global", "worldwide", "international"}
    country_scope = "Global" if is_global_target else geo

    # Condense long free-form descriptions for search queries without mutating request values.
    geo_term = _condense_search_phrase(country_scope, max_chars=70)
    focus_term = _condense_search_phrase(focus, max_chars=60)
    industry_term = _condense_search_phrase(industry, max_chars=60)
    customer_term = _condense_search_phrase(primary_customer, max_chars=80)

    templates: list[MarketSearchQuery] = [
        MarketSearchQuery(
            query=_fit_search_query("global", focus_term, "market size report valuation"),
            category=MarketQueryCategory.GLOBAL_MARKET_SIZE,
            rationale="Establish global market size baseline for top-down TAM context.",
            geography_scope="Global",
        ),
        MarketSearchQuery(
            query=_fit_search_query(geo_term, focus_term, "market size revenue report"),
            category=MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE,
            rationale=f"Find target-geography ({country_scope}) market size figures.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=_fit_search_query(geo_term, industry_term, "software market size spending"),
            category=MarketQueryCategory.INDUSTRY_MARKET_SIZE,
            rationale="Capture broader industry spending context around the sub-industry.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=_fit_search_query(focus_term, "market CAGR growth rate forecast", geo_term),
            category=MarketQueryCategory.MARKET_GROWTH_CAGR,
            rationale="Retrieve published historical growth and forecast CAGR figures.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=_fit_search_query("number of", customer_term, "in", geo_term, "statistics"),
            category=MarketQueryCategory.CUSTOMER_SEGMENTS,
            rationale="Gather customer population counts for bottom-up market sizing.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=_fit_search_query(
                customer_term, "challenges pain points", focus_term, geo_term
            ),
            category=MarketQueryCategory.CUSTOMER_PAIN_POINTS,
            rationale="Identify documented customer pain points and workflow bottlenecks.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=_fit_search_query(
                focus_term, "adoption demand survey", customer_term, geo_term
            ),
            category=MarketQueryCategory.MARKET_DEMAND,
            rationale="Surface adoption rates, willingness to pay, and demand signals.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=_fit_search_query(
                industry_term, focus_term, "industry trends outlook", geo_term
            ),
            category=MarketQueryCategory.INDUSTRY_TRENDS,
            rationale="Capture major structural, technology, and regulatory trends.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=_fit_search_query("underserved gaps opportunities", focus_term, geo_term),
            category=MarketQueryCategory.INDUSTRY_OPPORTUNITIES,
            rationale="Identify whitespace segments and geographic expansion opportunities.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=_fit_search_query(
                geo_term, "government official statistics", industry_term, customer_term
            ),
            category=MarketQueryCategory.OFFICIAL_STATISTICS,
            rationale="Locate official government or institutional baseline statistics.",
            geography_scope=country_scope,
        ),
    ]
    if _uses_software_pricing(overview):
        demand_index = next(
            index for index, query in enumerate(templates)
            if query.category == MarketQueryCategory.MARKET_DEMAND
        )
        templates.pop(demand_index)
        templates.insert(
            min(2, len(templates)),
            _build_software_pricing_query(request, overview, country_scope),
        )
    return templates


class MarketQueryPlanner:
    """Identifies market context and plans targeted web search queries for Agent 2."""

    def __init__(self, llm_service: LLMFallbackService | None = None) -> None:
        self._llm_service = llm_service
        self._attempt_details_local = threading.local()

    def _thread_attempt_details(self) -> dict[str, list[dict[str, object]]]:
        store = getattr(self._attempt_details_local, "details", None)
        if not isinstance(store, dict):
            store = {}
            self._attempt_details_local.details = store
        return store

    def reset_attempt_details(self) -> None:
        """Clear per-thread provider attempt details before starting a new evaluation."""
        self._attempt_details_local.details = {}

    @property
    def last_attempt_details(self) -> dict[str, list[dict[str, object]]]:
        """Return safe per-operation provider attempt details from the current thread's run."""
        return {
            op: [dict(item) for item in items]
            for op, items in self._thread_attempt_details().items()
        }

    def _record_operation_attempts(
        self,
        operation: str,
        items: object,
    ) -> None:
        if isinstance(items, (list, tuple)):
            recorded: list[dict[str, object]] = []
            for item in items:
                if isinstance(item, dict):
                    entry = dict(item)
                    if not entry.get("operation"):
                        entry["operation"] = operation
                    recorded.append(entry)
            self._thread_attempt_details()[operation] = recorded

    def identify_market(
        self,
        request: MarketAnalysisRequest,
    ) -> tuple[MarketOverview, LLMExecutionMetadata | None, list[str]]:
        """Classify industry, sub-industry, business model, geography, and customer segments."""
        limitations: list[str] = []
        if self._llm_service is None:
            limitations.append(
                "Market identification used deterministic heuristics because no LLM service "
                "was configured."
            )
            return _heuristic_identify_market(request), None, limitations

        prompt = (
            f"Startup idea: {request.idea}\n"
            f"Primary target geography: {request.target_geography}\n"
            f"Target customer hint: {request.target_customer or 'Not provided'}\n"
            f"Industry hint: {request.industry_hint or 'Not provided'}\n"
            f"Business model hint: {request.business_model_hint or 'Not provided'}\n"
            "Identify the industry, sub_industry, business_model, target_geography list, "
            "and target_customer_segments."
        )

        try:
            gen_kwargs: dict[str, object] = {
                "prompt": prompt,
                "system_instruction": _MARKET_IDENTIFICATION_SYSTEM_PROMPT,
                "response_schema": MarketIdentificationLLMOutput,
                "temperature": 0.1,
            }
            if isinstance(self._llm_service, LLMFallbackService):
                gen_kwargs["operation"] = "market_identification"
            result = self._llm_service.generate_structured(**gen_kwargs)
            self._record_operation_attempts(
                "market_identification", result.metadata.attempt_details
            )
            data = result.data
            geographies = _dedupe_preserve_order(
                [request.target_geography, *data.target_geography]
            )
            segments = _dedupe_preserve_order(
                ([request.target_customer] if request.target_customer else [])
                + data.target_customer_segments
            )
            overview = MarketOverview(
                industry=request.industry_hint or data.industry,
                sub_industry=data.sub_industry,
                business_model=request.business_model_hint or data.business_model,
                target_geography=geographies,
                target_customer_segments=segments,
            )
            return overview, result.metadata, limitations
        except (LLMRouterError, GeminiProviderError, GroqProviderError) as exc:
            self._record_operation_attempts(
                "market_identification", getattr(exc, "attempt_details", None)
            )
            limitations.append(
                "LLM market identification failed; fell back to deterministic market "
                "classification."
            )
            return _heuristic_identify_market(request), None, limitations

    def plan_queries(
        self,
        request: MarketAnalysisRequest,
        market_overview: MarketOverview,
    ) -> tuple[MarketQueryPlan, LLMExecutionMetadata | None, list[str]]:
        """Generate deduplicated, multi-angle market research queries."""
        limitations: list[str] = []
        deterministic_queries = _build_deterministic_queries(request, market_overview)
        llm_metadata: LLMExecutionMetadata | None = None
        selected: list[MarketSearchQuery] = []
        seen_keys: set[str] = set()
        covered_categories: set[MarketQueryCategory] = set()

        if self._llm_service is not None:
            prompt = (
                f"Startup idea: {request.idea}\n"
                f"Industry: {market_overview.industry}\n"
                f"Sub-industry: {market_overview.sub_industry}\n"
                f"Business model: {market_overview.business_model}\n"
                f"Primary target geography: {request.target_geography}\n"
                f"Target geographies: {', '.join(market_overview.target_geography)}\n"
                f"Target customer segments: "
                f"{', '.join(market_overview.target_customer_segments) or 'Not specified'}\n"
                f"Generate up to {request.max_queries} focused, distinct search queries covering "
                "global market size, target-country market size, industry market size, "
                "growth/CAGR, customer segments, pain points, market demand, industry trends, "
                "industry opportunities, and official/government statistics. For SaaS or "
                "software businesses, make the market-demand query specific to industry pricing "
                "tiers, monthly/annual subscription benchmarks, annual software spend per buyer, "
                "ARPA/ARPU, and independently sourced willingness-to-pay or budget surveys. "
                "Do not treat a vendor's listed price as willingness-to-pay evidence."
            )
            try:
                plan_kwargs: dict[str, object] = {
                    "prompt": prompt,
                    "system_instruction": _QUERY_PLANNER_SYSTEM_PROMPT,
                    "response_schema": PlannedQueriesLLMOutput,
                    "temperature": 0.2,
                }
                if isinstance(self._llm_service, LLMFallbackService):
                    plan_kwargs["allow_repair"] = True
                    plan_kwargs["operation"] = "query_planning"
                result = self._llm_service.generate_structured(**plan_kwargs)
                self._record_operation_attempts(
                    "query_planning", result.metadata.attempt_details
                )
                llm_metadata = result.metadata
                for draft in result.data.queries:
                    key = _normalize_query_key(draft.query)
                    if not key or key in seen_keys:
                        continue
                    seen_keys.add(key)
                    covered_categories.add(draft.category)
                    selected.append(
                        MarketSearchQuery(
                            query=_fit_search_query(draft.query),
                            category=draft.category,
                            rationale=draft.rationale,
                            geography_scope=draft.geography_scope,
                        )
                    )
                    if len(selected) >= request.max_queries:
                        break
            except (LLMRouterError, GeminiProviderError, GroqProviderError) as exc:
                self._record_operation_attempts(
                    "query_planning", getattr(exc, "attempt_details", None)
                )
                limitations.append(
                    "LLM query planning failed; used deterministic market research query templates."
                )
        else:
            limitations.append(
                "Query planning used deterministic templates because no LLM service was configured."
            )

        # Ensure essential categories are covered without exceeding max_queries.
        for fallback_query in deterministic_queries:
            if len(selected) >= request.max_queries:
                break
            if fallback_query.category in covered_categories:
                continue
            key = _normalize_query_key(fallback_query.query)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            covered_categories.add(fallback_query.category)
            selected.append(fallback_query)

        # If still below minimum coverage because LLM returned duplicates, fill remaining slots.
        if not selected:
            selected = deterministic_queries[: request.max_queries]

        if _uses_software_pricing(market_overview):
            pricing_query = next(
                query for query in deterministic_queries
                if query.category == MarketQueryCategory.MARKET_DEMAND
            )
            selected = _ensure_software_pricing_query(
                selected,
                pricing_query,
                max_queries=request.max_queries,
            )

        return (
            MarketQueryPlan(market_overview=market_overview, queries=selected),
            llm_metadata,
            limitations,
        )

    def plan_recovery_queries(
        self,
        request: MarketAnalysisRequest,
        market_overview: MarketOverview,
        categories: list[MarketQueryCategory],
        previous_queries: list[str],
        *,
        max_queries: int,
    ) -> tuple[list[MarketSearchQuery], LLMExecutionMetadata | None, list[str]]:
        """Plan a single bounded retrieval-informed recovery round."""
        if max_queries <= 0 or not categories:
            return [], None, []

        limitations: list[str] = []
        selected: list[MarketSearchQuery] = []
        seen_categories: set[MarketQueryCategory] = set()
        llm_metadata: LLMExecutionMetadata | None = None
        if self._llm_service is not None:
            prompt = (
                f"Startup idea: {request.idea}\n"
                f"Industry: {market_overview.industry}\n"
                f"Sub-industry: {market_overview.sub_industry}\n"
                f"Business model: {market_overview.business_model}\n"
                "Target customer: "
                f"{request.target_customer or ', '.join(market_overview.target_customer_segments)}"
                "\n"
                f"Target geography: {request.target_geography}\n"
                "Research categories needing more sources: "
                f"{', '.join(c.value for c in categories)}\n"
                f"Queries already executed (do not repeat or paraphrase): {previous_queries}\n"
                f"Generate at most {max_queries} targeted alternative queries. "
                "Include specific problem, "
                "buyer terminology, industry terms, and the requested geography where relevant. "
                "Return queries only for the listed categories."
            )
            try:
                rec_kwargs: dict[str, object] = {
                    "prompt": prompt,
                    "system_instruction": _QUERY_PLANNER_SYSTEM_PROMPT,
                    "response_schema": PlannedQueriesLLMOutput,
                    "temperature": 0.2,
                }
                if isinstance(self._llm_service, LLMFallbackService):
                    rec_kwargs["allow_repair"] = True
                    rec_kwargs["operation"] = "query_recovery"
                result = self._llm_service.generate_structured(**rec_kwargs)
                self._record_operation_attempts(
                    "query_recovery", result.metadata.attempt_details
                )
                llm_metadata = result.metadata
                for draft in result.data.queries:
                    if draft.category not in categories or draft.category in seen_categories:
                        continue
                    if _is_near_duplicate_query(
                        draft.query,
                        previous_queries + [query.query for query in selected],
                    ):
                        continue
                    selected.append(
                        MarketSearchQuery(
                            query=_fit_search_query(draft.query),
                            category=draft.category,
                            rationale=draft.rationale,
                            geography_scope=draft.geography_scope,
                        )
                    )
                    seen_categories.add(draft.category)
                    if len(selected) >= max_queries:
                        break
            except (LLMRouterError, GeminiProviderError, GroqProviderError) as exc:
                self._record_operation_attempts(
                    "query_recovery", getattr(exc, "attempt_details", None)
                )
                limitations.append(
                    "LLM recovery query planning failed; used deterministic targeted alternatives."
                )
        else:
            limitations.append(
                "Recovery query planning used deterministic targeted alternatives because no "
                "LLM service was configured."
            )

        geo = request.target_geography
        focus = market_overview.sub_industry
        customer = request.target_customer or (
            market_overview.target_customer_segments[0]
            if market_overview.target_customer_segments
            else "target customers"
        )
        geo_term = _condense_search_phrase(geo, max_chars=65)
        focus_term = _condense_search_phrase(focus, max_chars=55)
        industry_term = _condense_search_phrase(market_overview.industry, max_chars=55)
        customer_term = _condense_search_phrase(customer, max_chars=70)
        idea_terms = _condense_search_phrase(
            _extract_topic_phrase(request.idea, max_words=9), max_chars=60
        )
        deterministic_templates = {
            MarketQueryCategory.GLOBAL_MARKET_SIZE: (
                _fit_search_query(
                    "global", focus_term, customer_term, "market revenue estimate", idea_terms
                ),
                "Global",
            ),
            MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE: (
                _fit_search_query(
                    geo_term, customer_term, focus_term, "market value industry report"
                ),
                geo,
            ),
            MarketQueryCategory.INDUSTRY_MARKET_SIZE: (
                _fit_search_query(
                    geo_term, industry_term, idea_terms, "annual spending data"
                ),
                geo,
            ),
            MarketQueryCategory.MARKET_GROWTH_CAGR: (
                _fit_search_query(
                    geo_term, focus_term, customer_term, "adoption forecast growth outlook"
                ),
                geo,
            ),
            MarketQueryCategory.CUSTOMER_SEGMENTS: (
                _fit_search_query(
                    geo_term, "number of", customer_term, "industry census statistics", idea_terms
                ),
                geo,
            ),
            MarketQueryCategory.CUSTOMER_PAIN_POINTS: (
                _fit_search_query(
                    geo_term, customer_term, idea_terms, "workflow costs challenges survey"
                ),
                geo,
            ),
            MarketQueryCategory.MARKET_DEMAND: (
                (
                    _build_software_pricing_query(request, market_overview, geo).query
                    if _uses_software_pricing(market_overview)
                    else _fit_search_query(
                        geo_term, customer_term, focus_term, "adoption demand willingness to pay"
                    )
                ),
                geo,
            ),
            MarketQueryCategory.INDUSTRY_TRENDS: (
                _fit_search_query(
                    geo_term, industry_term, idea_terms, "technology trends outlook"
                ),
                geo,
            ),
            MarketQueryCategory.INDUSTRY_OPPORTUNITIES: (
                _fit_search_query(
                    geo_term, customer_term, focus_term, "underserved market segments opportunities"
                ),
                geo,
            ),
            MarketQueryCategory.OFFICIAL_STATISTICS: (
                _fit_search_query(
                    geo_term, "official statistics", customer_term, industry_term, idea_terms
                ),
                geo,
            ),
        }
        for category in categories:
            if len(selected) >= max_queries:
                break
            if category in seen_categories:
                continue
            query_text, geography_scope = deterministic_templates[category]
            if _is_near_duplicate_query(query_text, previous_queries + [q.query for q in selected]):
                continue
            selected.append(
                MarketSearchQuery(
                    query=query_text,
                    category=category,
                    rationale=(
                        "Targeted recovery query adds startup, customer, and geography terms "
                        "to address a research dimension with weak source coverage."
                    ),
                    geography_scope=geography_scope,
                )
            )
            seen_categories.add(category)

        if (
            MarketQueryCategory.MARKET_DEMAND in categories
            and _uses_software_pricing(market_overview)
        ):
            pricing_query = _build_software_pricing_query(request, market_overview, geo)
            selected = _ensure_software_pricing_query(
                selected,
                pricing_query,
                max_queries=max_queries,
                previous_queries=previous_queries,
            )

        return selected, llm_metadata, limitations
