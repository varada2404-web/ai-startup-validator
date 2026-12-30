"""Pydantic v2 schemas for Agent 2 — Market Analysis Agent."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.providers.llm_router import LLMExecutionMetadata, LLMProviderAttemptDetail


class MarketAnalysisStatus(StrEnum):
    """Overall execution status of a Market Analysis Agent run."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class MarketSizingMethod(StrEnum):
    """Deterministic methodology used for a TAM/SAM/SOM estimate."""

    BOTTOM_UP = "bottom_up"
    TOP_DOWN = "top_down"
    UNAVAILABLE = "unavailable"


class EvidenceReliability(StrEnum):
    """Source reliability classification (Tavily retrieval is never marked verified)."""

    OFFICIAL_STATISTICS = "official_statistics"
    INDUSTRY_REPORT = "industry_report"
    SECONDARY_RESEARCH = "secondary_research"
    CUSTOMER_SIGNAL = "customer_signal"
    UNVERIFIED = "unverified"


PublisherTier = Literal["tier_1", "tier_2", "tier_3", "tier_4"]
GeographyOrigin = Literal[
    "explicit_in_fact",
    "inherited_from_page_title",
    "unspecified",
]


class EvidenceType(StrEnum):
    """Distinguishes directly sourced facts from estimates, qualitative signals, and assumptions."""

    PUBLISHED_STATISTIC = "published_statistic"
    INDUSTRY_ESTIMATE = "industry_estimate"
    QUALITATIVE_FINDING = "qualitative_finding"
    CUSTOMER_FEEDBACK = "customer_feedback"
    CALCULATION_ASSUMPTION = "calculation_assumption"


class MarketQueryCategory(StrEnum):
    """Focused market research angles covered by Agent 2."""

    GLOBAL_MARKET_SIZE = "global_market_size"
    TARGET_COUNTRY_MARKET_SIZE = "target_country_market_size"
    INDUSTRY_MARKET_SIZE = "industry_market_size"
    MARKET_GROWTH_CAGR = "market_growth_cagr"
    CUSTOMER_SEGMENTS = "customer_segments"
    CUSTOMER_PAIN_POINTS = "customer_pain_points"
    MARKET_DEMAND = "market_demand"
    INDUSTRY_TRENDS = "industry_trends"
    INDUSTRY_OPPORTUNITIES = "industry_opportunities"
    OFFICIAL_STATISTICS = "official_statistics"


class NumericMetricType(StrEnum):
    """Structured metric categories extracted deterministically from evidence snippets."""

    MARKET_SIZE = "market_size"
    CAGR = "cagr"
    HISTORICAL_GROWTH = "historical_growth"
    CUSTOMER_COUNT = "customer_count"
    SPENDING_OR_ARPU = "spending_or_arpu"
    SUBSCRIPTION_PRICE = "subscription_price"
    WILLINGNESS_TO_PAY = "willingness_to_pay"
    ONE_TIME_LICENSE_FEE = "one_time_license_fee"
    MARKET_SHARE = "market_share"


class ConfidenceLevel(StrEnum):
    """Overall confidence in the market analysis based on evidence depth and coverage."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class MarketSizeExclusionReason(StrEnum):
    """Structured exclusion reason codes for extracted numeric market-size candidates."""

    GEOGRAPHY_UNSPECIFIED = "GEOGRAPHY_UNSPECIFIED"
    GEOGRAPHY_MISMATCH = "GEOGRAPHY_MISMATCH"
    CURRENCY_MISMATCH = "CURRENCY_MISMATCH"
    MARKET_DEFINITION_MISMATCH = "MARKET_DEFINITION_MISMATCH"
    PERIOD_MISMATCH = "PERIOD_MISMATCH"
    SOURCE_UNVERIFIED = "SOURCE_UNVERIFIED"
    MISSING_SOURCE_REFERENCE = "MISSING_SOURCE_REFERENCE"
    INVALID_NUMERIC_VALUE = "INVALID_NUMERIC_VALUE"


class EvidenceClassification(StrEnum):
    """Six-tier interactive evidence classification for Agent 2 market evidence."""

    VERIFIED = "VERIFIED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNVERIFIED = "UNVERIFIED"
    CONFLICTING = "CONFLICTING"
    INFERRED = "INFERRED"
    ASSUMPTION = "ASSUMPTION"


class GeographyMatchStatus(StrEnum):
    """Distinguishes explicit, mismatching, unspecified, broader, and inferred geography."""

    EXPLICIT_MATCH = "explicit_match"
    EXPLICIT_MISMATCH = "explicit_mismatch"
    UNSPECIFIED = "unspecified"
    BROADER_GEOGRAPHY = "broader_geography"
    INFERRED_FROM_CONTEXT = "inferred_from_context"


class TAMBasisType(StrEnum):
    """Explicitly labels how TAM was obtained without conflating assumptions with research."""

    RESEARCH_BACKED_TAM = "research_backed_tam"
    CALCULATED_TAM = "calculated_tam"
    ASSUMPTION_BASED_TAM = "assumption_based_tam"
    TAM_UNAVAILABLE = "tam_unavailable"


class EvidenceClassificationSourceRef(BaseModel):
    """Source citation record surfaced inside an interactive classification explanation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    source_id: str = Field(..., min_length=1, max_length=64)
    canonical_source_id: str | None = Field(default=None, max_length=64)
    title: str | None = Field(default=None, max_length=500)
    url: str | None = Field(default=None, max_length=2048)
    excerpt: str | None = Field(default=None, max_length=1500)
    reported_value: str | None = Field(default=None, max_length=160)
    geography: str | None = Field(default=None, max_length=120)
    reporting_period: str | None = Field(default=None, max_length=64)
    reliability: EvidenceReliability | None = None


class TierEligibilityAssessment(BaseModel):
    """Independent per-tier calculation eligibility and actual usage for TAM, SAM, and SOM."""

    model_config = ConfigDict(str_strip_whitespace=True)

    tam_eligible: bool = False
    tam_eligibility_reason: str = Field(..., min_length=1, max_length=500)
    sam_eligible: bool = False
    sam_eligibility_reason: str = Field(..., min_length=1, max_length=500)
    som_eligible: bool = False
    som_eligibility_reason: str = Field(..., min_length=1, max_length=500)
    actually_used: bool = False
    used_in_tiers: list[Literal["TAM", "SAM", "SOM"]] = Field(default_factory=list)
    unused_reason: str | None = Field(default=None, max_length=500)


class EvidenceCalculationUsage(BaseModel):
    """Calculation transparency metadata when evidence contributes to TAM/SAM/SOM."""

    model_config = ConfigDict(str_strip_whitespace=True)

    actually_used: bool = True
    used_in_tiers: list[Literal["TAM", "SAM", "SOM"]] = Field(default_factory=list)
    original_value: float | None = None
    original_unit: str | None = Field(default=None, max_length=64)
    normalized_value: float | None = None
    currency: str | None = Field(default=None, max_length=16)
    normalization_applied: bool = False
    formula: str | None = Field(default=None, max_length=500)
    contribution_summary: str | None = Field(default=None, max_length=500)
    unused_reason: str | None = Field(default=None, max_length=500)


class EvidenceClassificationExplanation(BaseModel):
    """Structured, dynamically generated explanation for an interactive classification badge."""

    model_config = ConfigDict(str_strip_whitespace=True)

    classification: EvidenceClassification
    classification_reason: str = Field(..., min_length=1, max_length=1000)
    supporting_source_ids: list[str] = Field(default_factory=list)
    supporting_sources: list[EvidenceClassificationSourceRef] = Field(default_factory=list)
    supporting_excerpts: list[str] = Field(default_factory=list)
    validation_checks: list[str] = Field(default_factory=list)
    failed_or_incomplete_checks: list[str] = Field(default_factory=list)
    geography_assessment: str | None = Field(default=None, max_length=500)
    source_reliability_assessment: str | None = Field(default=None, max_length=500)
    claim_support_assessment: str | None = Field(default=None, max_length=500)
    calculation_eligibility: bool = False
    calculation_exclusion_reason: str | None = Field(default=None, max_length=500)
    tier_eligibility: TierEligibilityAssessment | None = None
    calculation_usage: EvidenceCalculationUsage | None = None
    limitations: list[str] = Field(default_factory=list)
    uncertainty_explanation: str | None = Field(default=None, max_length=600)
    recommended_verification_steps: list[str] = Field(default_factory=list)


class ConflictingMarketEstimate(BaseModel):
    """Structured record preserving conflicting market-size estimates and why they differ."""

    model_config = ConfigDict(str_strip_whitespace=True)

    scope_label: str = Field(..., min_length=1, max_length=160)
    currency: str | None = Field(default=None, max_length=16)
    estimates: list[EvidenceClassificationSourceRef] = Field(default_factory=list)
    difference_explanation: str = Field(..., min_length=1, max_length=1000)
    preferred_source_ids: list[str] = Field(default_factory=list)
    selection_rationale: str | None = Field(default=None, max_length=600)
    prevents_direct_calculation: bool = False


class PricingAffordabilitySummary(BaseModel):
    """Structured summary of retrieved pricing benchmarks, ARPU, and spending assumptions."""

    model_config = ConfigDict(str_strip_whitespace=True)

    pricing_benchmarks: list[str] = Field(default_factory=list)
    monthly_prices: list[str] = Field(default_factory=list)
    annual_prices: list[str] = Field(default_factory=list)
    arpu_estimates: list[str] = Field(default_factory=list)
    spending_assumptions: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


_SCALE_MULTIPLIERS: dict[str, float] = {
    "unit": 1.0,
    "units": 1.0,
    "usd": 1.0,
    "inr": 1.0,
    "eur": 1.0,
    "gbp": 1.0,
    "thousand": 1_000.0,
    "k": 1_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "million": 1_000_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "billion": 1_000_000_000.0,
    "trillion": 1_000_000_000_000.0,
}


def _to_base_scale(value: float, unit: str | None) -> float | None:
    """Convert a monetary magnitude with a known scale unit to base currency units."""
    if unit is None:
        return None
    normalized = unit.strip().lower()
    multiplier = _SCALE_MULTIPLIERS.get(normalized)
    if multiplier is None:
        return None
    return value * multiplier


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _validate_finite(value: float | None, *, allow_negative: bool = False) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value):
        raise ValueError("Numeric values must be finite.")
    if not allow_negative and value < 0:
        raise ValueError("Numeric value cannot be negative.")
    return value


class MarketAnalysisRequest(BaseModel):
    """Input payload for running Agent 2 (Market Analysis Agent)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    idea_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional caller-supplied identifier for tracing this startup idea.",
    )
    idea: str = Field(
        ...,
        min_length=20,
        max_length=4000,
        description="Clear description of the startup idea, problem, solution, and target users.",
    )
    target_geography: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Primary target country, region, or market geography (e.g., 'India', 'US').",
    )
    target_customer: str | None = Field(
        default=None,
        max_length=300,
        description="Optional explicit target customer segment or buyer persona.",
    )
    industry_hint: str | None = Field(
        default=None,
        max_length=160,
        description="Optional industry or vertical hint to focus market identification.",
    )
    business_model_hint: str | None = Field(
        default=None,
        max_length=160,
        description="Optional business model hint (e.g., 'B2B SaaS', 'Marketplace').",
    )
    pricing_hint_annual: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional annual revenue per customer hint used transparently as a declared "
            "user assumption for bottom-up market sizing when customer counts are sourced."
        ),
    )
    currency: str | None = Field(
        default=None,
        min_length=3,
        max_length=10,
        description="Optional ISO currency code preference (e.g., 'USD', 'INR', 'EUR').",
    )
    max_results_per_query: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum number of Tavily search results requested per query.",
    )
    max_queries: int = Field(
        default=10,
        ge=3,
        le=12,
        description="Maximum number of market research queries executed in a single run.",
    )
    search_depth: Literal["basic", "advanced"] = Field(
        default="basic",
        description="Tavily search depth ('basic' or 'advanced').",
    )

    @field_validator("idea")
    @classmethod
    def validate_idea_not_blank(cls, value: str) -> str:
        if len(value.strip()) < 20:
            raise ValueError("idea must contain at least 20 non-whitespace characters.")
        return value.strip()

    @field_validator("target_geography")
    @classmethod
    def validate_geography_not_blank(cls, value: str) -> str:
        if len(value.strip()) < 2:
            raise ValueError("target_geography must contain at least 2 non-whitespace characters.")
        return value.strip()

    @field_validator("idea_id", "target_customer", "industry_hint", "business_model_hint")
    @classmethod
    def normalize_optional_strings(cls, value: str | None) -> str | None:
        return _normalize_optional_text(value)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        cleaned = _normalize_optional_text(value)
        return cleaned.upper() if cleaned else None

    @field_validator("pricing_hint_annual")
    @classmethod
    def validate_pricing_hint(cls, value: float | None) -> float | None:
        return _validate_finite(value, allow_negative=False)


class MarketOverview(BaseModel):
    """Structured market context identified for the startup idea."""

    model_config = ConfigDict(str_strip_whitespace=True)

    industry: str = Field(..., min_length=2, description="Primary industry vertical.")
    sub_industry: str = Field(..., min_length=2, description="Specific sub-industry or niche.")
    business_model: str = Field(
        ...,
        min_length=2,
        description="Likely business model (e.g., B2B SaaS, D2C, Marketplace).",
    )
    target_geography: list[str] = Field(
        default_factory=list,
        min_length=1,
        description="Target geographies researched, starting with the primary geography.",
    )
    target_customer_segments: list[str] = Field(
        default_factory=list,
        description="Initial target customer segments identified for research.",
    )


class MarketSearchQuery(BaseModel):
    """Single targeted market research query."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=4, max_length=300, description="Web search query text.")
    category: MarketQueryCategory = Field(
        ...,
        description="Market research dimension targeted by this query.",
    )
    rationale: str = Field(
        ...,
        min_length=4,
        description="Why this query is needed for the market analysis.",
    )
    geography_scope: str = Field(
        ...,
        min_length=2,
        description="Geographic focus of the query (e.g., 'India', 'Global').",
    )


class MarketQueryPlan(BaseModel):
    """Structured set of planned market research queries."""

    model_config = ConfigDict(str_strip_whitespace=True)

    market_overview: MarketOverview
    queries: list[MarketSearchQuery] = Field(
        ...,
        min_length=1,
        description="Deduplicated, focused market research queries.",
    )


class MarketSearchHit(BaseModel):
    """Deduplicated web search result returned by the MarketSearchExecutor."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(default="", description="Source page title.")
    url: str = Field(..., min_length=1, description="Original HTTP(S) URL of the source.")
    canonical_url: str = Field(..., min_length=1, description="Canonical URL used for dedup.")
    content: str = Field(default="", description="Retrieved snippet/content (untrusted data).")
    content_snippets: list[str] = Field(
        default_factory=list,
        description="Distinct snippets retrieved for this canonical source URL.",
    )
    domain: str | None = Field(default=None, description="Normalized lowercase source domain.")
    published_date: str | None = Field(
        default=None,
        description="Publication date returned by search metadata, if available.",
    )
    relevance_score: float | None = Field(
        default=None,
        description="Highest search engine relevance score observed for this URL.",
    )
    matched_queries: list[str] = Field(default_factory=list)
    matched_categories: list[MarketQueryCategory] = Field(default_factory=list)


class MarketSearchError(BaseModel):
    """Safe, secret-free record of a failed web search query."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., description="Query that failed.")
    category: MarketQueryCategory = Field(..., description="Category of the failed query.")
    error_type: str = Field(..., description="Safe error category (e.g., timeout, rate_limit).")
    message: str = Field(..., description="Safe human-readable error message.")


class MarketSearchQueryOutcome(BaseModel):
    """Deterministic retrieval telemetry for one planned query."""

    query: str
    category: MarketQueryCategory
    outcome: Literal["not_executed", "failed", "no_results", "results"]
    result_count: int = Field(default=0, ge=0)
    potentially_useful_result_count: int = Field(
        default=0,
        ge=0,
        description="Valid-URL results with a title or content; not a semantic relevance score.",
    )
    geographic_signal: Literal["matched", "unknown"] = "unknown"
    search_provider: str = Field(default="tavily")
    results_retained: int = Field(default=0, ge=0)
    sources_extracted: int = Field(default=0, ge=0)
    sources_rejected: int = Field(default=0, ge=0)
    rejection_reasons: list[str] = Field(default_factory=list)
    provider_error_type: str | None = None
    provider_error_message: str | None = None
    timed_out: bool = False
    timeout_seconds: float | None = Field(default=None, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    duration_ms: int | None = Field(default=None, ge=0)


class MarketResearchRecoveryMetadata(BaseModel):
    """Audit record for the single optional retrieval recovery round."""

    considered: bool = False
    triggered: bool = False
    trigger_reason: str | None = None
    skip_reason: str | None = None
    stop_reason: str | None = None
    queries_planned: int = Field(default=0, ge=0)
    queries_executed: int = Field(default=0, ge=0)
    query_outcomes: list[MarketSearchQueryOutcome] = Field(default_factory=list)
    search_errors: list[MarketSearchError] = Field(default_factory=list)
    failed_queries: int = Field(default=0, ge=0)
    raw_results_count: int = Field(default=0, ge=0)
    unique_additional_results_count: int = Field(default=0, ge=0)
    newly_added_sources_count: int = Field(default=0, ge=0)
    duplicate_sources_count: int = Field(default=0, ge=0)
    categories_addressed: list[MarketQueryCategory] = Field(default_factory=list)
    coverage_improved: bool = False


class MarketSearchReport(BaseModel):
    """Aggregated outcome of executing a MarketQueryPlan through Tavily."""

    model_config = ConfigDict(str_strip_whitespace=True)

    total_queries_planned: int = Field(..., ge=0)
    total_queries_executed: int = Field(..., ge=0)
    successful_queries: int = Field(..., ge=0)
    failed_queries: int = Field(..., ge=0)
    raw_results_count: int = Field(..., ge=0)
    deduplicated_results_count: int = Field(..., ge=0)
    latest_round_raw_results_count: int = Field(default=0, ge=0)
    latest_round_unique_sources_count: int = Field(default=0, ge=0)
    latest_round_new_sources_count: int = Field(default=0, ge=0)
    latest_round_duplicate_results_count: int = Field(default=0, ge=0)
    queries_with_results: int = Field(default=0, ge=0)
    queries_without_results: int = Field(default=0, ge=0)
    duplicate_results_count: int = Field(default=0, ge=0)
    duplicate_result_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieved_categories: list[MarketQueryCategory] = Field(default_factory=list)
    missing_categories: list[MarketQueryCategory] = Field(default_factory=list)
    query_outcomes: list[MarketSearchQueryOutcome] = Field(default_factory=list)
    hits: list[MarketSearchHit] = Field(default_factory=list)
    errors: list[MarketSearchError] = Field(default_factory=list)


class ExtractedNumericFact(BaseModel):
    """Deterministic numeric fact extracted from a retrieved evidence snippet."""

    model_config = ConfigDict(str_strip_whitespace=True)

    metric_type: NumericMetricType
    value: float = Field(..., description="Raw numeric figure as extracted.")
    raw_value_text: str | None = Field(
        default=None,
        description="Original raw numeric/currency/unit text as found in source.",
    )
    normalized_value: float | None = Field(
        default=None,
        description="Base-unit magnitude when unit conversion is deterministic.",
    )
    unit: str = Field(..., description="Unit of measurement (e.g., billion, million, percent).")
    currency: str | None = Field(default=None, description="Currency code if monetary.")
    geography: str | None = Field(default=None, description="Geographic scope mentioned near fact.")
    geography_origin: GeographyOrigin = Field(
        default="unspecified",
        description=(
            "Whether geography was explicit in the fact sentence or inherited from an "
            "unambiguous page title."
        ),
    )
    geography_evidence: str | None = Field(
        default=None,
        description="Traceable evidence explaining how geography was established.",
    )
    geography_level: Literal["city", "state", "country", "region", "global"] | None = Field(
        default=None,
        description="Hierarchy level of the fact geography (city, state, country, region, global).",
    )
    year: int | None = Field(default=None, ge=1990, le=2100)
    forecast_period: str | None = Field(default=None, description="Forecast range, e.g. 2024-2030.")
    raw_excerpt: str = Field(..., description="Short verbatim excerpt containing this figure.")

    @field_validator("value", "normalized_value")
    @classmethod
    def validate_numeric_values(cls, value: float | None) -> float | None:
        return _validate_finite(value, allow_negative=True)

    @model_validator(mode="after")
    def validate_non_negative_magnitudes(self) -> ExtractedNumericFact:
        non_negative_types = {
            NumericMetricType.MARKET_SIZE,
            NumericMetricType.CUSTOMER_COUNT,
            NumericMetricType.SPENDING_OR_ARPU,
            NumericMetricType.SUBSCRIPTION_PRICE,
            NumericMetricType.WILLINGNESS_TO_PAY,
            NumericMetricType.ONE_TIME_LICENSE_FEE,
            NumericMetricType.MARKET_SHARE,
        }
        if self.metric_type in non_negative_types and self.value < 0:
            raise ValueError(f"{self.metric_type.value} cannot be negative.")
        if self.metric_type == NumericMetricType.MARKET_SHARE and self.value > 100:
            raise ValueError("market_share percentage cannot exceed 100.")
        return self


class MarketSizingInput(BaseModel):
    """Traceable evidence or explicit assumption considered by MarketSizer."""

    model_config = ConfigDict(str_strip_whitespace=True)

    input_id: str = Field(..., min_length=1, max_length=64)
    role: str = Field(..., min_length=1, max_length=64)
    value: float
    unit: str
    original_value: float | None = None
    original_unit: str | None = None
    normalized_value: float | None = None
    currency: str | None = None
    geography: str | None = None
    fact_geography: str | None = None
    reporting_period: str | None = None
    customer_segment: str | None = None
    market_category: list[str] = Field(default_factory=list)
    market_definition: str | None = None
    source_id: str | None = None
    source_url: str | None = None
    source_title: str | None = None
    published_date: str | None = None
    retrieved_at: str | None = None
    excerpt: str | None = None
    reliability: EvidenceReliability | None = None
    evidence_classification: EvidenceClassification | None = None
    geography_match_status: GeographyMatchStatus | None = None
    corroborated_by_source_ids: list[str] = Field(default_factory=list)
    confidence_note: str | None = None
    origin: Literal["sourced_evidence", "user_assumption"]
    eligibility_status: Literal["eligible", "excluded"]
    exclusion_reason: str | None = None
    eligible_for_tam_sam_som: bool | None = None
    tier_eligibility: TierEligibilityAssessment | None = None
    exclusion_code: MarketSizeExclusionReason | None = None
    exclusion_detail: str | None = None
    explanation: EvidenceClassificationExplanation | None = None
    rationale: str | None = None

    @field_validator("value")
    @classmethod
    def validate_input_value(cls, value: float) -> float:
        return _validate_finite(value, allow_negative=True)


class MarketEvidenceItem(BaseModel):
    """Structured evidence record derived from a deduplicated web search result."""

    model_config = ConfigDict(str_strip_whitespace=True)

    source_id: str = Field(..., min_length=3, description="Unique identifier such as SRC001.")
    title: str = Field(default="", description="Source title.")
    url: str = Field(..., min_length=1, description="Source URL.")
    publisher: str | None = Field(
        default=None,
        description="Publisher name only when clearly identifiable from domain; never fabricated.",
    )
    published_date: str | None = Field(
        default=None,
        description="Publication date only when provided by source metadata; never guessed.",
    )
    retrieved_at: str | None = Field(
        default=None,
        description="UTC ISO-8601 retrieval timestamp when recorded.",
    )
    claim: str = Field(..., description="Concise claim excerpted directly from retrieved content.")
    numeric_facts: list[ExtractedNumericFact] = Field(default_factory=list)
    currency: str | None = Field(default=None)
    unit: str | None = Field(default=None)
    geography: str | None = Field(default=None)
    geography_match_status: GeographyMatchStatus | None = Field(default=None)
    reporting_period: str | None = Field(
        default=None,
        description="Reporting year or forecast range explicitly present in the snippet.",
    )
    evidence_type: EvidenceType
    reliability: EvidenceReliability
    publisher_tier: PublisherTier = Field(
        default="tier_4",
        description=(
            "Tiered publisher credibility (tier_1..tier_4); separate from claim verification."
        ),
    )
    evidence_classification: EvidenceClassification | None = Field(default=None)
    explanation: EvidenceClassificationExplanation | None = Field(default=None)
    reliability_note: str = Field(
        ...,
        description="Transparent note explaining reliability and unverified web search status.",
    )
    matched_queries: list[str] = Field(default_factory=list)
    matched_categories: list[MarketQueryCategory] = Field(default_factory=list)
    relevance_score: float | None = Field(default=None)


class MarketSizeEstimate(BaseModel):
    """Single deterministic market size estimate (TAM, SAM, or SOM)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    value: float | None = Field(
        default=None,
        description="Deterministically calculated numeric value, or null when inputs are missing.",
    )
    unit: str | None = Field(
        default=None,
        description="Unit corresponding to value (e.g., 'billion', 'million', 'USD').",
    )
    currency: str | None = Field(
        default=None,
        description="Currency code for this estimate (e.g., 'USD', 'INR').",
    )
    method: MarketSizingMethod = Field(
        default=MarketSizingMethod.UNAVAILABLE,
        description="Calculation method used ('bottom_up', 'top_down', or 'unavailable').",
    )
    year: int | None = Field(default=None, ge=1990, le=2100)
    geography: str = Field(..., min_length=2, description="Geographic scope of this estimate.")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicitly documented calculation inputs and assumptions.",
    )
    calculation: str | None = Field(
        default=None,
        description="Transparent deterministic formula and arithmetic steps.",
    )
    unavailable_reason: str | None = Field(
        default=None,
        description="Clear explanation when a reliable estimate cannot be computed.",
    )
    source_ids: list[str] = Field(
        default_factory=list,
        description="Evidence source IDs grounding this estimate.",
    )
    formula_id: str | None = None
    formula_description: str | None = None
    input_ids: list[str] = Field(default_factory=list)
    tam_basis_type: TAMBasisType | None = None
    intermediate_values: dict[str, str] = Field(default_factory=dict)
    serviceable_or_obtainable_segment: str | None = None

    @field_validator("value")
    @classmethod
    def validate_value(cls, value: float | None) -> float | None:
        return _validate_finite(value, allow_negative=False)

    @model_validator(mode="after")
    def validate_estimate_completeness(self) -> MarketSizeEstimate:
        if self.value is None:
            if self.method != MarketSizingMethod.UNAVAILABLE:
                raise ValueError("method must be 'unavailable' when value is None.")
            if not self.unavailable_reason:
                raise ValueError("unavailable_reason is required when value is None.")
        else:
            if self.method == MarketSizingMethod.UNAVAILABLE:
                raise ValueError("method cannot be 'unavailable' when value is provided.")
            if not self.unit:
                raise ValueError("unit is required when value is provided.")
        return self


class MarketSizeBreakdown(BaseModel):
    """Combined deterministic TAM, SAM, and SOM breakdown with consistency checks."""

    model_config = ConfigDict(str_strip_whitespace=True)

    currency: str = Field(default="USD", description="Primary currency for market sizing.")
    tam: MarketSizeEstimate
    sam: MarketSizeEstimate
    som: MarketSizeEstimate
    discrepancies: list[str] = Field(
        default_factory=list,
        description="Conflicts or discrepancies detected across retrieved market size sources.",
    )
    estimation_inputs: list[MarketSizingInput] = Field(default_factory=list)
    conflicting_estimates: list[ConflictingMarketEstimate] = Field(default_factory=list)
    pricing_summary: PricingAffordabilitySummary | None = None

    @model_validator(mode="after")
    def validate_lineage_references(self) -> MarketSizeBreakdown:
        ids = [item.input_id for item in self.estimation_inputs]
        if len(ids) != len(set(ids)):
            raise ValueError("Market sizing ledger input IDs must be unique.")
        known = set(ids)
        for label, estimate in (("TAM", self.tam), ("SAM", self.sam), ("SOM", self.som)):
            if len(estimate.input_ids) != len(set(estimate.input_ids)):
                raise ValueError(f"{label} input IDs must be unique.")
            if any(input_id not in known for input_id in estimate.input_ids):
                raise ValueError(f"{label} references an unknown market sizing input.")
            if estimate.value is None and estimate.input_ids:
                raise ValueError(f"Unavailable {label} cannot reference calculation inputs.")
        return self

    @model_validator(mode="after")
    def validate_tam_sam_som_hierarchy(self) -> MarketSizeBreakdown:
        """Enforce 0 <= SOM <= SAM <= TAM when estimates share comparable currency and unit."""
        pairs = [
            ("SAM", self.sam, "TAM", self.tam),
            ("SOM", self.som, "SAM", self.sam),
            ("SOM", self.som, "TAM", self.tam),
        ]
        for smaller_name, smaller, larger_name, larger in pairs:
            if smaller.value is None or larger.value is None:
                continue
            smaller_curr = (smaller.currency or self.currency).upper()
            larger_curr = (larger.currency or self.currency).upper()
            if smaller_curr != larger_curr:
                continue
            smaller_base = _to_base_scale(smaller.value, smaller.unit)
            larger_base = _to_base_scale(larger.value, larger.unit)
            if smaller_base is None or larger_base is None:
                continue
            # Allow negligible floating-point rounding tolerance (1e-6 relative).
            if smaller_base > larger_base * (1.0 + 1e-6):
                raise ValueError(
                    f"Market sizing hierarchy violated: {smaller_name} "
                    f"({smaller.value} {smaller.unit} {smaller_curr}) exceeds {larger_name} "
                    f"({larger.value} {larger.unit} {larger_curr})."
                )
        return self


class MarketTrend(BaseModel):
    """Evidence-backed industry or market trend."""

    model_config = ConfigDict(str_strip_whitespace=True)

    trend: str = Field(..., min_length=3, description="Concise trend title.")
    description: str = Field(..., min_length=5, description="Evidence-grounded explanation.")
    source_ids: list[str] = Field(default_factory=list)


class MarketGrowth(BaseModel):
    """Market growth metrics and key industry trends."""

    model_config = ConfigDict(str_strip_whitespace=True)

    historical_growth_rate: float | None = Field(
        default=None,
        description="Sourced historical annual growth rate percentage, or null if unavailable.",
    )
    cagr: float | None = Field(
        default=None,
        description="Sourced projected CAGR percentage, or null if unavailable.",
    )
    forecast_period: str | None = Field(
        default=None,
        description="Forecast horizon for the reported CAGR (e.g., '2025-2030').",
    )
    trends: list[MarketTrend] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    discrepancies: list[str] = Field(
        default_factory=list,
        description="Conflicting growth/CAGR figures found across sources.",
    )

    @field_validator("historical_growth_rate", "cagr")
    @classmethod
    def validate_growth_rates(cls, value: float | None) -> float | None:
        return _validate_finite(value, allow_negative=True)


class CustomerSegment(BaseModel):
    """Identified target customer segment backed by research evidence."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=2)
    description: str = Field(..., min_length=5)
    geography: str | None = Field(default=None)
    estimated_size_note: str | None = Field(default=None)
    source_ids: list[str] = Field(default_factory=list)


class CustomerPainPoint(BaseModel):
    """Customer pain point surfaced from retrieved evidence."""

    model_config = ConfigDict(str_strip_whitespace=True)

    pain_point: str = Field(..., min_length=3)
    affected_segment: str | None = Field(default=None)
    evidence_summary: str = Field(..., min_length=5)
    source_ids: list[str] = Field(default_factory=list)


class DemandSignal(BaseModel):
    """Observed market demand signal grounded in evidence."""

    model_config = ConfigDict(str_strip_whitespace=True)

    signal: str = Field(..., min_length=3)
    signal_type: str = Field(
        default="market_adoption",
        description="Category such as adoption, willingness_to_pay, search_demand, regulation.",
    )
    evidence_summary: str = Field(..., min_length=5)
    source_ids: list[str] = Field(default_factory=list)


class CustomerAnalysis(BaseModel):
    """Structured customer segment, pain-point, and demand signal analysis."""

    model_config = ConfigDict(str_strip_whitespace=True)

    primary_segments: list[CustomerSegment] = Field(default_factory=list)
    pain_points: list[CustomerPainPoint] = Field(default_factory=list)
    demand_signals: list[DemandSignal] = Field(default_factory=list)


class IndustryOpportunity(BaseModel):
    """Evidence-backed opportunity within the industry or value chain."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(..., min_length=3)
    description: str = Field(..., min_length=5)
    category: str = Field(
        default="segment_gap",
        description=(
            "Opportunity type such as segment_gap, underserved_niche, workflow_inefficiency, "
            "regulatory_tailwind, or technology_shift."
        ),
    )
    source_ids: list[str] = Field(default_factory=list)


class GeographicOpportunity(BaseModel):
    """Evidence-backed geographic market opportunity or regional tailwind."""

    model_config = ConfigDict(str_strip_whitespace=True)

    geography: str = Field(..., min_length=2)
    rationale: str = Field(..., min_length=5)
    maturity_signal: str | None = Field(default=None)
    source_ids: list[str] = Field(default_factory=list)


class MarketEvidenceDiagnosticsSummary(BaseModel):
    """Machine-readable diagnostics summarizing Agent 02 market-size extraction and exclusions."""

    model_config = ConfigDict(str_strip_whitespace=True)

    total_market_size_facts_extracted: int = Field(default=0, ge=0)
    facts_by_reliability_tier: dict[str, int] = Field(default_factory=dict)
    explicit_geography_facts: int = Field(default=0, ge=0)
    inherited_geography_facts: int = Field(default=0, ge=0)
    unspecified_geography_facts: int = Field(default=0, ge=0)
    eligible_for_calculation_facts: int = Field(default=0, ge=0)
    excluded_by_reason: dict[str, int] = Field(default_factory=dict)
    incompatible_market_definitions: list[str] = Field(default_factory=list)
    currency_and_unit_normalizations: list[str] = Field(default_factory=list)


class MarketAnalysisExecutionMetadata(BaseModel):
    """Safe, secret-free telemetry for a Market Analysis Agent execution."""

    model_config = ConfigDict(str_strip_whitespace=True)

    queries_planned: int = Field(..., ge=0)
    queries_executed: int = Field(..., ge=0)
    successful_queries: int = Field(..., ge=0)
    failed_queries: int = Field(..., ge=0)
    raw_results_count: int = Field(..., ge=0)
    deduplicated_results_count: int = Field(..., ge=0)
    queries_with_results: int = Field(default=0, ge=0)
    queries_without_results: int = Field(default=0, ge=0)
    duplicate_results_count: int = Field(default=0, ge=0)
    duplicate_result_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieved_categories: list[MarketQueryCategory] = Field(default_factory=list)
    missing_categories: list[MarketQueryCategory] = Field(default_factory=list)
    query_outcomes: list[MarketSearchQueryOutcome] = Field(default_factory=list)
    recovery: MarketResearchRecoveryMetadata = Field(
        default_factory=MarketResearchRecoveryMetadata
    )
    evidence_items_count: int = Field(..., ge=0)
    llm_calls: dict[str, LLMExecutionMetadata] = Field(default_factory=dict)
    llm_attempt_details: list[LLMProviderAttemptDetail] = Field(default_factory=list)
    market_evidence_diagnostics: MarketEvidenceDiagnosticsSummary | None = None
    llm_degraded: bool = Field(default=False)
    search_degraded: bool = Field(default=False)


class MarketAnalysisResponse(BaseModel):
    """Top-level validated JSON output contract for Agent 2 — Market Analysis Agent."""

    model_config = ConfigDict(str_strip_whitespace=True)

    agent: Literal["market_analysis"] = "market_analysis"
    status: MarketAnalysisStatus
    idea_id: str | None = Field(default=None)
    market_overview: MarketOverview
    market_size: MarketSizeBreakdown
    market_growth: MarketGrowth
    customer_analysis: CustomerAnalysis
    industry_opportunities: list[IndustryOpportunity] = Field(default_factory=list)
    geographic_opportunities: list[GeographicOpportunity] = Field(default_factory=list)
    evidence: list[MarketEvidenceItem] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    overall_confidence: ConfidenceLevel
    execution_metadata: MarketAnalysisExecutionMetadata


# ---------------------------------------------------------------------------
# Internal LLM structured-output schemas (strictly no Field examples= so they
# remain compatible with google-genai response_schema validation).
# ---------------------------------------------------------------------------


class MarketIdentificationLLMOutput(BaseModel):
    """LLM output for identifying market context before planning queries."""

    model_config = ConfigDict(str_strip_whitespace=True)

    industry: str = Field(..., min_length=2)
    sub_industry: str = Field(..., min_length=2)
    business_model: str = Field(..., min_length=2)
    target_geography: list[str] = Field(..., min_length=1)
    target_customer_segments: list[str] = Field(default_factory=list)


class PlannedQueryDraft(BaseModel):
    """Single query draft returned by the LLM query planner."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=4, max_length=300)
    category: MarketQueryCategory
    rationale: str = Field(..., min_length=4)
    geography_scope: str = Field(..., min_length=2)


class PlannedQueriesLLMOutput(BaseModel):
    """LLM output containing targeted market research queries."""

    model_config = ConfigDict(str_strip_whitespace=True)

    queries: list[PlannedQueryDraft] = Field(..., min_length=1)


class EvidenceSynthesisLLMOutput(BaseModel):
    """LLM synthesis strictly grounded in retrieved evidence source_ids."""

    model_config = ConfigDict(str_strip_whitespace=True)

    trends: list[MarketTrend] = Field(default_factory=list)
    primary_segments: list[CustomerSegment] = Field(default_factory=list)
    pain_points: list[CustomerPainPoint] = Field(default_factory=list)
    demand_signals: list[DemandSignal] = Field(default_factory=list)
    industry_opportunities: list[IndustryOpportunity] = Field(default_factory=list)
    geographic_opportunities: list[GeographicOpportunity] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
