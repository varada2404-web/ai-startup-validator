"""Reusable, bounded, provenance-preserving Shared Research Service for all six agents.

Reuses existing PitchCheck infrastructure without duplicating clients or registries:
- Search providers: existing sync `TavilyProvider` / `BoundedSyncSearchProvider` /
  `DemoLegacySearchProvider` and async `SearchProvider` / `SemaphoreBoundedSearchProvider`
  (sharing the process-wide `UnifiedProviderCallBudget`).
- URL & canonical ID identity: `app.graph.aggregator.conservative_url_identity`,
  `make_canonical_source_id`, and `make_claim_id` so canonical source and claim IDs
  are identical across Phase 1 aggregation and Phase 2 supplemental research.
- Reliability classification:
  `app.agents.market_analysis.evidence_extractor.classify_source_reliability`.
- Near-duplicate / syndicated content detection: `app.services.deduplication.near_duplicate`.
- Workflow deadline awareness: `app.providers.llm_budget.remaining_llm_budget`.
- Diagnostics: `app.schemas.diagnostics.AgentResearchDiagnostics` and
  `ResearchOperationDiagnostic`.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from app.agents.market_analysis.evidence_extractor import (
    classify_source_reliability,
    detect_explicit_geography,
)
from app.agents.market_analysis.schemas import EvidenceClassification, EvidenceReliability
from app.graph.aggregator import (
    conservative_url_identity,
    make_canonical_source_id,
    make_claim_id,
)
from app.graph.contracts import (
    AggregatedResearchBundle,
    CanonicalClaim,
    CanonicalExcerptRef,
    CanonicalSourceRecord,
    ClaimCategory,
    ResearchAgentId,
    SourceOriginRef,
    SourceSnippetRecord,
    SupplementalResearchRecord,
)
from app.graph.grounding import build_phase2_research_input
from app.graph.phase2_contracts import Phase2ResearchInput
from app.providers.llm.errors import ProviderFailure
from app.providers.llm_budget import remaining_llm_budget
from app.providers.search.base import SearchResult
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
from app.schemas.contracts import ResearchCategory
from app.schemas.diagnostics import AgentResearchDiagnostics, ResearchOperationDiagnostic
from app.services.deduplication import near_duplicate

logger = logging.getLogger(__name__)

ResearchRunStatus = Literal[
    "completed",
    "partial",
    "reused_only",
    "skipped",
    "failed",
    "budget_exhausted",
]

DEFAULT_MIN_CONTENT_LENGTH = 30
DEFAULT_MIN_RELEVANCE_SCORE = 0.15
DEFAULT_MAX_QUERIES = 3
DEFAULT_MAX_RESULTS_PER_QUERY = 3
DEFAULT_MAX_ROUNDS = 2
MIN_SEARCH_BUDGET_MARGIN_SECONDS = 4.0

_BOILERPLATE_TITLE_MARKERS = (
    "404 not found",
    "page not found",
    "access denied",
    "403 forbidden",
    "just a moment",
    "attention required",
    "robot or human",
)

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# Structured Request, Result, and Supplemental Evidence Contracts
# ---------------------------------------------------------------------------


class ResearchGap(BaseModel):
    """Structured research gap identified after inspecting existing evidence."""

    model_config = ConfigDict(str_strip_whitespace=True)

    gap_id: str = Field(..., min_length=1, max_length=96)
    topic: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=1, max_length=500)
    claim_category: ClaimCategory = "market_trend"
    keywords: list[str] = Field(default_factory=list)
    query_hint: str | None = Field(default=None, max_length=300)
    priority: int = Field(default=1, ge=1, le=10)


class PlannedResearchQuery(BaseModel):
    """A bounded, gap-targeted search query planned by the shared research service."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=1, max_length=400)
    category: str = Field(..., min_length=1, max_length=96)
    claim_category: ClaimCategory = "market_trend"
    gap_id: str | None = Field(default=None, max_length=96)
    round_number: int = Field(default=1, ge=1, le=3)


class RejectedResearchResult(BaseModel):
    """Diagnostic record for a search result filtered or rejected during normalization."""

    model_config = ConfigDict(str_strip_whitespace=True)

    url: str | None = None
    title: str | None = None
    query: str
    reason: str


class SharedResearchRequest(BaseModel):
    """Standardized input contract allowing any of the six agents to request research."""

    model_config = ConfigDict(str_strip_whitespace=True)

    agent_id: ResearchAgentId
    idea: str = Field(..., min_length=1, max_length=4000)
    idea_description: str | None = Field(default=None, max_length=4000)
    target_geography: str = Field(..., min_length=1, max_length=120)
    target_customer: str | None = Field(default=None, max_length=300)
    research_objective: str = Field(..., min_length=1, max_length=500)
    existing_sources: list[CanonicalSourceRecord] = Field(default_factory=list)
    existing_claims: list[CanonicalClaim] = Field(default_factory=list)
    existing_source_ids: list[str] = Field(default_factory=list)
    identified_gaps: list[ResearchGap] = Field(default_factory=list)
    candidate_queries: list[PlannedResearchQuery] = Field(default_factory=list)
    max_queries: int = Field(default=DEFAULT_MAX_QUERIES, ge=0, le=8)
    max_results_per_query: int = Field(default=DEFAULT_MAX_RESULTS_PER_QUERY, ge=1, le=8)
    max_rounds: int = Field(default=DEFAULT_MAX_ROUNDS, ge=1, le=3)
    remaining_budget_seconds: float | None = Field(default=None, ge=0.0)
    min_content_length: int = Field(default=DEFAULT_MIN_CONTENT_LENGTH, ge=0)
    min_relevance_score: float | None = Field(default=DEFAULT_MIN_RELEVANCE_SCORE, ge=0.0)
    allow_demo_urls: bool = False


class GapCoverageAssessment(BaseModel):
    """Structured explanation of why a research gap was classified as covered or uncovered."""

    model_config = ConfigDict(str_strip_whitespace=True)

    gap_id: str = Field(..., min_length=1, max_length=96)
    covered: bool
    reason: str = Field(..., min_length=1, max_length=500)
    matched_source_ids: list[str] = Field(default_factory=list)
    matched_keywords: list[str] = Field(default_factory=list)


class SharedResearchResult(BaseModel):
    """Structured output returned by `SharedResearchService.research()` / `aresearch()`."""

    model_config = ConfigDict(str_strip_whitespace=True)

    agent_id: ResearchAgentId
    research_status: ResearchRunStatus
    reused_sources: list[CanonicalSourceRecord] = Field(default_factory=list)
    reused_source_ids: list[str] = Field(default_factory=list)
    new_sources: list[CanonicalSourceRecord] = Field(default_factory=list)
    updated_existing_sources: list[CanonicalSourceRecord] = Field(default_factory=list)
    discovered_claims: list[CanonicalClaim] = Field(default_factory=list)
    rejected_results: list[RejectedResearchResult] = Field(default_factory=list)
    gaps_addressed: list[str] = Field(default_factory=list)
    remaining_gaps: list[str] = Field(default_factory=list)
    gap_assessments: list[GapCoverageAssessment] = Field(default_factory=list)
    diagnostics: AgentResearchDiagnostics
    errors: list[str] = Field(default_factory=list)

    def to_supplemental_record(self, research_objective: str) -> SupplementalResearchRecord:
        """Convert to a compact serializable record attachable to agent execution metadata."""
        return SupplementalResearchRecord(
            agent_id=self.agent_id,
            research_objective=research_objective,
            research_status=self.research_status,
            reused_source_ids=list(self.reused_source_ids),
            new_sources=[s.model_copy(deep=True) for s in self.new_sources],
            updated_existing_sources=[
                s.model_copy(deep=True) for s in self.updated_existing_sources
            ],
            discovered_claims=[c.model_copy(deep=True) for c in self.discovered_claims],
            gaps_addressed=list(self.gaps_addressed),
            remaining_gaps=list(self.remaining_gaps),
        )


# ---------------------------------------------------------------------------
# Pure Normalization, Reliability, and Canonical Provenance Helpers
# ---------------------------------------------------------------------------


def _dedupe_preserve_order(items: Sequence[str | None]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _collapse_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _extract_domain(url: str) -> str | None:
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return None
    host = parsed.hostname.lower().strip()
    if host.startswith("www."):
        host = host[4:]
    return host or None


def make_canonical_claim_id(
    *,
    category: ClaimCategory,
    text: str,
    epistemic_type: Literal[
        "source_attributed",
        "extracted_fact",
        "derived_estimate",
        "inference",
        "analytical_synthesis",
    ] = "source_attributed",
    subject: str | None = None,
    geography: str | None = None,
    reporting_period: str | None = None,
    currency: str | None = None,
    unit: str | None = None,
    numeric_value: float | None = None,
    inference_basis: str | None = None,
    agent_id: str | None = None,
    canonical_source_id: str | None = None,
) -> str:
    """Delegate directly to `app.graph.aggregator.make_claim_id` for unified claim identity."""
    del agent_id, canonical_source_id  # Identity is content/scope-based per aggregator contract.
    return make_claim_id(
        category=category,
        epistemic_type=epistemic_type,
        subject=subject,
        text=text,
        inference_basis=inference_basis,
        metric_type=None,
        geography=geography,
        reporting_period=reporting_period,
        currency=currency,
        unit=unit,
        numeric_value=numeric_value,
    )


def classify_evidence_for_reliability(
    reliability: EvidenceReliability | None,
) -> EvidenceClassification:
    """Map source reliability conservatively without over-claiming independent verification."""
    if reliability in (
        EvidenceReliability.OFFICIAL_STATISTICS,
        EvidenceReliability.INDUSTRY_REPORT,
    ):
        return EvidenceClassification.PARTIALLY_SUPPORTED
    return EvidenceClassification.UNVERIFIED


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


def _resolve_provider_timeout_seconds(provider: object) -> float | None:
    inner = getattr(provider, "_provider", provider)
    for attr in ("configured_timeout_seconds",):
        val = getattr(inner, attr, None)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0.0:
            return float(val)
    getter = getattr(inner, "_get_timeout_seconds", None)
    if callable(getter):
        try:
            val = float(getter())
            return val if val >= 0.0 else None
        except Exception:  # noqa: BLE001
            return None
    return DEFAULT_TAVILY_TIMEOUT_SECONDS


def _classify_search_error(exc: Exception) -> tuple[str, str, bool, bool]:
    """Return (error_type, safe_message, timed_out, is_fatal_auth_or_config)."""
    if isinstance(exc, TavilyConfigError):
        return (
            "config_error",
            "Web search provider configuration is missing or invalid.",
            False,
            True,
        )
    if isinstance(exc, TavilyAuthError):
        return (
            "auth_error",
            "Web search provider authentication failed.",
            False,
            True,
        )
    if isinstance(exc, TavilyRateLimitError):
        return (
            "rate_limit",
            "Web search provider rate limit exceeded.",
            False,
            False,
        )
    if isinstance(exc, (TavilyTimeoutError, TimeoutError)):
        return (
            "timeout",
            "Web search request timed out.",
            True,
            False,
        )
    if isinstance(exc, TavilyInvalidResponseError):
        return (
            "invalid_response",
            "Web search provider returned an unreadable response.",
            False,
            False,
        )
    if isinstance(exc, TavilyUnavailableError):
        return (
            "unavailable",
            "Web search provider is temporarily unavailable.",
            False,
            False,
        )
    if isinstance(exc, ProviderFailure):
        code = (exc.error.code or "provider_error").strip().lower()
        fatal = code in {"authentication_failed", "configuration_error"}
        return (
            code,
            exc.error.message or "Search provider request failed.",
            code == "timeout",
            fatal,
        )
    if isinstance(exc, TavilyProviderError):
        return (
            "provider_error",
            "Web search provider failed to complete the query.",
            False,
            False,
        )
    return (
        "provider_error",
        "Web search provider encountered an unexpected failure.",
        False,
        False,
    )


def _validate_raw_item(
    *,
    title: str,
    url: str,
    content: str,
    relevance_score: float | None,
    min_content_length: int,
    min_relevance_score: float | None,
    allow_demo_urls: bool,
) -> tuple[str | None, str | None]:
    """Return (canonical_url, rejection_reason). Exactly one is non-None."""
    if not title.strip() or not url.strip() or not content.strip():
        return None, "missing_required_fields"
    canonical = conservative_url_identity(url)
    if canonical is None:
        return None, "invalid_url"
    if canonical.startswith("mock://") and not allow_demo_urls:
        return None, "demo_url_disallowed"
    if len(content.strip()) < min_content_length:
        return None, "content_too_short"
    lowered_title = title.lower()
    if any(marker in lowered_title for marker in _BOILERPLATE_TITLE_MARKERS):
        return None, "boilerplate_title"
    if (
        min_relevance_score is not None
        and relevance_score is not None
        and relevance_score < min_relevance_score
    ):
        return None, "low_relevance_score"
    return canonical, None


# ---------------------------------------------------------------------------
# Evidence Reuse & Gap Detection
# ---------------------------------------------------------------------------


# Generic terms that cannot independently establish topical gap coverage on their own.
_GENERIC_GAP_TERMS: frozenset[str] = frozenset(
    {
        "risk",
        "risks",
        "market",
        "challenge",
        "challenges",
        "software",
        "platform",
        "tool",
        "tools",
        "feature",
        "features",
        "plan",
        "plans",
        "cost",
        "costs",
        "fee",
        "sales",
        "marketing",
        "launch",
        "policy",
        "legal",
        "law",
        "api",
        "stack",
        "manual",
        "buying",
        "threat",
        "price",
    }
)


def _source_searchable_text(source: CanonicalSourceRecord) -> str:
    parts: list[str] = []
    if source.title:
        parts.append(source.title)
    if source.domain:
        parts.append(source.domain)
    for origin in source.origins:
        parts.extend(origin.categories)
    for snip in source.snippets:
        parts.append(snip.text)
    return _collapse_whitespace(" ".join(parts)).casefold()


def _claim_searchable_text(claim: CanonicalClaim) -> str:
    parts: list[str] = [claim.text]
    if claim.subject:
        parts.append(claim.subject)
    return _collapse_whitespace(" ".join(parts)).casefold()


def _keyword_matches_whole_boundary(keyword: str, normalized_text: str) -> bool:
    """Match a keyword or multi-word phrase on word boundaries (never raw substrings)."""
    kw = _collapse_whitespace(keyword).casefold()
    if not kw or not normalized_text:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])"
    return re.search(pattern, normalized_text) is not None


def _matched_gap_keywords(gap: ResearchGap, normalized_text: str) -> list[str]:
    """Return distinct whole-word/phrase gap keywords matched in `normalized_text`."""
    if not normalized_text:
        return []
    candidates = [kw.strip().casefold() for kw in gap.keywords if kw.strip()]
    if not candidates:
        candidates = [
            w for w in _WORD_RE.findall(gap.topic.casefold()) if len(w) >= 4
        ]
    matched: list[str] = []
    seen: set[str] = set()
    for kw in candidates:
        if kw not in seen and _keyword_matches_whole_boundary(kw, normalized_text):
            seen.add(kw)
            matched.append(kw)
    return matched


def _is_topically_sufficient_match(matched_keywords: Sequence[str]) -> bool:
    """Require meaningful topical relevance rather than a single generic/short token.

    Coverage requires either:
    - At least one matched multi-word domain phrase (e.g. 'pain point',
      'willingness to pay', 'market entry', 'go-to-market'), OR
    - At least two distinct whole-word keywords including at least one
      specific (non-generic) term.
    """
    if not matched_keywords:
        return False
    has_specific_phrase = any(" " in kw or "-" in kw for kw in matched_keywords)
    if has_specific_phrase:
        return True
    specific_terms = [kw for kw in matched_keywords if kw not in _GENERIC_GAP_TERMS]
    return len(matched_keywords) >= 2 and len(specific_terms) >= 1


def _gap_matches_text(gap: ResearchGap, text: str) -> bool:
    normalized = _collapse_whitespace(text).casefold()
    return _is_topically_sufficient_match(_matched_gap_keywords(gap, normalized))


def evaluate_gap_coverage_details(
    *,
    existing_sources: Sequence[CanonicalSourceRecord],
    existing_claims: Sequence[CanonicalClaim],
    gaps: Sequence[ResearchGap],
) -> tuple[
    list[CanonicalSourceRecord],
    list[ResearchGap],
    list[ResearchGap],
    list[GapCoverageAssessment],
]:
    """Inspect existing canonical sources & claims for topical gap coverage.

    Category equality (`claim.category == gap.claim_category`) NEVER independently
    establishes coverage; meaningful whole-word/phrase topical relevance is required.
    """
    if not gaps:
        return [], [], [], []

    sources_by_id = {s.canonical_source_id: s for s in existing_sources}
    source_texts = {
        s.canonical_source_id: _source_searchable_text(s) for s in existing_sources
    }

    reused_ids: list[str] = []
    reused_set: set[str] = set()
    covered: list[ResearchGap] = []
    uncovered: list[ResearchGap] = []
    assessments: list[GapCoverageAssessment] = []

    for gap in gaps:
        matched_source_ids: list[str] = []
        matched_keywords_union: list[str] = []
        category_only_candidates = 0
        weak_keyword_hits: list[str] = []

        # 1. Inspect existing claims by topical relevance (never category alone).
        for claim in existing_claims:
            claim_text = _claim_searchable_text(claim)
            matched_kws = _matched_gap_keywords(gap, claim_text)
            if _is_topically_sufficient_match(matched_kws):
                for kw in matched_kws:
                    if kw not in matched_keywords_union:
                        matched_keywords_union.append(kw)
                for sid in claim.canonical_source_ids:
                    if sid in sources_by_id and sid not in matched_source_ids:
                        matched_source_ids.append(sid)
            else:
                if claim.category == gap.claim_category:
                    category_only_candidates += 1
                for kw in matched_kws:
                    if kw not in weak_keyword_hits:
                        weak_keyword_hits.append(kw)

        # 2. Inspect existing source titles, categories, and verbatim snippets.
        for src in existing_sources:
            if src.canonical_source_id in matched_source_ids:
                continue
            matched_kws = _matched_gap_keywords(gap, source_texts[src.canonical_source_id])
            if _is_topically_sufficient_match(matched_kws):
                for kw in matched_kws:
                    if kw not in matched_keywords_union:
                        matched_keywords_union.append(kw)
                matched_source_ids.append(src.canonical_source_id)
            else:
                for kw in matched_kws:
                    if kw not in weak_keyword_hits:
                        weak_keyword_hits.append(kw)

        for sid in matched_source_ids:
            if sid not in reused_set:
                reused_set.add(sid)
                reused_ids.append(sid)

        if matched_source_ids:
            covered.append(gap)
            kw_preview = ", ".join(matched_keywords_union[:5])
            assessments.append(
                GapCoverageAssessment(
                    gap_id=gap.gap_id,
                    covered=True,
                    reason=(
                        f"Covered by {len(matched_source_ids)} existing canonical source(s) "
                        f"with topical keyword match(es): {kw_preview}."
                    ),
                    matched_source_ids=list(matched_source_ids),
                    matched_keywords=list(matched_keywords_union),
                )
            )
        else:
            uncovered.append(gap)
            reasons: list[str] = []
            if category_only_candidates > 0:
                reasons.append(
                    f"{category_only_candidates} claim(s) matched category "
                    f"'{gap.claim_category}' without sufficient topical keyword relevance"
                )
            if weak_keyword_hits:
                reasons.append(
                    "only weak/generic single-term overlap found "
                    f"({', '.join(weak_keyword_hits[:4])})"
                )
            if not reasons:
                reasons.append(
                    "no existing canonical sources or claims matched this gap's topical terms"
                )
            assessments.append(
                GapCoverageAssessment(
                    gap_id=gap.gap_id,
                    covered=False,
                    reason=f"Uncovered: {'; '.join(reasons)}.",
                    matched_source_ids=[],
                    matched_keywords=[],
                )
            )

    reused_sources = [sources_by_id[sid] for sid in reused_ids if sid in sources_by_id]
    return reused_sources, covered, uncovered, assessments


def assess_existing_evidence_for_gaps(
    *,
    existing_sources: Sequence[CanonicalSourceRecord],
    existing_claims: Sequence[CanonicalClaim],
    gaps: Sequence[ResearchGap],
) -> tuple[list[CanonicalSourceRecord], list[ResearchGap], list[ResearchGap]]:
    """Inspect existing canonical sources & claims to reuse evidence before searching.

    Returns:
        - `reused_sources`: existing canonical sources relevant to at least one gap.
        - `covered_gaps`: gaps already supported by existing claims or sources.
        - `uncovered_gaps`: gaps that still need targeted search queries.
    """
    reused_sources, covered, uncovered, _assessments = evaluate_gap_coverage_details(
        existing_sources=existing_sources,
        existing_claims=existing_claims,
        gaps=gaps,
    )
    return reused_sources, covered, uncovered


def _compact_idea_phrase(idea: str, max_words: int = 10) -> str:
    cleaned = _collapse_whitespace(idea)
    words = cleaned.split(" ")
    if len(words) <= max_words:
        return cleaned
    return " ".join(words[:max_words])


def plan_gap_queries(
    *,
    idea: str,
    target_geography: str,
    target_customer: str | None,
    gaps: Sequence[ResearchGap],
    max_queries: int,
    round_number: int = 1,
    already_run_queries: set[str] | None = None,
) -> list[PlannedResearchQuery]:
    """Generate bounded, targeted search queries strictly for uncovered research gaps."""
    if max_queries <= 0 or not gaps:
        return []

    seen = {q.casefold() for q in (already_run_queries or set())}
    idea_phrase = _compact_idea_phrase(idea, max_words=8 if round_number == 2 else 10)
    geo = target_geography.strip()
    customer = (target_customer or "").strip()

    ordered_gaps = sorted(gaps, key=lambda g: (g.priority, g.gap_id))
    planned: list[PlannedResearchQuery] = []

    for gap in ordered_gaps:
        if len(planned) >= max_queries:
            break
        hint = (gap.query_hint or gap.topic).strip()
        if round_number == 1:
            parts = [idea_phrase, hint]
            if geo and geo.casefold() not in hint.casefold():
                parts.append(geo)
            if customer and len(" ".join(parts)) < 110:
                parts.append(customer)
        else:
            # Round 2 broadens/refines slightly by focusing on industry topic + geography.
            parts = [idea_phrase, gap.topic, geo] if geo else [idea_phrase, gap.topic]
        query = _collapse_whitespace(" ".join(p for p in parts if p))[:240]
        if not query or query.casefold() in seen:
            continue
        seen.add(query.casefold())
        planned.append(
            PlannedResearchQuery(
                query=query,
                category=gap.gap_id,
                claim_category=gap.claim_category,
                gap_id=gap.gap_id,
                round_number=round_number,
            )
        )
    return planned


# ---------------------------------------------------------------------------
# Phase 2 Agent-Specific Gap Definitions (Evidence-Reuse First)
# ---------------------------------------------------------------------------


def build_swot_research_gaps(
    *,
    idea: str,
    target_geography: str,
    target_customer: str | None,
) -> list[ResearchGap]:
    """Define targeted research gaps for Agent 04 (SWOT & Risk Analysis)."""
    geo = target_geography.strip()
    return [
        ResearchGap(
            gap_id="swot_regulatory_compliance",
            topic="regulatory compliance and legal risks",
            description="Regulatory, licensing, privacy, or compliance requirements.",
            claim_category="regulatory_risk",
            keywords=[
                "regulation",
                "regulatory",
                "compliance",
                "license",
                "legal",
                "policy",
                "privacy",
                "law",
            ],
            query_hint=f"regulatory compliance requirements risks {geo}"[:300].strip(),
            priority=1,
        ),
        ResearchGap(
            gap_id="swot_adoption_barriers",
            topic="customer adoption barriers and market threats",
            description="Customer switching costs, adoption friction, or external market threats.",
            claim_category="adoption_barrier",
            keywords=[
                "barrier",
                "adoption",
                "churn",
                "switching",
                "resistance",
                "challenge",
                "risk",
                "threat",
            ],
            query_hint="adoption barriers challenges market risks",
            priority=2,
        ),
        ResearchGap(
            gap_id="swot_technology_risks",
            topic="technology and operational risks",
            description="Technical reliability, integration, security, or operational constraints.",
            claim_category="strategic_threat",
            keywords=[
                "technical",
                "integration",
                "security",
                "reliability",
                "infrastructure",
                "limitation",
                "outage",
            ],
            query_hint="technology risks operational challenges limitations",
            priority=3,
        ),
    ]


def build_mvp_research_gaps(
    *,
    idea: str,
    target_geography: str,
    target_customer: str | None,
) -> list[ResearchGap]:
    """Define targeted research gaps for Agent 05 (MVP Recommendation)."""
    customer_hint = (
        f" {target_customer.strip()}" if target_customer and target_customer.strip() else ""
    )
    return [
        ResearchGap(
            gap_id="mvp_customer_pain_workflows",
            topic="customer pain points and must-have workflow capabilities",
            description="Evidence on urgent customer pain points and core workflow expectations.",
            claim_category="customer_pain_point",
            keywords=[
                "pain point",
                "workflow",
                "manual",
                "feature",
                "must-have",
                "frustration",
                "bottleneck",
            ],
            query_hint=(
                f"customer pain points essential features workflow{customer_hint}"[:300].strip()
            ),
            priority=1,
        ),
        ResearchGap(
            gap_id="mvp_technical_feasibility",
            topic="technical feasibility and implementation constraints",
            description="APIs, integrations, infrastructure requirements, or build constraints.",
            claim_category="technical_feasibility",
            keywords=[
                "api",
                "integration",
                "feasibility",
                "architecture",
                "implementation",
                "stack",
                "infrastructure",
            ],
            query_hint="technical requirements API integration implementation constraints",
            priority=2,
        ),
        ResearchGap(
            gap_id="mvp_existing_alternatives",
            topic="existing alternative solutions and feature benchmarks",
            description=(
                "How target customers currently solve the problem and baseline expectations."
            ),
            claim_category="competitor_offering",
            keywords=[
                "alternative",
                "spreadsheet",
                "software",
                "platform",
                "tool",
                "pricing",
                "plan",
            ],
            query_hint=(
                f"existing software alternatives features pricing{customer_hint}"[:300].strip()
            ),
            priority=3,
        ),
    ]


def build_gtm_research_gaps(
    *,
    idea: str,
    target_geography: str,
    target_customer: str | None,
) -> list[ResearchGap]:
    """Define targeted research gaps for Agent 06 (Go-to-Market Strategy)."""
    geo = target_geography.strip()
    customer_hint = (
        f" {target_customer.strip()}" if target_customer and target_customer.strip() else ""
    )
    return [
        ResearchGap(
            gap_id="gtm_acquisition_distribution",
            topic="customer acquisition and distribution channels",
            description="Effective acquisition channels, partnerships, and buying behaviour.",
            claim_category="gtm_channel",
            keywords=[
                "channel",
                "acquisition",
                "distribution",
                "partnership",
                "buying",
                "sales",
                "marketing",
                "go-to-market",
            ],
            query_hint=(
                f"customer acquisition distribution channels partnerships{customer_hint} {geo}"[
                    :300
                ].strip()
            ),
            priority=1,
        ),
        ResearchGap(
            gap_id="gtm_pricing_benchmarks",
            topic="pricing benchmarks and willingness to pay",
            description="Observed pricing tiers, subscription norms, or willingness to pay.",
            claim_category="pricing_benchmark",
            keywords=[
                "pricing",
                "price",
                "subscription",
                "arpu",
                "plan",
                "cost",
                "willingness to pay",
                "fee",
            ],
            query_hint=f"pricing benchmarks subscription cost{customer_hint} {geo}"[:300].strip(),
            priority=2,
        ),
        ResearchGap(
            gap_id="gtm_market_entry_constraints",
            topic="geographic market-entry and regulatory constraints",
            description="Local launch constraints, procurement norms, or market-entry barriers.",
            claim_category="partnership_or_distribution",
            keywords=[
                "market entry",
                "launch",
                "procurement",
                "compliance",
                "localization",
                "distribution",
            ],
            query_hint=f"market entry barriers launch strategy {geo}"[:300].strip(),
            priority=3,
        ),
    ]


# ---------------------------------------------------------------------------
# Shared Research Service
# ---------------------------------------------------------------------------


class SharedResearchService:
    """Reusable research service wrapping existing sync or async Tavily providers.

    Enforces:
    - Evidence reuse before new searches.
    - Bounded query and round counts.
    - Workflow deadline / budget checks.
    - Canonical URL normalization and canonical source ID reuse (`csrc_...`).
    - Source reliability classification via existing `classify_source_reliability()`.
    - Syndicated / near-duplicate content detection via existing `near_duplicate()`.
    - Secret-free, machine-readable `AgentResearchDiagnostics`.
    """

    def __init__(
        self,
        *,
        sync_provider: Any | None = None,
        async_provider: Any | None = None,
        default_max_queries: int = DEFAULT_MAX_QUERIES,
        default_max_results_per_query: int = DEFAULT_MAX_RESULTS_PER_QUERY,
        default_max_rounds: int = DEFAULT_MAX_ROUNDS,
    ) -> None:
        self._sync_provider = sync_provider
        self._async_provider = async_provider
        self._default_max_queries = default_max_queries
        self._default_max_results_per_query = default_max_results_per_query
        self._default_max_rounds = default_max_rounds

    @property
    def has_provider(self) -> bool:
        return self._sync_provider is not None or self._async_provider is not None

    @property
    def is_demo_provider(self) -> bool:
        provider = self._sync_provider or self._async_provider
        inner = getattr(provider, "_provider", provider)
        return bool(getattr(inner, "is_demo_provider", False))

    def _active_provider(self) -> Any:
        if self._sync_provider is not None:
            return self._sync_provider
        if self._async_provider is not None:
            return self._async_provider
        return TavilyProvider()

    def _effective_remaining_budget(self, request: SharedResearchRequest) -> float | None:
        wf_budget = remaining_llm_budget()
        req_budget = request.remaining_budget_seconds
        if wf_budget is not None and req_budget is not None:
            return min(wf_budget, req_budget)
        return wf_budget if wf_budget is not None else req_budget

    def _has_budget_for_query(self, request: SharedResearchRequest) -> bool:
        remaining = self._effective_remaining_budget(request)
        if remaining is None:
            return True
        return remaining >= MIN_SEARCH_BUDGET_MARGIN_SECONDS

    def _run_sync_query(
        self,
        planned: PlannedResearchQuery,
        *,
        max_results: int,
    ) -> list[TavilySearchItem]:
        provider = self._sync_provider
        if provider is None:
            raise TavilyConfigError("No synchronous search provider configured.")
        return list(
            provider.search(
                planned.query,
                max_results=max_results,
            )
        )

    async def _run_async_query(
        self,
        planned: PlannedResearchQuery,
        *,
        max_results: int,
    ) -> list[TavilySearchItem]:
        if self._async_provider is not None:
            raw_results: list[SearchResult] = await self._async_provider.search(
                planned.query,
                ResearchCategory.MARKET_TRENDS,
                planned.round_number,
            )
            converted: list[TavilySearchItem] = []
            for item in raw_results[:max_results]:
                converted.append(
                    TavilySearchItem(
                        title=item.title or "",
                        url=item.url or "",
                        content=item.snippet or item.text or "",
                        relevance_score=item.provider_score,
                        published_date=(
                            item.published_at.isoformat() if item.published_at else None
                        ),
                        domain=item.domain or _extract_domain(item.url or ""),
                    )
                )
            return converted
        if self._sync_provider is not None:
            return await asyncio.to_thread(
                self._run_sync_query, planned, max_results=max_results
            )
        raise TavilyConfigError("No search provider configured.")

    def _process_query_items(
        self,
        *,
        request: SharedResearchRequest,
        planned: PlannedResearchQuery,
        items: Sequence[TavilySearchItem],
        existing_by_canonical_url: dict[str, CanonicalSourceRecord],
        new_by_canonical_url: dict[str, CanonicalSourceRecord],
        updated_existing_by_id: dict[str, CanonicalSourceRecord],
        seen_snippet_texts: list[str],
        discovered_claims: list[CanonicalClaim],
        seen_claim_ids: set[str],
        rejected_results: list[RejectedResearchResult],
        source_counter: list[int],
    ) -> tuple[int, int, int, int, int, list[str]]:
        """Normalize, deduplicate, classify, and index results from one query.

        Returns:
            (retained, extracted_new, duplicates_skipped, rejected, relevant, rejection_reasons)
        """
        allow_demo = request.allow_demo_urls or self.is_demo_provider
        retained = 0
        extracted_new = 0
        duplicates_skipped = 0
        rejected = 0
        relevant = 0
        rejection_reasons: list[str] = []

        for item in items:
            title = (item.title or "").strip()
            url = (item.url or "").strip()
            content = (item.content or "").strip()
            canonical_url, reject_reason = _validate_raw_item(
                title=title,
                url=url,
                content=content,
                relevance_score=item.relevance_score,
                min_content_length=request.min_content_length,
                min_relevance_score=request.min_relevance_score,
                allow_demo_urls=allow_demo,
            )
            if reject_reason is not None or canonical_url is None:
                rejected += 1
                reason_label = reject_reason or "invalid_result"
                if reason_label not in rejection_reasons:
                    rejection_reasons.append(reason_label)
                rejected_results.append(
                    RejectedResearchResult(
                        url=url or None,
                        title=title or None,
                        query=planned.query,
                        reason=reason_label,
                    )
                )
                continue

            relevant += 1
            source_counter[0] += 1
            orig_id = f"{request.agent_id}_src_{source_counter[0]:03d}"

            # 1. Check if already in existing Phase 1 / shared registry (reuse canonical ID!).
            existing = existing_by_canonical_url.get(canonical_url)
            if existing is not None:
                duplicates_skipped += 1
                retained += 1
                updated = updated_existing_by_id.get(existing.canonical_source_id)
                if updated is None:
                    updated = existing.model_copy(deep=True)
                # Record this agent's attribution/query without creating a duplicate source.
                already_has_origin = any(
                    o.agent == request.agent_id and o.original_url == url
                    for o in updated.origins
                )
                if not already_has_origin:
                    updated.origins.append(
                        SourceOriginRef(
                            agent=request.agent_id,
                            original_source_id=orig_id,
                            original_url=url,
                            queries=[planned.query],
                            categories=[planned.category],
                        )
                    )
                    updated.duplicate_count = max(0, len(updated.origins) - 1)
                    updated.original_source_ids = [
                        f"{o.agent}:{o.original_source_id}" for o in updated.origins
                    ]
                    updated.contributing_agents = list(
                        dict.fromkeys(o.agent for o in updated.origins)
                    )
                updated_existing_by_id[existing.canonical_source_id] = updated
                continue

            # 2. Check if already discovered in an earlier query of this run.
            already_new = new_by_canonical_url.get(canonical_url)
            if already_new is not None:
                duplicates_skipped += 1
                if planned.query not in already_new.origins[0].queries:
                    already_new.origins[0].queries.append(planned.query)
                if planned.category not in already_new.origins[0].categories:
                    already_new.origins[0].categories.append(planned.category)
                continue

            # 3. Check for syndicated / near-duplicate content across different URLs.
            if any(near_duplicate(existing_txt, content) for existing_txt in seen_snippet_texts):
                duplicates_skipped += 1
                rejected += 1
                if "syndicated_near_duplicate" not in rejection_reasons:
                    rejection_reasons.append("syndicated_near_duplicate")
                rejected_results.append(
                    RejectedResearchResult(
                        url=url,
                        title=title,
                        query=planned.query,
                        reason="syndicated_near_duplicate",
                    )
                )
                continue

            # 4. Build new CanonicalSourceRecord with deterministic canonical ID & reliability.
            csrc_id = make_canonical_source_id(canonical_url)
            domain = item.domain or _extract_domain(url)
            publisher, reliability, _note = classify_source_reliability(domain)
            snippet_text = content[:2000]
            seen_snippet_texts.append(snippet_text)

            origin_ref = SourceOriginRef(
                agent=request.agent_id,
                original_source_id=orig_id,
                original_url=url,
                queries=[planned.query],
                categories=[planned.category],
            )
            source_record = CanonicalSourceRecord(
                canonical_source_id=csrc_id,
                canonical_url=canonical_url,
                url=url,
                title=title[:500] if title else None,
                domain=domain,
                publisher=publisher,
                published_date=item.published_date,
                reliability=reliability,
                snippets=[
                    SourceSnippetRecord(
                        agent=request.agent_id,
                        original_source_id=orig_id,
                        text=snippet_text,
                        is_truncated=len(content) > 2000,
                    )
                ],
                origins=[origin_ref],
                duplicate_count=0,
                contributing_agents=[request.agent_id],
                original_source_ids=[f"{request.agent_id}:{orig_id}"],
            )
            new_by_canonical_url[canonical_url] = source_record
            retained += 1
            extracted_new += 1

            # 5. Associate a verbatim source-attributed CanonicalClaim for downstream grounding.
            # Only attribute factual claim geography when unambiguously supported by
            # the retrieved source passage/title; never stamp request.target_geography blindly.
            detected_geography = detect_explicit_geography(
                f"{title}\n{snippet_text}",
                target_geography=request.target_geography,
            )
            claim_id = make_claim_id(
                category=planned.claim_category,
                epistemic_type="source_attributed",
                subject=planned.category,
                text=snippet_text,
                geography=detected_geography,
            )
            if claim_id not in seen_claim_ids:
                seen_claim_ids.add(claim_id)
                discovered_claims.append(
                    CanonicalClaim(
                        claim_id=claim_id,
                        text=snippet_text,
                        category=planned.claim_category,
                        epistemic_type="source_attributed",
                        originating_agents=[request.agent_id],
                        subject=planned.category,
                        canonical_source_ids=[csrc_id],
                        original_source_ids=[f"{request.agent_id}:{orig_id}"],
                        supporting_excerpts=[
                            CanonicalExcerptRef(
                                canonical_source_id=csrc_id,
                                agent=request.agent_id,
                                original_source_id=orig_id,
                                original_url=url,
                                source_title=title[:500] if title else None,
                                excerpt=snippet_text,
                            )
                        ],
                        geography=detected_geography,
                    )
                )

        return (
            retained,
            extracted_new,
            duplicates_skipped,
            rejected,
            relevant,
            rejection_reasons,
        )

    def _prepare_state(
        self,
        request: SharedResearchRequest,
    ) -> tuple[
        list[CanonicalSourceRecord],
        list[ResearchGap],
        list[ResearchGap],
        list[GapCoverageAssessment],
        dict[str, CanonicalSourceRecord],
        list[str],
    ]:
        reused_sources, covered_gaps, uncovered_gaps, gap_assessments = (
            evaluate_gap_coverage_details(
                existing_sources=request.existing_sources,
                existing_claims=request.existing_claims,
                gaps=request.identified_gaps,
            )
        )
        existing_by_canonical_url: dict[str, CanonicalSourceRecord] = {}
        seen_snippet_texts: list[str] = []
        for src in request.existing_sources:
            existing_by_canonical_url[src.canonical_url] = src
            for snip in src.snippets:
                if snip.text:
                    seen_snippet_texts.append(snip.text)
        return (
            reused_sources,
            covered_gaps,
            uncovered_gaps,
            gap_assessments,
            existing_by_canonical_url,
            seen_snippet_texts,
        )

    def _finalize_result(
        self,
        *,
        request: SharedResearchRequest,
        provider_name: str,
        reused_sources: list[CanonicalSourceRecord],
        new_sources: list[CanonicalSourceRecord],
        updated_existing_sources: list[CanonicalSourceRecord],
        discovered_claims: list[CanonicalClaim],
        rejected_results: list[RejectedResearchResult],
        operations: list[ResearchOperationDiagnostic],
        queries_generated: list[str],
        results_retrieved: int,
        relevant_results: int,
        duplicate_sources_skipped: int,
        evidence_retained: int,
        evidence_rejected: int,
        rejection_reasons: list[str],
        rounds_performed: int,
        budget_consumed: int,
        errors: list[str],
        stop_reason: str,
        research_status: ResearchRunStatus,
        gaps_addressed: list[str],
        remaining_gaps: list[str],
        gap_assessments: list[GapCoverageAssessment],
        started_perf: float,
    ) -> SharedResearchResult:
        total_duration_ms = max(0, round((time.perf_counter() - started_perf) * 1000))
        reused_ids = _dedupe_preserve_order(
            [
                *(s.canonical_source_id for s in reused_sources),
                *(s.canonical_source_id for s in updated_existing_sources),
            ]
        )
        gap_reasons = {ga.gap_id: ga.reason for ga in gap_assessments}
        diagnostics = AgentResearchDiagnostics(
            agent=request.agent_id,
            research_enabled=True,
            research_availability="available",
            availability_note=None,
            operations=operations,
            research_requested=True,
            research_objective=request.research_objective,
            research_status=research_status,
            queries_generated=queries_generated,
            search_provider=provider_name,
            results_retrieved=results_retrieved,
            relevant_results=relevant_results,
            existing_evidence_reused=len(reused_ids),
            reused_source_ids=reused_ids,
            new_sources_discovered=len(new_sources),
            duplicate_sources_skipped=duplicate_sources_skipped,
            evidence_retained=evidence_retained,
            evidence_rejected=evidence_rejected,
            rejection_reasons=_dedupe_preserve_order(rejection_reasons),
            research_rounds_performed=rounds_performed,
            research_budget_consumed=budget_consumed,
            total_duration_ms=total_duration_ms,
            provider_errors=_dedupe_preserve_order(errors),
            stop_reason=stop_reason,
            identified_gaps=[g.gap_id for g in request.identified_gaps],
            remaining_gaps=list(remaining_gaps),
            gap_coverage_reasons=gap_reasons,
            requested_geography=request.target_geography,
        )
        return SharedResearchResult(
            agent_id=request.agent_id,
            research_status=research_status,
            reused_sources=reused_sources,
            reused_source_ids=reused_ids,
            new_sources=new_sources,
            updated_existing_sources=updated_existing_sources,
            discovered_claims=discovered_claims,
            rejected_results=rejected_results,
            gaps_addressed=gaps_addressed,
            remaining_gaps=remaining_gaps,
            gap_assessments=gap_assessments,
            diagnostics=diagnostics,
            errors=_dedupe_preserve_order(errors),
        )

    def research(self, request: SharedResearchRequest) -> SharedResearchResult:
        """Execute bounded, evidence-reuse-first research synchronously."""
        started_perf = time.perf_counter()
        provider = self._active_provider()
        provider_name = _resolve_provider_name(provider)
        timeout_seconds = _resolve_provider_timeout_seconds(provider)

        (
            reused_sources,
            covered_gaps,
            uncovered_gaps,
            gap_assessments,
            existing_by_canonical_url,
            seen_snippet_texts,
        ) = self._prepare_state(request)

        max_queries = min(request.max_queries, self._default_max_queries)
        max_results = min(request.max_results_per_query, self._default_max_results_per_query)
        max_rounds = min(request.max_rounds, self._default_max_rounds)

        # Evidence reuse before new research: if all gaps are already covered and no
        # explicit candidate queries were requested, skip external search completely.
        if not uncovered_gaps and not request.candidate_queries:
            return self._finalize_result(
                request=request,
                provider_name=provider_name,
                reused_sources=reused_sources,
                new_sources=[],
                updated_existing_sources=[],
                discovered_claims=[],
                rejected_results=[],
                operations=[],
                queries_generated=[],
                results_retrieved=0,
                relevant_results=0,
                duplicate_sources_skipped=0,
                evidence_retained=len(reused_sources),
                evidence_rejected=0,
                rejection_reasons=[],
                rounds_performed=0,
                budget_consumed=0,
                errors=[],
                stop_reason="sufficient_existing_evidence",
                research_status="reused_only",
                gaps_addressed=[g.gap_id for g in covered_gaps],
                remaining_gaps=[],
                gap_assessments=gap_assessments,
                started_perf=started_perf,
            )

        if max_queries <= 0:
            return self._finalize_result(
                request=request,
                provider_name=provider_name,
                reused_sources=reused_sources,
                new_sources=[],
                updated_existing_sources=[],
                discovered_claims=[],
                rejected_results=[],
                operations=[],
                queries_generated=[],
                results_retrieved=0,
                relevant_results=0,
                duplicate_sources_skipped=0,
                evidence_retained=len(reused_sources),
                evidence_rejected=0,
                rejection_reasons=[],
                rounds_performed=0,
                budget_consumed=0,
                errors=[],
                stop_reason="zero_query_budget",
                research_status="skipped",
                gaps_addressed=[g.gap_id for g in covered_gaps],
                remaining_gaps=[g.gap_id for g in uncovered_gaps],
                gap_assessments=gap_assessments,
                started_perf=started_perf,
            )

        new_by_canonical_url: dict[str, CanonicalSourceRecord] = {}
        updated_existing_by_id: dict[str, CanonicalSourceRecord] = {}
        discovered_claims: list[CanonicalClaim] = []
        seen_claim_ids = {c.claim_id for c in request.existing_claims}
        rejected_results: list[RejectedResearchResult] = []
        operations: list[ResearchOperationDiagnostic] = []
        queries_generated: list[str] = []
        already_run: set[str] = set()
        errors: list[str] = []
        all_rejection_reasons: list[str] = []
        source_counter = [0]

        results_retrieved = 0
        relevant_results = 0
        duplicate_sources_skipped = 0
        evidence_retained = 0
        evidence_rejected = 0
        budget_consumed = 0
        rounds_performed = 0
        successful_queries = 0
        failed_queries = 0
        addressed_gap_ids: set[str] = {g.gap_id for g in covered_gaps}
        stop_reason = "completed_planned_queries"
        budget_exhausted = False
        fatal_error_hit = False

        for round_num in range(1, max_rounds + 1):
            remaining_query_budget = max_queries - budget_consumed
            if remaining_query_budget <= 0:
                stop_reason = "query_budget_exhausted"
                break
            if not self._has_budget_for_query(request):
                stop_reason = "workflow_budget_exhausted"
                budget_exhausted = True
                break

            still_uncovered = [
                g for g in uncovered_gaps if g.gap_id not in addressed_gap_ids
            ]
            if round_num == 1 and request.candidate_queries:
                round_queries = list(request.candidate_queries[:remaining_query_budget])
            else:
                if not still_uncovered:
                    stop_reason = "all_gaps_addressed"
                    break
                round_queries = plan_gap_queries(
                    idea=request.idea,
                    target_geography=request.target_geography,
                    target_customer=request.target_customer,
                    gaps=still_uncovered,
                    max_queries=remaining_query_budget,
                    round_number=round_num,
                    already_run_queries=already_run,
                )
            if not round_queries:
                stop_reason = "no_additional_queries"
                break

            rounds_performed += 1
            for planned in round_queries:
                if not self._has_budget_for_query(request):
                    stop_reason = "workflow_budget_exhausted"
                    budget_exhausted = True
                    break
                already_run.add(planned.query)
                queries_generated.append(planned.query)
                budget_consumed += 1
                q_started = time.perf_counter()
                try:
                    items = self._run_sync_query(planned, max_results=max_results)
                except Exception as exc:  # noqa: BLE001
                    q_ms = max(0, round((time.perf_counter() - q_started) * 1000))
                    err_type, err_msg, timed_out, is_fatal = _classify_search_error(exc)
                    failed_queries += 1
                    errors.append(f"{err_type}: {err_msg}")
                    all_rejection_reasons.append(err_type)
                    operations.append(
                        ResearchOperationDiagnostic(
                            query=planned.query,
                            research_category=planned.category,
                            search_provider=provider_name,
                            rejection_or_failure_reasons=[err_type],
                            provider_error_type=err_type,
                            provider_error_message=err_msg,
                            timed_out=timed_out,
                            timeout_seconds=timeout_seconds,
                            retry_count=0,
                            duration_ms=q_ms,
                        )
                    )
                    if is_fatal:
                        fatal_error_hit = True
                        stop_reason = f"fatal_{err_type}"
                        break
                    continue

                q_ms = max(0, round((time.perf_counter() - q_started) * 1000))
                successful_queries += 1
                results_retrieved += len(items)
                (
                    q_retained,
                    q_extracted,
                    q_dups,
                    q_rejected,
                    q_relevant,
                    q_reasons,
                ) = self._process_query_items(
                    request=request,
                    planned=planned,
                    items=items,
                    existing_by_canonical_url=existing_by_canonical_url,
                    new_by_canonical_url=new_by_canonical_url,
                    updated_existing_by_id=updated_existing_by_id,
                    seen_snippet_texts=seen_snippet_texts,
                    discovered_claims=discovered_claims,
                    seen_claim_ids=seen_claim_ids,
                    rejected_results=rejected_results,
                    source_counter=source_counter,
                )
                relevant_results += q_relevant
                duplicate_sources_skipped += q_dups
                evidence_retained += q_retained
                evidence_rejected += q_rejected
                all_rejection_reasons.extend(q_reasons)
                if q_retained > 0 and planned.gap_id:
                    addressed_gap_ids.add(planned.gap_id)

                operations.append(
                    ResearchOperationDiagnostic(
                        query=planned.query,
                        research_category=planned.category,
                        search_provider=provider_name,
                        results_retrieved=len(items),
                        results_retained=q_retained,
                        sources_extracted=q_extracted,
                        sources_rejected=q_rejected,
                        rejection_or_failure_reasons=q_reasons,
                        timed_out=False,
                        timeout_seconds=timeout_seconds,
                        retry_count=0,
                        duration_ms=q_ms,
                    )
                )

            if fatal_error_hit or budget_exhausted:
                break
            # Stop after round 1 if we already gathered useful new sources or covered all gaps.
            if new_by_canonical_url and all(
                g.gap_id in addressed_gap_ids for g in uncovered_gaps
            ):
                stop_reason = "all_gaps_addressed"
                break

        remaining_gap_ids = [
            g.gap_id for g in request.identified_gaps if g.gap_id not in addressed_gap_ids
        ]
        if budget_exhausted and successful_queries == 0:
            research_status: ResearchRunStatus = "budget_exhausted"
        elif failed_queries > 0 and successful_queries == 0:
            research_status = "failed"
        elif failed_queries > 0 or budget_exhausted:
            research_status = "partial"
        else:
            research_status = "completed"

        return self._finalize_result(
            request=request,
            provider_name=provider_name,
            reused_sources=reused_sources,
            new_sources=list(new_by_canonical_url.values()),
            updated_existing_sources=list(updated_existing_by_id.values()),
            discovered_claims=discovered_claims,
            rejected_results=rejected_results,
            operations=operations,
            queries_generated=queries_generated,
            results_retrieved=results_retrieved,
            relevant_results=relevant_results,
            duplicate_sources_skipped=duplicate_sources_skipped,
            evidence_retained=evidence_retained,
            evidence_rejected=evidence_rejected,
            rejection_reasons=all_rejection_reasons,
            rounds_performed=rounds_performed,
            budget_consumed=budget_consumed,
            errors=errors,
            stop_reason=stop_reason,
            research_status=research_status,
            gaps_addressed=sorted(addressed_gap_ids),
            remaining_gaps=remaining_gap_ids,
            gap_assessments=gap_assessments,
            started_perf=started_perf,
        )

    async def aresearch(self, request: SharedResearchRequest) -> SharedResearchResult:
        """Execute bounded, evidence-reuse-first research asynchronously."""
        started_perf = time.perf_counter()
        provider = self._active_provider()
        provider_name = _resolve_provider_name(provider)
        timeout_seconds = _resolve_provider_timeout_seconds(provider)

        (
            reused_sources,
            covered_gaps,
            uncovered_gaps,
            gap_assessments,
            existing_by_canonical_url,
            seen_snippet_texts,
        ) = self._prepare_state(request)

        max_queries = min(request.max_queries, self._default_max_queries)
        max_results = min(request.max_results_per_query, self._default_max_results_per_query)
        max_rounds = min(request.max_rounds, self._default_max_rounds)

        if not uncovered_gaps and not request.candidate_queries:
            return self._finalize_result(
                request=request,
                provider_name=provider_name,
                reused_sources=reused_sources,
                new_sources=[],
                updated_existing_sources=[],
                discovered_claims=[],
                rejected_results=[],
                operations=[],
                queries_generated=[],
                results_retrieved=0,
                relevant_results=0,
                duplicate_sources_skipped=0,
                evidence_retained=len(reused_sources),
                evidence_rejected=0,
                rejection_reasons=[],
                rounds_performed=0,
                budget_consumed=0,
                errors=[],
                stop_reason="sufficient_existing_evidence",
                research_status="reused_only",
                gaps_addressed=[g.gap_id for g in covered_gaps],
                remaining_gaps=[],
                gap_assessments=gap_assessments,
                started_perf=started_perf,
            )

        if max_queries <= 0:
            return self._finalize_result(
                request=request,
                provider_name=provider_name,
                reused_sources=reused_sources,
                new_sources=[],
                updated_existing_sources=[],
                discovered_claims=[],
                rejected_results=[],
                operations=[],
                queries_generated=[],
                results_retrieved=0,
                relevant_results=0,
                duplicate_sources_skipped=0,
                evidence_retained=len(reused_sources),
                evidence_rejected=0,
                rejection_reasons=[],
                rounds_performed=0,
                budget_consumed=0,
                errors=[],
                stop_reason="zero_query_budget",
                research_status="skipped",
                gaps_addressed=[g.gap_id for g in covered_gaps],
                remaining_gaps=[g.gap_id for g in uncovered_gaps],
                gap_assessments=gap_assessments,
                started_perf=started_perf,
            )

        new_by_canonical_url: dict[str, CanonicalSourceRecord] = {}
        updated_existing_by_id: dict[str, CanonicalSourceRecord] = {}
        discovered_claims: list[CanonicalClaim] = []
        seen_claim_ids = {c.claim_id for c in request.existing_claims}
        rejected_results: list[RejectedResearchResult] = []
        operations: list[ResearchOperationDiagnostic] = []
        queries_generated: list[str] = []
        already_run: set[str] = set()
        errors: list[str] = []
        all_rejection_reasons: list[str] = []
        source_counter = [0]

        results_retrieved = 0
        relevant_results = 0
        duplicate_sources_skipped = 0
        evidence_retained = 0
        evidence_rejected = 0
        budget_consumed = 0
        rounds_performed = 0
        successful_queries = 0
        failed_queries = 0
        addressed_gap_ids: set[str] = {g.gap_id for g in covered_gaps}
        stop_reason = "completed_planned_queries"
        budget_exhausted = False
        fatal_error_hit = False

        for round_num in range(1, max_rounds + 1):
            remaining_query_budget = max_queries - budget_consumed
            if remaining_query_budget <= 0:
                stop_reason = "query_budget_exhausted"
                break
            if not self._has_budget_for_query(request):
                stop_reason = "workflow_budget_exhausted"
                budget_exhausted = True
                break

            still_uncovered = [
                g for g in uncovered_gaps if g.gap_id not in addressed_gap_ids
            ]
            if round_num == 1 and request.candidate_queries:
                round_queries = list(request.candidate_queries[:remaining_query_budget])
            else:
                if not still_uncovered:
                    stop_reason = "all_gaps_addressed"
                    break
                round_queries = plan_gap_queries(
                    idea=request.idea,
                    target_geography=request.target_geography,
                    target_customer=request.target_customer,
                    gaps=still_uncovered,
                    max_queries=remaining_query_budget,
                    round_number=round_num,
                    already_run_queries=already_run,
                )
            if not round_queries:
                stop_reason = "no_additional_queries"
                break

            rounds_performed += 1
            for planned in round_queries:
                if not self._has_budget_for_query(request):
                    stop_reason = "workflow_budget_exhausted"
                    budget_exhausted = True
                    break
                already_run.add(planned.query)
                queries_generated.append(planned.query)
                budget_consumed += 1
                q_started = time.perf_counter()
                try:
                    items = await self._run_async_query(planned, max_results=max_results)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    q_ms = max(0, round((time.perf_counter() - q_started) * 1000))
                    err_type, err_msg, timed_out, is_fatal = _classify_search_error(exc)
                    failed_queries += 1
                    errors.append(f"{err_type}: {err_msg}")
                    all_rejection_reasons.append(err_type)
                    operations.append(
                        ResearchOperationDiagnostic(
                            query=planned.query,
                            research_category=planned.category,
                            search_provider=provider_name,
                            rejection_or_failure_reasons=[err_type],
                            provider_error_type=err_type,
                            provider_error_message=err_msg,
                            timed_out=timed_out,
                            timeout_seconds=timeout_seconds,
                            retry_count=0,
                            duration_ms=q_ms,
                        )
                    )
                    if is_fatal:
                        fatal_error_hit = True
                        stop_reason = f"fatal_{err_type}"
                        break
                    continue

                q_ms = max(0, round((time.perf_counter() - q_started) * 1000))
                successful_queries += 1
                results_retrieved += len(items)
                (
                    q_retained,
                    q_extracted,
                    q_dups,
                    q_rejected,
                    q_relevant,
                    q_reasons,
                ) = self._process_query_items(
                    request=request,
                    planned=planned,
                    items=items,
                    existing_by_canonical_url=existing_by_canonical_url,
                    new_by_canonical_url=new_by_canonical_url,
                    updated_existing_by_id=updated_existing_by_id,
                    seen_snippet_texts=seen_snippet_texts,
                    discovered_claims=discovered_claims,
                    seen_claim_ids=seen_claim_ids,
                    rejected_results=rejected_results,
                    source_counter=source_counter,
                )
                relevant_results += q_relevant
                duplicate_sources_skipped += q_dups
                evidence_retained += q_retained
                evidence_rejected += q_rejected
                all_rejection_reasons.extend(q_reasons)
                if q_retained > 0 and planned.gap_id:
                    addressed_gap_ids.add(planned.gap_id)

                operations.append(
                    ResearchOperationDiagnostic(
                        query=planned.query,
                        research_category=planned.category,
                        search_provider=provider_name,
                        results_retrieved=len(items),
                        results_retained=q_retained,
                        sources_extracted=q_extracted,
                        sources_rejected=q_rejected,
                        rejection_or_failure_reasons=q_reasons,
                        timed_out=False,
                        timeout_seconds=timeout_seconds,
                        retry_count=0,
                        duration_ms=q_ms,
                    )
                )

            if fatal_error_hit or budget_exhausted:
                break
            if new_by_canonical_url and all(
                g.gap_id in addressed_gap_ids for g in uncovered_gaps
            ):
                stop_reason = "all_gaps_addressed"
                break

        remaining_gap_ids = [
            g.gap_id for g in request.identified_gaps if g.gap_id not in addressed_gap_ids
        ]
        if budget_exhausted and successful_queries == 0:
            research_status: ResearchRunStatus = "budget_exhausted"
        elif failed_queries > 0 and successful_queries == 0:
            research_status = "failed"
        elif failed_queries > 0 or budget_exhausted:
            research_status = "partial"
        else:
            research_status = "completed"

        return self._finalize_result(
            request=request,
            provider_name=provider_name,
            reused_sources=reused_sources,
            new_sources=list(new_by_canonical_url.values()),
            updated_existing_sources=list(updated_existing_by_id.values()),
            discovered_claims=discovered_claims,
            rejected_results=rejected_results,
            operations=operations,
            queries_generated=queries_generated,
            results_retrieved=results_retrieved,
            relevant_results=relevant_results,
            duplicate_sources_skipped=duplicate_sources_skipped,
            evidence_retained=evidence_retained,
            evidence_rejected=evidence_rejected,
            rejection_reasons=all_rejection_reasons,
            rounds_performed=rounds_performed,
            budget_consumed=budget_consumed,
            errors=errors,
            stop_reason=stop_reason,
            research_status=research_status,
            gaps_addressed=sorted(addressed_gap_ids),
            remaining_gaps=remaining_gap_ids,
            gap_assessments=gap_assessments,
            started_perf=started_perf,
        )


# ---------------------------------------------------------------------------
# Pure Non-Mutating Bundle & Phase 2 Input Augmentation Helpers
# ---------------------------------------------------------------------------


def merge_supplemental_research_into_bundle(
    bundle: AggregatedResearchBundle,
    records: Sequence[SupplementalResearchRecord | SharedResearchResult],
) -> AggregatedResearchBundle:
    """Return a fresh `AggregatedResearchBundle` incorporating supplemental research.

    Preserves all existing Phase 1 canonical sources, IDs, claims, conflicts, and
    provenance without mutating `bundle`. Deduplicates newly discovered sources by
    `canonical_source_id` / `canonical_url` across multiple Phase 2 agents so parallel
    agents never create duplicate canonical entries.
    """
    if not records:
        return bundle

    has_any_changes = any(
        bool(r.new_sources or r.updated_existing_sources or r.discovered_claims)
        for r in records
    )
    if not has_any_changes:
        return bundle

    merged = bundle.model_copy(deep=True)
    sources_by_id: dict[str, CanonicalSourceRecord] = {
        s.canonical_source_id: s for s in merged.canonical_sources
    }
    sources_by_url: dict[str, CanonicalSourceRecord] = {
        s.canonical_url: s for s in merged.canonical_sources
    }
    origin_map: dict[str, str] = dict(merged.canonical_source_id_by_origin)
    claims_by_id: dict[str, CanonicalClaim] = {c.claim_id: c for c in merged.claims}

    def _merge_source(incoming: CanonicalSourceRecord) -> str:
        existing = sources_by_id.get(incoming.canonical_source_id) or sources_by_url.get(
            incoming.canonical_url
        )
        if existing is None:
            copied = incoming.model_copy(deep=True)
            merged.canonical_sources.append(copied)
            sources_by_id[copied.canonical_source_id] = copied
            sources_by_url[copied.canonical_url] = copied
            for orig_key in copied.original_source_ids:
                origin_map[orig_key] = copied.canonical_source_id
            return copied.canonical_source_id

        # Merge origins & snippets into existing canonical source without duplicating ID.
        existing_origin_keys = {
            f"{o.agent}:{o.original_source_id}" for o in existing.origins
        }
        for origin in incoming.origins:
            key = f"{origin.agent}:{origin.original_source_id}"
            if key not in existing_origin_keys:
                existing.origins.append(origin.model_copy(deep=True))
                existing_origin_keys.add(key)
        existing.duplicate_count = max(0, len(existing.origins) - 1)
        existing.original_source_ids = [
            f"{o.agent}:{o.original_source_id}" for o in existing.origins
        ]
        existing.contributing_agents = list(
            dict.fromkeys(o.agent for o in existing.origins)
        )
        existing_snips = {
            (s.agent, s.text.strip().casefold()) for s in existing.snippets
        }
        for snip in incoming.snippets:
            sig = (snip.agent, snip.text.strip().casefold())
            if sig not in existing_snips:
                existing.snippets.append(snip.model_copy(deep=True))
                existing_snips.add(sig)
        for orig_key in existing.original_source_ids:
            origin_map[orig_key] = existing.canonical_source_id
        return existing.canonical_source_id

    for record in records:
        id_remap: dict[str, str] = {}
        for upd in record.updated_existing_sources:
            id_remap[upd.canonical_source_id] = _merge_source(upd)
        for new_src in record.new_sources:
            id_remap[new_src.canonical_source_id] = _merge_source(new_src)
        for claim in record.discovered_claims:
            remapped_claim = claim.model_copy(deep=True)
            remapped_claim.canonical_source_ids = _dedupe_preserve_order(
                [id_remap.get(sid, sid) for sid in remapped_claim.canonical_source_ids]
            )
            for ref in remapped_claim.supporting_excerpts:
                ref.canonical_source_id = id_remap.get(
                    ref.canonical_source_id, ref.canonical_source_id
                )
            existing_claim = claims_by_id.get(remapped_claim.claim_id)
            if existing_claim is not None:
                # Merge provenance into existing canonical claim without duplicating it.
                for agent_id in remapped_claim.originating_agents:
                    if agent_id not in existing_claim.originating_agents:
                        existing_claim.originating_agents.append(agent_id)
                existing_claim.canonical_source_ids = _dedupe_preserve_order(
                    [
                        *existing_claim.canonical_source_ids,
                        *remapped_claim.canonical_source_ids,
                    ]
                )
                existing_claim.original_source_ids = _dedupe_preserve_order(
                    [
                        *existing_claim.original_source_ids,
                        *remapped_claim.original_source_ids,
                    ]
                )
                existing_excerpt_keys = {
                    (ref.canonical_source_id, ref.agent, ref.original_source_id)
                    for ref in existing_claim.supporting_excerpts
                }
                for ref in remapped_claim.supporting_excerpts:
                    key = (ref.canonical_source_id, ref.agent, ref.original_source_id)
                    if key not in existing_excerpt_keys:
                        existing_claim.supporting_excerpts.append(ref)
                        existing_excerpt_keys.add(key)
                continue
            merged.claims.append(remapped_claim)
            claims_by_id[remapped_claim.claim_id] = remapped_claim

    merged.canonical_source_id_by_origin = origin_map
    merged.summary.canonical_source_count = len(merged.canonical_sources)
    merged.summary.total_claim_count = len(merged.claims)
    if merged.canonical_sources or merged.claims:
        merged.summary.usable_for_strategic_analysis = True
    return merged


def augment_phase2_research_input(
    research_input: Phase2ResearchInput,
    result: SharedResearchResult,
) -> Phase2ResearchInput:
    """Return a new `Phase2ResearchInput` with supplemental research merged into its bundle."""
    if not (result.new_sources or result.updated_existing_sources or result.discovered_claims):
        return research_input
    merged_bundle = merge_supplemental_research_into_bundle(
        research_input.aggregated_research,
        [result],
    )
    return build_phase2_research_input(
        submission=research_input.submission,
        aggregated_research=merged_bundle,
        shared_context=research_input.shared_context,
    )


__all__ = [
    "DEFAULT_MAX_QUERIES",
    "DEFAULT_MAX_RESULTS_PER_QUERY",
    "DEFAULT_MAX_ROUNDS",
    "GapCoverageAssessment",
    "PlannedResearchQuery",
    "RejectedResearchResult",
    "ResearchGap",
    "ResearchRunStatus",
    "SharedResearchRequest",
    "SharedResearchResult",
    "SharedResearchService",
    "SupplementalResearchRecord",
    "assess_existing_evidence_for_gaps",
    "augment_phase2_research_input",
    "build_gtm_research_gaps",
    "build_mvp_research_gaps",
    "build_swot_research_gaps",
    "classify_evidence_for_reliability",
    "conservative_url_identity",
    "evaluate_gap_coverage_details",
    "make_canonical_claim_id",
    "make_canonical_source_id",
    "make_claim_id",
    "merge_supplemental_research_into_bundle",
    "plan_gap_queries",
]
