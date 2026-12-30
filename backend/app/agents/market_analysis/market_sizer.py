"""Deterministic Python TAM, SAM, SOM, and market growth calculations (zero LLM calls)."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from statistics import median

from app.agents.market_analysis.evidence_classifier import (
    annotate_tam_sam_som_transparency,
    classify_and_explain_all,
)
from app.agents.market_analysis.schemas import (
    EvidenceReliability,
    ExtractedNumericFact,
    MarketEvidenceItem,
    MarketGrowth,
    MarketSizeBreakdown,
    MarketSizeEstimate,
    MarketSizeExclusionReason,
    MarketSizingInput,
    MarketSizingMethod,
    NumericMetricType,
)
from app.services.geography import geographies_match, parse_target_geography


def _format_monetary_amount(base_value: float, currency: str) -> tuple[float, str]:
    """Scale a non-negative monetary amount into human-readable units."""
    if not math.isfinite(base_value) or base_value < 0:
        raise ValueError("Monetary amount must be finite and non-negative.")

    if base_value >= 1_000_000_000_000.0:
        return round(base_value / 1_000_000_000_000.0, 4), "trillion"
    if base_value >= 1_000_000_000.0:
        return round(base_value / 1_000_000_000.0, 4), "billion"
    if base_value >= 1_000_000.0:
        return round(base_value / 1_000_000.0, 4), "million"
    if base_value >= 1_000.0:
        return round(base_value / 1_000.0, 4), "thousand"
    return round(base_value, 2), currency


def _validate_positive_finite(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a numeric value.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return numeric


def _validate_ratio(value: float, name: str) -> float:
    numeric = _validate_positive_finite(value, name)
    if numeric > 1.0:
        raise ValueError(f"{name} must be between 0 and 1 (inclusive).")
    return numeric


def _validate_direct_inputs(
    inputs: list[MarketSizingInput] | None,
    expected: dict[str, tuple[float, str, str | None]],
    *,
    geography: str,
    geography_by_role: dict[str, str] | None = None,
) -> list[MarketSizingInput]:
    """Require a one-to-one role/value/unit mapping for tracked direct calculations."""
    provided = list(inputs or [])
    if not provided:
        return []
    if len({item.input_id for item in provided}) != len(provided):
        raise ValueError("Structured calculation input IDs must be unique.")
    if len({item.role for item in provided}) != len(provided):
        raise ValueError("Structured calculation inputs must have unique roles.")
    actual = {item.role: item for item in provided}
    if set(actual) != set(expected):
        raise ValueError("Structured calculation inputs must exactly match consumed formula roles.")
    for role, (value, unit, currency) in expected.items():
        item = actual[role]
        if not math.isclose(float(item.value), float(value), rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(
                f"Structured input {role!r} value does not match calculation argument."
            )
        if item.unit.casefold() != unit.casefold():
            raise ValueError(f"Structured input {role!r} unit does not match calculation argument.")
        if (item.currency or "").upper() != (currency or "").upper():
            raise ValueError(
                f"Structured input {role!r} currency does not match calculation argument."
            )
        expected_geography = (geography_by_role or {}).get(role, geography)
        if item.geography and item.geography.casefold() != expected_geography.casefold():
            raise ValueError(
                f"Structured input {role!r} geography does not match calculation scope."
            )
        if item.eligibility_status != "eligible":
            raise ValueError(f"Structured input {role!r} is not eligible.")
    return provided


@dataclass(frozen=True)
class _SourcedFact:
    source_id: str
    fact: ExtractedNumericFact
    title: str = ""
    occurrence_index: int = 0


def _collect_facts(
    evidence: list[MarketEvidenceItem],
    metric_type: NumericMetricType,
) -> list[_SourcedFact]:
    collected: list[_SourcedFact] = []
    for item in evidence:
        for occurrence_index, fact in enumerate(item.numeric_facts):
            if fact.metric_type == metric_type:
                collected.append(
                    _SourcedFact(
                        source_id=item.source_id, fact=fact, title=item.title,
                        occurrence_index=occurrence_index,
                    )
                )
    return collected


def _eligible(sf: _SourcedFact) -> bool:
    """Require traceable, non-unverified evidence with a locally supported figure."""
    return (
        bool(sf.source_id.strip())
        and sf.source_id.startswith("SRC")
        and sf.fact.normalized_value is not None
        and sf.fact.normalized_value > 0
        and bool(sf.fact.raw_excerpt.strip())
    )


def _period_key(sf: _SourcedFact) -> tuple[int | None, str | None]:
    return sf.fact.year, sf.fact.forecast_period


def _same_period_facts(facts: list[_SourcedFact]) -> list[_SourcedFact]:
    """Choose one largest same-period cohort; never median across reporting periods."""
    if not facts:
        return []
    cohorts: dict[tuple[int | None, str | None], list[_SourcedFact]] = {}
    for fact in facts:
        cohorts.setdefault(_period_key(fact), []).append(fact)
    # Prefer the best supported cohort, then the most recent explicitly dated one.
    return max(cohorts.values(), key=lambda group: (len(group), max(
        (sf.fact.year or 0 for sf in group), default=0
    )))


_SEGMENT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:smes?|smbs?|msmes?|"
            r"small\s+and\s+medium\s+(?:enterprises?|businesses?))\b",
            re.I,
        ),
        "sme",
    ),
    (re.compile(r"\bsmall\s+business(?:es)?\b", re.I), "small_business"),
    (re.compile(r"\benterprise\s+(?:customers?|buyers?)\b", re.I), "enterprise_customer"),
    (re.compile(r"\bretail\s+business(?:es)?\b", re.I), "retail_business"),
    (re.compile(r"\bretail\s+consumers?\b", re.I), "retail_consumer"),
    (re.compile(r"\bhealthcare\s+providers?\b", re.I), "healthcare_provider"),
    (re.compile(r"\bhealthcare\s+patients?\b", re.I), "healthcare_patient"),
    (re.compile(r"\bdental\s+clinics?\b", re.I), "dental_clinic"),
    (re.compile(r"\bindependent\s+clinics?\b", re.I), "clinic"),
    (re.compile(r"\bmedical\s+practices?\b", re.I), "clinic"),
    (re.compile(r"\bclinics?\b", re.I), "clinic"),
    (re.compile(r"\bhospitals?\b", re.I), "hospital"),
)

_MARKET_DEFINITION_STOPWORDS = {
    "market", "markets", "business", "businesses", "industry", "industries", "sector", "sectors",
    "company", "companies", "global", "worldwide", "india", "indian", "annual", "revenue",
    "spending", "size", "report", "research", "reached", "projected", "forecast",
    "billion", "million", "thousand", "usd", "inr", "eur", "gbp", "software", "saas",
    "digital", "platform", "platforms", "solution", "solutions", "service", "services",
    "product", "products", "technology", "technologies",
    "customer", "customers", "client", "clients", "buyer", "buyers", "user", "users",
    "have", "has", "pay", "pays", "spend", "spends", "monthly", "annually", "accounts",
    "serviceable", "addressable", "share", "portion", "tam", "adoption", "penetration", "rate",
    "percent", "percentage", "percentages", "cagr", "grow", "growth", "expected",
    "the", "for", "of", "in", "and", "is", "was", "are", "with", "by", "to", "from",
}


def _fact_context(sf: _SourcedFact) -> str:
    return " ".join((sf.title, sf.fact.raw_excerpt))


def _segment_identity(sf: _SourcedFact) -> str | None:
    return _segment_identity_from_text(_fact_context(sf))


def _segment_identity_from_text(context: str) -> str | None:
    matches = [
        (match.start(), match.end(), canonical)
        for pattern, canonical in _SEGMENT_PATTERNS
        for match in pattern.finditer(context)
    ]
    if not matches:
        return None
    non_nested = [
        (start, end, canonical)
        for start, end, canonical in matches
        if not any(
            other_start <= start and end <= other_end and (other_start, other_end) != (start, end)
            for other_start, other_end, _ in matches
        )
    ]
    identities = {canonical for _, _, canonical in non_nested}
    return next(iter(identities)) if len(identities) == 1 else None


def _market_category_terms(sf: _SourcedFact) -> frozenset[str]:
    return _market_category_terms_from_text(
        sf.fact.raw_excerpt,
        sf.title,
        sf.fact.geography,
    )


def _market_category_terms_from_text(
    excerpt: str,
    title: str,
    geography: str | None,
) -> frozenset[str]:
    geography_terms = set(re.findall(r"[a-z]{3,}", (geography or "").casefold()))

    def terms_for(text: str) -> frozenset[str]:
        context = text.casefold()
        market_match = re.search(r"\bmarket\b", context)
        if market_match:
            context = context[:market_match.start()]
        for pattern, _ in _SEGMENT_PATTERNS:
            context = pattern.sub(" ", context)
        context = re.sub(r"\b(?:global|worldwide|india|indian)\b", " ", context)
        return frozenset(
            word for word in re.findall(r"[a-z]{4,}", context)
            if word not in _MARKET_DEFINITION_STOPWORDS and word not in geography_terms
        )

    return terms_for(excerpt) or terms_for(title)


def market_definition_signature_from_text(
    *,
    excerpt: str,
    geography: str | None,
    title: str = "",
) -> tuple[str, frozenset[str]] | None:
    """Return the existing strict segment/category signature, or None if ambiguous."""
    segment = _segment_identity_from_text(f"{title} {excerpt}")
    category = _market_category_terms_from_text(excerpt, title, geography)
    if not segment or not category:
        return None
    return segment, category


_MARKET_SCOPE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(?:equipment|machinery|hardware|machines?|appliances?)\b", re.I),
        "scope_equipment",
    ),
    (re.compile(r"\b(?:commercial|industrial|institutional)\b", re.I), "scope_commercial"),
    (re.compile(r"\b(?:residential|household|domestic|consumer)\b", re.I), "scope_residential"),
    (re.compile(r"\b(?:dry[- ]?cleaning)\b", re.I), "scope_dry_cleaning"),
    (re.compile(r"\b(?:on[- ]?demand|online|app[- ]?based)\b", re.I), "scope_on_demand"),
)


def _extract_market_scope_qualifiers(context: str) -> frozenset[str]:
    """Extract distinct submarket scope qualifiers (e.g. commercial vs residential vs equipment)."""
    return frozenset(
        label for pattern, label in _MARKET_SCOPE_PATTERNS if pattern.search(context)
    )


def _definitions_compatible(left: _SourcedFact, right: _SourcedFact) -> bool:
    left_definition = market_definition_signature_from_text(
        excerpt=left.fact.raw_excerpt,
        title=left.title,
        geography=left.fact.geography,
    )
    right_definition = market_definition_signature_from_text(
        excerpt=right.fact.raw_excerpt,
        title=right.title,
        geography=right.fact.geography,
    )
    if left_definition is None or left_definition != right_definition:
        return False
    left_scopes = _extract_market_scope_qualifiers(_fact_context(left))
    right_scopes = _extract_market_scope_qualifiers(_fact_context(right))
    return left_scopes == right_scopes


def _definition_key(sf: _SourcedFact) -> tuple[str, frozenset[str]] | None:
    definition = market_definition_signature_from_text(
        excerpt=sf.fact.raw_excerpt,
        title=sf.title,
        geography=sf.fact.geography,
    )
    if definition is None or not _has_period(sf):
        return None
    return definition


_PERCENTAGE_RE = re.compile(
    r"(?<![\d.])(?P<number>\d{1,3}(?:\.\d+)?)\s*(?:%|\bpercent(?:age)?\b)",
    re.I,
)
_SERVICEABLE_WORDING_RE = re.compile(
    r"\b(?:serviceable\s+market|addressable\s+segment|serviceable\s+segment|"
    r"share\s+of\s+the\s+addressable|share\s+of\s+tam)\b",
    re.I,
)
_CLAUSE_BREAK_RE = re.compile(
    r";|[!?]|,(?=\s)|:(?=\s)|[\r\n]+|(?<!\d)\.(?!\d)|"
    r"\b(?:but|while|whereas|however|although|and)\b",
    re.I,
)


def _share_clause(sf: _SourcedFact) -> tuple[str, re.Match[str]] | None:
    """Return the sole clause containing this fact's percentage; reject ambiguous mentions."""
    excerpt = sf.fact.raw_excerpt
    candidates = [
        match for match in _PERCENTAGE_RE.finditer(excerpt)
        if math.isclose(float(match.group("number")), float(sf.fact.value), rel_tol=0, abs_tol=1e-9)
    ]
    if len(candidates) != 1:
        return None
    number_match = candidates[0]
    left = 0
    right = len(excerpt)
    for boundary in _CLAUSE_BREAK_RE.finditer(excerpt):
        if boundary.end() <= number_match.start():
            left = boundary.end()
        elif boundary.start() >= number_match.end():
            right = boundary.start()
            break
    clause = excerpt[left:right].strip()
    if len(list(_PERCENTAGE_RE.finditer(clause))) != 1:
        return None
    return clause, next(_PERCENTAGE_RE.finditer(clause))


def _explicit_serviceable_share(sf: _SourcedFact) -> bool:
    associated = _share_clause(sf)
    if associated is None:
        return False
    clause, number_match = associated
    for wording in _SERVICEABLE_WORDING_RE.finditer(clause):
        # Only accept the percentage as a predicate/share of the serviceable
        # market. "25% of the serviceable market adopted" describes adoption
        # within SAM, not SAM's share of a larger market.
        if wording.end() > number_match.start():
            continue
        bridge = clause[wording.end():number_match.start()]
        association = re.fullmatch(
            r"\s*(?:(?:market|segment)\s+)?(?:share\s*)?"
            r"(?:(?:is|was|represents?|accounts\s+for|comprises?|equals?|at|of)\s*)?",
            bridge,
            re.I,
        )
        if len(bridge) <= 40 and association:
            return True
    return False


def _explicit_target_share_of_global(sf: _SourcedFact, target_geography: str) -> bool:
    associated = _share_clause(sf)
    if associated is None:
        return False
    clause, number_match = associated
    excerpt = clause.casefold()
    target = re.escape(target_geography.casefold())
    prefix = excerpt[:number_match.start()]
    suffix = excerpt[number_match.end():]
    return bool(
        re.search(rf"\b{target}\b", prefix)
        and re.search(r"\b(?:serviceable market|addressable segment|serviceable segment)\b", prefix)
        and re.match(r"\s*(?:share\s+)?of\s+(?:the\s+)?(?:global|worldwide)\s+market\b", suffix)
    )


def _compatible_share_facts(
    share_facts: list[_SourcedFact],
    tam_facts: list[_SourcedFact],
    *,
    tam_geography: str,
    target_geography: str,
) -> list[_SourcedFact]:
    if not tam_facts:
        return []
    compatible: list[_SourcedFact] = []
    for share in share_facts:
        share_geo = (share.fact.geography or "").casefold()
        geography_matches = share_geo == tam_geography.casefold()
        explicit_cross_scope = (
            tam_geography.casefold() == "global"
            and share_geo == target_geography.casefold()
            and _explicit_target_share_of_global(share, target_geography)
        )
        if not geography_matches and not explicit_cross_scope:
            continue
        if (
            tam_geography.casefold() == "global"
            and geography_matches
            and target_geography.casefold() != "global"
        ):
            continue
        if not any(
            _period_key(share) == _period_key(tam)
            and _definitions_compatible(tam, share)
            for tam in tam_facts
        ):
            continue
        compatible.append(share)
    return compatible


def _has_period(sf: _SourcedFact) -> bool:
    if sf.fact.forecast_period:
        match = re.fullmatch(r"(\d{4})-(\d{4})", sf.fact.forecast_period.strip())
        return bool(match and int(match.group(1)) < int(match.group(2)))
    return sf.fact.year is not None


def _compatible_market_cohort(facts: list[_SourcedFact]) -> list[_SourcedFact]:
    """Select the best-supported cohort sharing an explicit period and market definition."""
    valid = [
        sf
        for sf in facts
        if _has_period(sf) and _segment_identity(sf) and _market_category_terms(sf)
    ]
    candidates: list[list[_SourcedFact]] = []
    for seed in valid:
        cohort = [
            sf for sf in valid
            if _period_key(sf) == _period_key(seed) and _definitions_compatible(seed, sf)
        ]
        if cohort and not any(
            {id(x) for x in cohort} == {id(x) for x in prior} for prior in candidates
        ):
            candidates.append(cohort)
    if not candidates:
        return []
    largest = max(len(group) for group in candidates)
    best = [group for group in candidates if len(group) == largest]
    if len(best) == 1:
        return best[0]
    reference = best[0][0]
    if not all(_definitions_compatible(reference, group[0]) for group in best[1:]):
        return []
    def recency(group: list[_SourcedFact]) -> tuple[int, int]:
        year = max((sf.fact.year or 0 for sf in group), default=0)
        forecast_end = max(
            (
                int(sf.fact.forecast_period.rsplit("-", 1)[-1])
                for sf in group
                if sf.fact.forecast_period
            ),
            default=0,
        )
        return year, forecast_end

    latest_rank = max(recency(group) for group in best)
    latest = [group for group in best if recency(group) == latest_rank]
    if len(latest) > 1 and len({_period_key(group[0]) for group in latest}) > 1:
        return []
    return latest[0]


def _indicative_market_cohort(facts: list[_SourcedFact]) -> list[_SourcedFact]:
    """Select an indicative same-period cohort from secondary/industry reports.

    Used only when strict segment+category cohort matching finds no baseline.
    Deduplicates multiple excerpts from the same source_id to prevent double counting,
    and requires an explicit period and non-empty market category terms.
    """
    valid = [
        sf
        for sf in facts
        if _has_period(sf)
        and _market_category_terms(sf)
        and sf.fact.normalized_value is not None
        and sf.fact.normalized_value > 0
    ]
    if not valid:
        return []

    by_period: dict[tuple[int | None, str | None], list[_SourcedFact]] = {}
    for sf in valid:
        by_period.setdefault(_period_key(sf), []).append(sf)

    def _dedupe_by_source(group: list[_SourcedFact]) -> list[_SourcedFact]:
        seen: set[str] = set()
        out: list[_SourcedFact] = []
        for sf in group:
            if sf.source_id not in seen:
                seen.add(sf.source_id)
                out.append(sf)
        return out

    cohorts = [_dedupe_by_source(g) for g in by_period.values()]
    cohorts = [c for c in cohorts if c]
    if not cohorts:
        return []

    def _recency(group: list[_SourcedFact]) -> tuple[int, int]:
        year = max((sf.fact.year or 0 for sf in group), default=0)
        forecast_end = max(
            (
                int(sf.fact.forecast_period.rsplit("-", 1)[-1])
                for sf in group
                if sf.fact.forecast_period
            ),
            default=0,
        )
        return year, forecast_end

    # Prefer the cohort with the most distinct sources, breaking ties by recency.
    return max(cohorts, key=lambda g: (len(g), _recency(g)))


def _compatible_bottom_up_share_facts(
    shares: list[_SourcedFact],
    customers: list[_SourcedFact],
    arpu_facts: list[_SourcedFact],
    *,
    target_geography: str,
) -> list[_SourcedFact]:
    if not customers or not arpu_facts:
        return []
    compatible: list[_SourcedFact] = []
    for share in shares:
        if (
            (share.fact.geography or "").casefold() != target_geography.casefold()
            or not _has_period(share)
        ):
            continue
        if any(
            _period_key(share) == _period_key(customer)
            and _segment_identity(share) is not None
            and _segment_identity(share) == _segment_identity(customer)
            and any(
                _segment_identity(arpu) == _segment_identity(customer)
                and _market_category_terms(share) == _market_category_terms(arpu)
                for arpu in arpu_facts
            )
            for customer in customers
        ):
            compatible.append(share)
    return compatible


def _compatible_bottom_up_inputs(
    customers: list[_SourcedFact], arpu_facts: list[_SourcedFact], *, allow_pricing_hint: bool
) -> tuple[list[_SourcedFact], list[_SourcedFact]]:
    customer_groups: dict[
        tuple[tuple[int | None, str | None], tuple[str, frozenset[str]]],
        list[_SourcedFact],
    ] = {}
    for customer in customers:
        definition = _definition_key(customer)
        if definition is not None:
            customer_groups.setdefault((_period_key(customer), definition), []).append(customer)

    candidates: list[tuple[list[_SourcedFact], list[_SourcedFact]]] = []
    for (period, definition), group in customer_groups.items():
        matching_arpu = [
            sf for sf in arpu_facts
            if _period_key(sf) == period and _definition_key(sf) == definition
        ]
        if matching_arpu:
            candidates.append((group, matching_arpu))

    if not candidates and allow_pricing_hint:
        candidates = [(group, []) for group in customer_groups.values()]
    if not candidates:
        return [], []
    best_size = max(
        len(customer_group) + len(arpu_group)
        for customer_group, arpu_group in candidates
    )
    best = [pair for pair in candidates if len(pair[0]) + len(pair[1]) == best_size]
    if len(best) != 1:
        return [], []
    return best[0]


def _select_currency(
    evidence: list[MarketEvidenceItem],
    preferred_currency: str | None,
) -> tuple[str, bool]:
    monetary_currencies: list[str] = []
    for item in evidence:
        for fact in item.numeric_facts:
            if (
                fact.metric_type in {
                    NumericMetricType.MARKET_SIZE,
                    NumericMetricType.SPENDING_OR_ARPU,
                }
                and item.reliability != EvidenceReliability.UNVERIFIED
                and item.source_id.strip().startswith("SRC")
                and fact.normalized_value is not None
                and fact.normalized_value > 0
                and fact.raw_excerpt.strip()
                and fact.currency
            ):
                monetary_currencies.append(fact.currency.upper())
    currencies = set(monetary_currencies)
    if preferred_currency:
        pref = preferred_currency.strip().upper()
        if not currencies or pref in currencies:
            return pref, len(currencies) > 1
    if len(currencies) == 1:
        return next(iter(currencies)), False
    if len(currencies) > 1:
        return sorted(currencies)[0], True
    return (preferred_currency or "USD").strip().upper(), False


def _unavailable_estimate(
    *,
    geography: str,
    currency: str,
    reason: str,
    assumptions: list[str] | None = None,
    source_ids: list[str] | None = None,
) -> MarketSizeEstimate:
    return MarketSizeEstimate(
        value=None,
        unit=None,
        currency=currency,
        method=MarketSizingMethod.UNAVAILABLE,
        year=None,
        geography=geography,
        assumptions=assumptions or [],
        calculation=None,
        unavailable_reason=reason,
        source_ids=source_ids or [],
    )


def _dedupe_ids(ids: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _detect_value_discrepancies(
    sourced_facts: list[_SourcedFact],
    *,
    scope_label: str,
    currency: str,
) -> list[str]:
    """Detect when multiple sources disagree significantly (>= 1.5x) on market size."""
    valid = [
        sf
        for sf in sourced_facts
        if sf.fact.normalized_value is not None and sf.fact.normalized_value > 0
    ]
    if len(valid) < 2:
        return []

    by_period: dict[tuple[int | None, str | None], list[_SourcedFact]] = {}
    for sourced_fact in valid:
        by_period.setdefault(_period_key(sourced_fact), []).append(sourced_fact)

    discrepancies: list[str] = []
    for period_facts in by_period.values():
        by_definition: dict[tuple[str, frozenset[str]], list[_SourcedFact]] = {}
        missing_definition_sources: list[str] = []
        for sourced_fact in period_facts:
            definition = _definition_key(sourced_fact)
            if definition is None:
                missing_definition_sources.append(sourced_fact.source_id)
            else:
                by_definition.setdefault(definition, []).append(sourced_fact)

        if missing_definition_sources or len(by_definition) > 1:
            source_list = ", ".join(
                _dedupe_ids(
                    [
                        *missing_definition_sources,
                        *(sf.source_id for group in by_definition.values() for sf in group),
                    ]
                )
            )
            discrepancies.append(
                f"Retained {scope_label} market-size figures from {source_list} as "
                "non-comparable because their market definitions are missing, ambiguous, "
                "or different; they were not compared as a numeric conflict."
            )

        for definition_facts in by_definition.values():
            if len(definition_facts) < 2:
                continue
            values = [
                sf.fact.normalized_value
                for sf in definition_facts
                if sf.fact.normalized_value is not None
            ]
            min_val = min(values)
            max_val = max(values)
            if min_val <= 0 or (max_val / min_val) < 1.5:
                continue

            min_scaled, min_unit = _format_monetary_amount(min_val, currency)
            max_scaled, max_unit = _format_monetary_amount(max_val, currency)
            source_list = ", ".join(_dedupe_ids([sf.source_id for sf in definition_facts]))
            discrepancies.append(
                f"Retrieved {scope_label} market size estimates in {currency} diverge "
                f"significantly (range: {min_scaled} {min_unit} to {max_scaled} {max_unit} "
                f"across {source_list}); deterministic median was used as the baseline."
            )
    return discrepancies


class MarketSizer:
    """Performs deterministic Python TAM, SAM, SOM, and growth calculations."""

    def calculate_bottom_up(
        self,
        *,
        total_customers: float,
        annual_revenue_per_customer: float,
        currency: str,
        geography: str,
        source_ids: list[str],
        year: int | None = None,
        serviceable_customers: float | None = None,
        serviceable_share: float | None = None,
        obtainable_customers: float | None = None,
        obtainable_share: float | None = None,
        customer_assumption_note: str | None = None,
        pricing_assumption_note: str | None = None,
        sam_source_ids: list[str] | None = None,
        som_source_ids: list[str] | None = None,
        calculation_inputs: list[MarketSizingInput] | None = None,
    ) -> MarketSizeBreakdown:
        """Compute deterministic bottom-up TAM, SAM, and SOM from explicit numeric inputs."""
        curr = currency.strip().upper()
        total_cust = _validate_positive_finite(total_customers, "total_customers")
        arpu = _validate_positive_finite(
            annual_revenue_per_customer, "annual_revenue_per_customer"
        )
        expected_inputs = {
            "customer_count": (total_cust, "customers", None),
            "annual_revenue_per_customer": (arpu, "currency_per_year", curr),
        }
        if serviceable_customers is not None and serviceable_customers <= total_cust:
            expected_inputs["serviceable_customer_count"] = (
                float(serviceable_customers), "customers", None
            )
        elif serviceable_share is not None:
            expected_inputs["serviceable_share"] = (
                float(serviceable_share), "ratio", None
            )
        if serviceable_customers is not None and serviceable_customers <= total_cust:
            sam_base_for_som = float(serviceable_customers) * arpu
        elif serviceable_share is not None and 0 < serviceable_share <= 1:
            sam_base_for_som = total_cust * arpu * serviceable_share
        else:
            sam_base_for_som = None
        if sam_base_for_som is not None and obtainable_customers is not None:
            expected_inputs["obtainable_customer_count"] = (
                float(obtainable_customers), "customers", None
            )
        elif sam_base_for_som is not None and obtainable_share is not None:
            expected_inputs["obtainable_share"] = (
                float(obtainable_share), "ratio", None
            )
        provided_inputs = _validate_direct_inputs(
            calculation_inputs, expected_inputs, geography=geography
        )

        tam_base = total_cust * arpu
        tam_val, tam_unit = _format_monetary_amount(tam_base, curr)
        tam_assumptions = [
            customer_assumption_note
            or f"Total addressable customer count: {total_cust:,.0f} (sourced).",
            pricing_assumption_note
            or f"Annual revenue per customer: {curr} {arpu:,.2f}.",
        ]
        tam_estimate = MarketSizeEstimate(
            value=tam_val,
            unit=tam_unit,
            currency=curr,
            method=MarketSizingMethod.BOTTOM_UP,
            year=year,
            geography=geography,
            assumptions=tam_assumptions,
            calculation=(
                f"{total_cust:,.0f} customers * {curr} {arpu:,.2f}/year "
                f"= {curr} {tam_base:,.2f} ({tam_val} {tam_unit})"
            ),
            unavailable_reason=None,
            source_ids=_dedupe_ids(source_ids),
        )

        discrepancies: list[str] = []
        sam_base: float | None = None
        sam_estimate: MarketSizeEstimate

        if serviceable_customers is not None:
            serv_cust = _validate_positive_finite(serviceable_customers, "serviceable_customers")
            if serv_cust > total_cust:
                discrepancies.append(
                    f"Provided serviceable_customers ({serv_cust:,.0f}) exceeds total_customers "
                    f"({total_cust:,.0f}); SAM could not be computed consistently."
                )
                sam_estimate = _unavailable_estimate(
                    geography=geography,
                    currency=curr,
                    reason=(
                        "Serviceable customer count exceeds total addressable customer count; "
                        "SAM omitted to preserve SAM <= TAM."
                    ),
                    source_ids=_dedupe_ids(sam_source_ids or source_ids),
                )
            else:
                sam_base = serv_cust * arpu
                sam_val, sam_unit = _format_monetary_amount(sam_base, curr)
                sam_estimate = MarketSizeEstimate(
                    value=sam_val,
                    unit=sam_unit,
                    currency=curr,
                    method=MarketSizingMethod.BOTTOM_UP,
                    year=year,
                    geography=geography,
                    assumptions=[
                        f"Serviceable customer count: {serv_cust:,.0f}.",
                        *tam_assumptions[1:],
                    ],
                    calculation=(
                        f"{serv_cust:,.0f} serviceable customers * {curr} {arpu:,.2f}/year "
                        f"= {curr} {sam_base:,.2f} ({sam_val} {sam_unit})"
                    ),
                    unavailable_reason=None,
                    source_ids=_dedupe_ids(sam_source_ids or source_ids),
                )
        elif serviceable_share is not None:
            share = _validate_ratio(serviceable_share, "serviceable_share")
            sam_base = tam_base * share
            sam_val, sam_unit = _format_monetary_amount(sam_base, curr)
            sam_estimate = MarketSizeEstimate(
                value=sam_val,
                unit=sam_unit,
                currency=curr,
                method=MarketSizingMethod.BOTTOM_UP,
                year=year,
                geography=geography,
                assumptions=[
                    f"Serviceable segment share: {share * 100:.2f}% of TAM.",
                    *tam_assumptions,
                ],
                calculation=(
                    f"{curr} {tam_base:,.2f} * {share:.4f} "
                    f"= {curr} {sam_base:,.2f} ({sam_val} {sam_unit})"
                ),
                unavailable_reason=None,
                source_ids=_dedupe_ids(sam_source_ids or source_ids),
            )
        else:
            sam_estimate = _unavailable_estimate(
                geography=geography,
                currency=curr,
                reason=(
                    "No sourced serviceable customer count or segment share was found to "
                    "narrow TAM into SAM without inventing assumptions."
                ),
                source_ids=_dedupe_ids(source_ids),
            )

        som_estimate: MarketSizeEstimate
        if sam_base is None:
            som_estimate = _unavailable_estimate(
                geography=geography,
                currency=curr,
                reason="SOM cannot be calculated deterministically without a valid SAM.",
            )
        elif obtainable_customers is not None:
            obt_cust = _validate_positive_finite(obtainable_customers, "obtainable_customers")
            som_candidate = obt_cust * arpu
            if som_candidate > sam_base * (1.0 + 1e-6):
                discrepancies.append(
                    f"Computed SOM ({curr} {som_candidate:,.2f}) exceeds SAM "
                    f"({curr} {sam_base:,.2f}); SOM omitted to preserve SOM <= SAM."
                )
                som_estimate = _unavailable_estimate(
                    geography=geography,
                    currency=curr,
                    reason=(
                        "Obtainable customer count implies SOM greater than SAM; "
                        "SOM omitted to preserve SOM <= SAM <= TAM."
                    ),
                    source_ids=_dedupe_ids(som_source_ids or sam_source_ids or source_ids),
                )
            else:
                som_val, som_unit = _format_monetary_amount(som_candidate, curr)
                som_estimate = MarketSizeEstimate(
                    value=som_val,
                    unit=som_unit,
                    currency=curr,
                    method=MarketSizingMethod.BOTTOM_UP,
                    year=year,
                    geography=geography,
                    assumptions=[
                        f"Obtainable customer count: {obt_cust:,.0f}.",
                        *tam_assumptions[1:],
                    ],
                    calculation=(
                        f"{obt_cust:,.0f} obtainable customers * {curr} {arpu:,.2f}/year "
                        f"= {curr} {som_candidate:,.2f} ({som_val} {som_unit})"
                    ),
                    unavailable_reason=None,
                    source_ids=_dedupe_ids(som_source_ids or sam_source_ids or source_ids),
                )
        elif obtainable_share is not None:
            obt_share = _validate_ratio(obtainable_share, "obtainable_share")
            som_base = sam_base * obt_share
            som_val, som_unit = _format_monetary_amount(som_base, curr)
            som_estimate = MarketSizeEstimate(
                value=som_val,
                unit=som_unit,
                currency=curr,
                method=MarketSizingMethod.BOTTOM_UP,
                year=year,
                geography=geography,
                assumptions=[
                    f"Obtainable capture share: {obt_share * 100:.2f}% of SAM.",
                ],
                calculation=(
                    f"{curr} {sam_base:,.2f} * {obt_share:.4f} "
                    f"= {curr} {som_base:,.2f} ({som_val} {som_unit})"
                ),
                unavailable_reason=None,
                source_ids=_dedupe_ids(som_source_ids or sam_source_ids or source_ids),
            )
        else:
            som_estimate = _unavailable_estimate(
                geography=geography,
                currency=curr,
                reason=(
                    "No sourced obtainable customer target or capture share was available to "
                    "compute SOM deterministically."
                ),
                source_ids=_dedupe_ids(sam_source_ids or source_ids),
            )

        breakdown = MarketSizeBreakdown(
            currency=curr,
            tam=tam_estimate,
            sam=sam_estimate,
            som=som_estimate,
            discrepancies=discrepancies,
        )
        provided = provided_inputs
        breakdown.estimation_inputs = provided
        roles_by_label = {
            "tam": {"customer_count", "annual_revenue_per_customer"},
            "sam": {"annual_revenue_per_customer"},
            "som": {"annual_revenue_per_customer"},
        }
        if "serviceable_customer_count" in expected_inputs:
            roles_by_label["sam"].add("serviceable_customer_count")
            roles_by_label["som"].add("serviceable_customer_count")
        elif "serviceable_share" in expected_inputs:
            roles_by_label["sam"].update(roles_by_label["tam"])
            roles_by_label["som"].update(roles_by_label["tam"])
        if "serviceable_share" in expected_inputs:
            roles_by_label["sam"].add("serviceable_share")
            roles_by_label["som"].add("serviceable_share")
        if "obtainable_customer_count" in expected_inputs:
            roles_by_label["som"] = {"annual_revenue_per_customer", "obtainable_customer_count"}
        if "obtainable_share" in expected_inputs:
            roles_by_label["som"].add("obtainable_share")
        for label, estimate in (
            ("tam", breakdown.tam),
            ("sam", breakdown.sam),
            ("som", breakdown.som),
        ):
            estimate.formula_id = f"bottom_up_{label}" if estimate.value is not None else None
            estimate.formula_description = estimate.calculation
            estimate.input_ids = (
                [i.input_id for i in provided if i.role in roles_by_label[label]]
                if estimate.value is not None else []
            )
            if estimate.value is not None and not provided:
                estimate.assumptions.append(
                    "Inputs supplied as raw caller parameters; source provenance was not provided."
                )
        return breakdown

    def calculate_top_down(
        self,
        *,
        tam_baseline_base_units: float,
        currency: str,
        tam_geography: str,
        tam_source_ids: list[str],
        target_geography: str,
        tam_year: int | None = None,
        sam_baseline_base_units: float | None = None,
        sam_share_ratio: float | None = None,
        sam_source_ids: list[str] | None = None,
        sam_year: int | None = None,
        som_share_ratio: float | None = None,
        som_source_ids: list[str] | None = None,
        tam_assumptions: list[str] | None = None,
        sam_assumptions: list[str] | None = None,
        discrepancies: list[str] | None = None,
        calculation_inputs: list[MarketSizingInput] | None = None,
    ) -> MarketSizeBreakdown:
        """Compute deterministic top-down TAM, SAM, and SOM from sourced market baselines."""
        curr = currency.strip().upper()
        tam_base = _validate_positive_finite(tam_baseline_base_units, "tam_baseline_base_units")
        expected_inputs = {
            "market_size": (tam_base, "base_currency_units", curr),
        }
        if sam_baseline_base_units is not None and sam_baseline_base_units <= tam_base:
            expected_inputs["serviceable_market_size"] = (
                float(sam_baseline_base_units), "base_currency_units", curr
            )
        elif sam_share_ratio is not None:
            expected_inputs["serviceable_share"] = (float(sam_share_ratio), "ratio", None)
        sam_base_for_som = (
            float(sam_baseline_base_units)
            if sam_baseline_base_units is not None and sam_baseline_base_units <= tam_base
            else tam_base * float(sam_share_ratio)
            if sam_share_ratio is not None and 0 < sam_share_ratio <= 1
            else None
        )
        if sam_base_for_som is not None and som_share_ratio is not None:
            expected_inputs["obtainable_share"] = (float(som_share_ratio), "ratio", None)
        provided_inputs = _validate_direct_inputs(
            calculation_inputs,
            expected_inputs,
            geography=target_geography,
            geography_by_role={"market_size": tam_geography},
        )
        tam_val, tam_unit = _format_monetary_amount(tam_base, curr)
        recorded_discrepancies = list(discrepancies or [])

        tam_estimate = MarketSizeEstimate(
            value=tam_val,
            unit=tam_unit,
            currency=curr,
            method=MarketSizingMethod.TOP_DOWN,
            year=tam_year,
            geography=tam_geography,
            assumptions=tam_assumptions
            or [f"Published {tam_geography} market size baseline retrieved from cited sources."],
            calculation=(
                f"Baseline from retrieved evidence = {curr} {tam_base:,.2f} "
                f"({tam_val} {tam_unit})"
            ),
            unavailable_reason=None,
            source_ids=_dedupe_ids(tam_source_ids),
        )

        sam_base: float | None = None
        sam_estimate: MarketSizeEstimate

        if sam_baseline_base_units is not None:
            sam_candidate = _validate_positive_finite(
                sam_baseline_base_units, "sam_baseline_base_units"
            )
            if sam_candidate > tam_base * (1.0 + 1e-6):
                sam_c_val, sam_c_unit = _format_monetary_amount(sam_candidate, curr)
                recorded_discrepancies.append(
                    f"Retrieved {target_geography} market size ({sam_c_val} {sam_c_unit} {curr}) "
                    f"exceeds {tam_geography} TAM ({tam_val} {tam_unit} {curr}); "
                    "SAM omitted to preserve SAM <= TAM."
                )
                sam_estimate = _unavailable_estimate(
                    geography=target_geography,
                    currency=curr,
                    reason=(
                        "Retrieved target-geography market estimate exceeds retrieved TAM "
                        "baseline; sources appear inconsistent in scope or definition."
                    ),
                    source_ids=_dedupe_ids(sam_source_ids or []),
                )
            else:
                sam_base = sam_candidate
                sam_val, sam_unit = _format_monetary_amount(sam_base, curr)
                sam_estimate = MarketSizeEstimate(
                    value=sam_val,
                    unit=sam_unit,
                    currency=curr,
                    method=MarketSizingMethod.TOP_DOWN,
                    year=sam_year or tam_year,
                    geography=target_geography,
                    assumptions=sam_assumptions
                    or [
                        f"Published {target_geography} market size baseline retrieved from "
                        "cited sources."
                    ],
                    calculation=(
                        f"{target_geography} baseline from retrieved evidence "
                        f"= {curr} {sam_base:,.2f} ({sam_val} {sam_unit})"
                    ),
                    unavailable_reason=None,
                    source_ids=_dedupe_ids(sam_source_ids or tam_source_ids),
                )
        elif sam_share_ratio is not None:
            ratio = _validate_ratio(sam_share_ratio, "sam_share_ratio")
            sam_base = tam_base * ratio
            sam_val, sam_unit = _format_monetary_amount(sam_base, curr)
            sam_estimate = MarketSizeEstimate(
                value=sam_val,
                unit=sam_unit,
                currency=curr,
                method=MarketSizingMethod.TOP_DOWN,
                year=sam_year or tam_year,
                geography=target_geography,
                assumptions=sam_assumptions
                or [f"Sourced addressable segment share applied to TAM: {ratio * 100:.2f}%."],
                calculation=(
                    f"{curr} {tam_base:,.2f} * {ratio:.4f} "
                    f"= {curr} {sam_base:,.2f} ({sam_val} {sam_unit})"
                ),
                unavailable_reason=None,
                source_ids=_dedupe_ids(sam_source_ids or tam_source_ids),
            )
        else:
            sam_estimate = _unavailable_estimate(
                geography=target_geography,
                currency=curr,
                reason=(
                    f"No separate {target_geography} market size baseline or sourced segment "
                    "share was found in retrieved evidence to compute SAM deterministically."
                ),
                source_ids=_dedupe_ids(tam_source_ids),
            )

        som_estimate: MarketSizeEstimate
        if sam_base is None:
            som_estimate = _unavailable_estimate(
                geography=target_geography,
                currency=curr,
                reason="SOM cannot be calculated deterministically without a valid SAM.",
            )
        elif som_share_ratio is not None:
            obt_ratio = _validate_ratio(som_share_ratio, "som_share_ratio")
            som_base = sam_base * obt_ratio
            som_val, som_unit = _format_monetary_amount(som_base, curr)
            som_estimate = MarketSizeEstimate(
                value=som_val,
                unit=som_unit,
                currency=curr,
                method=MarketSizingMethod.TOP_DOWN,
                year=sam_year or tam_year,
                geography=target_geography,
                assumptions=[
                    f"Explicit obtainable market capture share: {obt_ratio * 100:.2f}% of SAM."
                ],
                calculation=(
                    f"{curr} {sam_base:,.2f} * {obt_ratio:.4f} "
                    f"= {curr} {som_base:,.2f} ({som_val} {som_unit})"
                ),
                unavailable_reason=None,
                source_ids=_dedupe_ids(som_source_ids or sam_source_ids or tam_source_ids),
            )
        else:
            som_estimate = _unavailable_estimate(
                geography=target_geography,
                currency=curr,
                reason=(
                    "No sourced or caller-provided realistic obtainable market share was "
                    "available to compute SOM without inventing capture assumptions."
                ),
                source_ids=_dedupe_ids(sam_source_ids or tam_source_ids),
            )

        breakdown = MarketSizeBreakdown(
            currency=curr,
            tam=tam_estimate,
            sam=sam_estimate,
            som=som_estimate,
            discrepancies=recorded_discrepancies,
        )
        provided = provided_inputs
        breakdown.estimation_inputs = provided
        roles_by_label = {
            "tam": {"market_size"},
            "sam": {"market_size", "serviceable_market_size", "serviceable_share"},
            "som": {
                "market_size",
                "serviceable_market_size",
                "serviceable_share",
                "obtainable_share",
            },
        }
        for label, estimate in (
            ("tam", breakdown.tam),
            ("sam", breakdown.sam),
            ("som", breakdown.som),
        ):
            estimate.formula_id = f"top_down_{label}" if estimate.value is not None else None
            estimate.formula_description = estimate.calculation
            estimate.input_ids = (
                [i.input_id for i in provided if i.role in roles_by_label[label]]
                if estimate.value is not None else []
            )
            if estimate.value is not None and not provided:
                estimate.assumptions.append(
                    "Inputs supplied as raw caller parameters; source provenance was not provided."
                )
        return breakdown

    def estimate_from_evidence(
        self,
        evidence: list[MarketEvidenceItem],
        *,
        target_geography: str,
        preferred_currency: str | None = None,
        pricing_hint_annual: float | None = None,
    ) -> MarketSizeBreakdown:
        """Select bottom-up or top-down deterministic sizing directly from extracted evidence."""
        parsed_target_geo = parse_target_geography(target_geography)
        canonical_target_label = parsed_target_geo.match_scope or target_geography
        unverified_evidence = [
            item for item in evidence if item.reliability == EvidenceReliability.UNVERIFIED
        ]
        unverified_share_facts = [
            sf for sf in _collect_facts(unverified_evidence, NumericMetricType.MARKET_SHARE)
            if sf.fact.normalized_value is not None
            and sf.fact.normalized_value > 0
            and bool(sf.fact.raw_excerpt.strip())
        ]
        unverified_share_discrepancy = None
        if unverified_share_facts:
            source_ids = _dedupe_ids(
                [sf.source_id for sf in unverified_share_facts if sf.source_id.strip()]
            )
            source_note = (
                f"sources: {', '.join(source_ids)}."
                if source_ids
                else "source IDs were unavailable."
            )
            unverified_share_discrepancy = (
                "Excluded UNVERIFIED market-share evidence from sizing because its reliability "
                f"is insufficient; {source_note}"
            )
        ineligible_reliabilities = {
            EvidenceReliability.UNVERIFIED,
            EvidenceReliability.CUSTOMER_SIGNAL,
        }
        reliable_evidence = [
            item for item in evidence if item.reliability not in ineligible_reliabilities
        ]
        currency, currency_conflict = _select_currency(reliable_evidence, preferred_currency)
        estimation_inputs: list[MarketSizingInput] = []
        input_id_by_fact: dict[tuple[str, str, str, float, int], str] = {}
        market_size_records: list[
            tuple[str, MarketEvidenceItem, _SourcedFact, MarketSizingInput]
        ] = []
        for item in evidence:
            for occurrence_index, fact in enumerate(item.numeric_facts):
                eligible = item.reliability not in ineligible_reliabilities and (
                    bool(item.source_id.strip()) and item.source_id.startswith("SRC")
                    and fact.normalized_value is not None and fact.normalized_value > 0
                    and bool(fact.raw_excerpt.strip())
                )
                reason = (
                    None
                    if eligible
                    else (
                        "source reliability is unverified"
                        if item.reliability == EvidenceReliability.UNVERIFIED
                        else (
                            "source reliability is customer_signal (retained for qualitative "
                            "context, excluded from direct quantitative sizing)"
                        )
                        if item.reliability == EvidenceReliability.CUSTOMER_SIGNAL
                        else (
                            "missing traceable source ID, positive normalized value, "
                            "or supporting excerpt"
                        )
                    )
                )
                seed = "|".join((item.source_id, fact.metric_type.value, fact.raw_excerpt,
                                 str(fact.value), str(fact.unit), str(fact.currency),
                                 str(fact.geography), str(fact.year),
                                 str(fact.forecast_period), str(occurrence_index)))
                input_id = "msi_" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:20]
                input_id_by_fact[(item.source_id, fact.metric_type.value, fact.raw_excerpt,
                                  fact.value, occurrence_index)] = input_id
                sourced_fact = _SourcedFact(
                    source_id=item.source_id, fact=fact, title=item.title,
                    occurrence_index=occurrence_index,
                )
                segment = _segment_identity(sourced_fact)
                categories = sorted(_market_category_terms(sourced_fact))
                if segment and categories:
                    market_definition: str | None = f"{segment}: {', '.join(categories)}"
                elif segment:
                    market_definition = segment
                elif categories:
                    market_definition = ", ".join(categories)
                else:
                    market_definition = None
                sizing_input = MarketSizingInput(
                    input_id=input_id, role=fact.metric_type.value,
                    value=(
                        fact.normalized_value
                        if fact.normalized_value is not None
                        else fact.value
                    ),
                    unit=(
                        "base_currency_units"
                        if fact.metric_type == NumericMetricType.MARKET_SIZE
                        else "customers"
                        if fact.metric_type == NumericMetricType.CUSTOMER_COUNT
                        else "currency_per_year"
                        if fact.metric_type == NumericMetricType.SPENDING_OR_ARPU
                        else "ratio"
                        if fact.metric_type == NumericMetricType.MARKET_SHARE
                        else fact.unit
                    ),
                    original_value=fact.value,
                    original_unit=fact.unit,
                    normalized_value=fact.normalized_value,
                    currency=fact.currency,
                    geography=fact.geography or item.geography,
                    fact_geography=fact.geography,
                    reporting_period=(
                        fact.forecast_period or (str(fact.year) if fact.year else None)
                    ),
                    source_id=item.source_id,
                    source_url=item.url,
                    source_title=item.title or None,
                    published_date=item.published_date,
                    retrieved_at=item.retrieved_at,
                    excerpt=fact.raw_excerpt,
                    customer_segment=segment,
                    market_category=categories,
                    market_definition=market_definition,
                    reliability=item.reliability, origin="sourced_evidence",
                    eligibility_status="eligible" if eligible else "excluded",
                    exclusion_reason=reason,
                )
                estimation_inputs.append(sizing_input)
                if fact.metric_type == NumericMetricType.MARKET_SIZE:
                    market_size_records.append((input_id, item, sourced_fact, sizing_input))
        pricing_assumption_id = None
        if pricing_hint_annual is not None:
            pricing_assumption_id = "msi_" + hashlib.sha256(
                f"user_pricing_hint|{currency}|{pricing_hint_annual}".encode()
            ).hexdigest()[:20]
            estimation_inputs.append(MarketSizingInput(
                input_id=pricing_assumption_id, role="annual_revenue_per_customer",
                value=pricing_hint_annual, unit="currency_per_year", currency=currency,
                geography=target_geography, origin="user_assumption", eligibility_status="eligible",
                rationale="Explicit user-provided pricing_hint_annual; not independently sourced.",
            ))

        def ids_for(facts: list[_SourcedFact]) -> list[str]:
            return _dedupe_ids([
                input_id_by_fact[(sf.source_id, sf.fact.metric_type.value,
                                  sf.fact.raw_excerpt, sf.fact.value,
                                  sf.occurrence_index)]
                for sf in facts
            ])

        def attach_lineage(
            breakdown: MarketSizeBreakdown,
            exact_input_ids: dict[str, list[str]] | None = None,
            selected_tam_facts: list[_SourcedFact] | None = None,
        ) -> MarketSizeBreakdown:
            used_ids = {
                iid
                for ids in (exact_input_ids or {}).values()
                for iid in ids
            }
            individually_valid: list[tuple[str, _SourcedFact, MarketSizingInput]] = []
            for input_id, item, sf, sizing_input in market_size_records:
                fact = sf.fact
                if item.reliability == EvidenceReliability.UNVERIFIED:
                    sizing_input.eligible_for_tam_sam_som = False
                    sizing_input.exclusion_code = MarketSizeExclusionReason.SOURCE_UNVERIFIED
                    sizing_input.exclusion_detail = "Source reliability is UNVERIFIED."
                elif (
                    not item.source_id.strip()
                    or not item.source_id.startswith("SRC")
                    or not fact.raw_excerpt.strip()
                ):
                    sizing_input.eligible_for_tam_sam_som = False
                    sizing_input.exclusion_code = MarketSizeExclusionReason.MISSING_SOURCE_REFERENCE
                    sizing_input.exclusion_detail = (
                        "Missing traceable source ID or supporting excerpt."
                    )
                elif fact.normalized_value is None or fact.normalized_value <= 0:
                    sizing_input.eligible_for_tam_sam_som = False
                    sizing_input.exclusion_code = MarketSizeExclusionReason.INVALID_NUMERIC_VALUE
                    sizing_input.exclusion_detail = (
                        "Positive normalized market-size numeric value is missing or invalid."
                    )
                elif currency_conflict:
                    sizing_input.eligible_for_tam_sam_som = False
                    sizing_input.exclusion_code = MarketSizeExclusionReason.CURRENCY_MISMATCH
                    sizing_input.exclusion_detail = (
                        f"Conflicting currencies detected across eligible inputs; "
                        f"selected currency {currency}."
                    )
                elif not fact.currency or fact.currency.upper() != currency:
                    sizing_input.eligible_for_tam_sam_som = False
                    sizing_input.exclusion_code = MarketSizeExclusionReason.CURRENCY_MISMATCH
                    sizing_input.exclusion_detail = (
                        f"Currency ({fact.currency or 'unspecified'}) differs from "
                        f"selected currency {currency}."
                    )
                elif not _has_period(sf):
                    sizing_input.eligible_for_tam_sam_som = False
                    sizing_input.exclusion_code = MarketSizeExclusionReason.PERIOD_MISMATCH
                    sizing_input.exclusion_detail = (
                        "Explicit year or valid forecast period is missing."
                    )
                elif not fact.geography:
                    sizing_input.eligible_for_tam_sam_som = False
                    sizing_input.exclusion_code = MarketSizeExclusionReason.GEOGRAPHY_UNSPECIFIED
                    sizing_input.exclusion_detail = (
                        "Geographic scope is not explicitly specified for this figure."
                    )
                elif (
                    not geographies_match(fact.geography, target_geography)
                    and fact.geography.casefold() != "global"
                ):
                    sizing_input.eligible_for_tam_sam_som = False
                    sizing_input.exclusion_code = MarketSizeExclusionReason.GEOGRAPHY_MISMATCH
                    sizing_input.exclusion_detail = (
                        f"Geography ({fact.geography}) does not match "
                        f"{canonical_target_label} or Global."
                    )
                elif not _segment_identity(sf) or not _market_category_terms(sf):
                    sizing_input.eligible_for_tam_sam_som = False
                    sizing_input.exclusion_code = (
                        MarketSizeExclusionReason.MARKET_DEFINITION_MISMATCH
                    )
                    sizing_input.exclusion_detail = (
                        "Market definition (customer segment or category terms) is "
                        "incomplete or ambiguous."
                    )
                else:
                    individually_valid.append((input_id, sf, sizing_input))

            tam_baseline = list(selected_tam_facts or [])
            tam_periods = {_period_key(t) for t in tam_baseline}
            for input_id, sf, sizing_input in individually_valid:
                if input_id in used_ids:
                    sizing_input.eligible_for_tam_sam_som = True
                    sizing_input.exclusion_code = None
                    sizing_input.exclusion_detail = None
                elif breakdown.tam.method == MarketSizingMethod.BOTTOM_UP:
                    # Bottom-up took precedence; evaluate top-down cohort eligibility cleanly.
                    cohort = _compatible_market_cohort([cand for _, cand, _ in individually_valid])
                    if any(id(cand) == id(sf) for cand in cohort):
                        sizing_input.eligible_for_tam_sam_som = True
                        sizing_input.exclusion_code = None
                        sizing_input.exclusion_detail = None
                    else:
                        sizing_input.eligible_for_tam_sam_som = False
                        sizing_input.exclusion_code = (
                            MarketSizeExclusionReason.MARKET_DEFINITION_MISMATCH
                        )
                        sizing_input.exclusion_detail = (
                            "Candidate did not belong to a single compatible market-size cohort."
                        )
                elif tam_baseline:
                    if _period_key(sf) not in tam_periods:
                        sizing_input.eligible_for_tam_sam_som = False
                        sizing_input.exclusion_code = MarketSizeExclusionReason.PERIOD_MISMATCH
                        sizing_input.exclusion_detail = (
                            "Reporting period does not match the selected TAM baseline cohort."
                        )
                    else:
                        sizing_input.eligible_for_tam_sam_som = False
                        sizing_input.exclusion_code = (
                            MarketSizeExclusionReason.MARKET_DEFINITION_MISMATCH
                        )
                        sizing_input.exclusion_detail = (
                            "Market definition does not match the selected TAM baseline cohort."
                        )
                else:
                    # No TAM cohort could be formed among individually valid candidates.
                    distinct_defs = {
                        _definition_key(cand)
                        for _, cand, _ in individually_valid
                        if _definition_key(cand) is not None
                    }
                    if len(distinct_defs) <= 1:
                        sizing_input.eligible_for_tam_sam_som = False
                        sizing_input.exclusion_code = MarketSizeExclusionReason.PERIOD_MISMATCH
                        sizing_input.exclusion_detail = (
                            "No single compatible reporting period cohort could be established."
                        )
                    else:
                        sizing_input.eligible_for_tam_sam_som = False
                        sizing_input.exclusion_code = (
                            MarketSizeExclusionReason.MARKET_DEFINITION_MISMATCH
                        )
                        sizing_input.exclusion_detail = (
                            "No single compatible market definition cohort could be established."
                        )

            breakdown.estimation_inputs = estimation_inputs
            for label, estimate in (
                ("tam", breakdown.tam),
                ("sam", breakdown.sam),
                ("som", breakdown.som),
            ):
                estimate.formula_id = (
                    f"{estimate.method.value}_{label}" if estimate.value is not None else None
                )
                estimate.formula_description = estimate.calculation
                estimate.input_ids = list((exact_input_ids or {}).get(label, []))
            pricing_hint_used = bool(
                pricing_assumption_id
                and pricing_assumption_id in breakdown.tam.input_ids
            )
            annotate_tam_sam_som_transparency(
                breakdown,
                pricing_hint_used=pricing_hint_used,
                target_geography=target_geography,
            )
            classify_and_explain_all(
                breakdown=breakdown,
                evidence=evidence,
                target_geography=target_geography,
                pricing_hint_annual=pricing_hint_annual,
            )
            return breakdown

        def market_size_exclusion_summary() -> str | None:
            """Summarize the first applicable sizing exclusion once per market-size fact."""
            exclusions: dict[str, int] = {}
            cohort_candidates: list[_SourcedFact] = []
            for item in evidence:
                for occurrence_index, fact in enumerate(item.numeric_facts):
                    if fact.metric_type != NumericMetricType.MARKET_SIZE:
                        continue
                    sf = _SourcedFact(
                        source_id=item.source_id, fact=fact, title=item.title,
                        occurrence_index=occurrence_index,
                    )
                    reason: str | None = None
                    if item.reliability == EvidenceReliability.UNVERIFIED:
                        reason = "source reliability is unverified"
                    elif not item.source_id.strip() or not item.source_id.startswith("SRC"):
                        reason = "traceable source ID is missing"
                    elif fact.normalized_value is None or fact.normalized_value <= 0:
                        reason = "positive normalized market-size value is missing"
                    elif not fact.raw_excerpt.strip():
                        reason = "supporting excerpt is missing"
                    elif not _has_period(sf):
                        reason = "explicit year or forecast period is missing"
                    elif not fact.currency or fact.currency.upper() != currency:
                        reason = f"currency is missing or differs from selected {currency}"
                    elif not fact.geography:
                        reason = "geography is not explicit"
                    elif (
                        not geographies_match(fact.geography, target_geography)
                        and fact.geography.casefold() != "global"
                    ):
                        reason = f"geography does not match {canonical_target_label} or Global"
                    elif not _segment_identity(sf) or not _market_category_terms(sf):
                        reason = "market definition is incomplete or ambiguous"
                    else:
                        cohort_candidates.append(sf)
                    if reason:
                        exclusions[reason] = exclusions.get(reason, 0) + 1

            if cohort_candidates and not _compatible_market_cohort(cohort_candidates):
                exclusions["facts do not share a compatible period and market definition"] = (
                    exclusions.get(
                        "facts do not share a compatible period and market definition", 0
                    ) + len(cohort_candidates)
                )
            if not exclusions:
                return None
            details = "; ".join(
                f"{count} market-size fact{'s' if count != 1 else ''} excluded because {reason}"
                for reason, count in exclusions.items()
            )
            return f"Market-size evidence was not used for TAM: {details}."

        if currency_conflict:
            conflict_currencies = sorted({
                fact.currency.upper()
                for item in reliable_evidence
                for fact in item.numeric_facts
                if fact.metric_type in {
                    NumericMetricType.MARKET_SIZE,
                    NumericMetricType.SPENDING_OR_ARPU,
                }
                and fact.currency
                and fact.normalized_value is not None
                and fact.normalized_value > 0
                and item.source_id.strip().startswith("SRC")
                and bool(fact.raw_excerpt.strip())
            })
            unavailable_reason = (
                "Eligible market-size or bottom-up spending inputs use conflicting currencies "
                f"({', '.join(conflict_currencies)}); no supported conversion is available."
            )
            return attach_lineage(MarketSizeBreakdown(
                currency=currency,
                tam=_unavailable_estimate(
                    geography=target_geography, currency=currency, reason=unavailable_reason
                ),
                sam=_unavailable_estimate(
                    geography=target_geography, currency=currency, reason=unavailable_reason
                ),
                som=_unavailable_estimate(
                    geography=target_geography, currency=currency, reason=unavailable_reason
                ),
                discrepancies=[unavailable_reason],
            ))
        size_facts = [
            sf
            for sf in _collect_facts(reliable_evidence, NumericMetricType.MARKET_SIZE)
            if _eligible(sf) and _has_period(sf)
            if (sf.fact.currency or "").upper() == currency
        ]
        customer_facts = [
            sf
            for sf in _collect_facts(reliable_evidence, NumericMetricType.CUSTOMER_COUNT)
            if _eligible(sf) and _has_period(sf)
        ]
        arpu_facts = [
            sf
            for sf in _collect_facts(reliable_evidence, NumericMetricType.SPENDING_OR_ARPU)
            if _eligible(sf) and _has_period(sf)
            if (sf.fact.currency or "").upper() == currency
        ]
        share_facts = [
            sf
            for sf in _collect_facts(reliable_evidence, NumericMetricType.MARKET_SHARE)
            if _eligible(sf)
            and _has_period(sf)
            and sf.fact.normalized_value is not None
            and 0 < sf.fact.normalized_value <= 1.0
            and _explicit_serviceable_share(sf)
        ]

        # 1. Prefer bottom-up when BOTH sourced customer counts AND ARPU/pricing exist.
        if customer_facts and (arpu_facts or pricing_hint_annual is not None):
            geo_customers = [
                sf
                for sf in customer_facts
                if geographies_match(sf.fact.geography, target_geography)
            ]
            target_arpu = [
                sf for sf in arpu_facts
                if geographies_match(sf.fact.geography, target_geography)
            ]
            chosen_customers, arpu_facts = _compatible_bottom_up_inputs(
                geo_customers, target_arpu, allow_pricing_hint=pricing_hint_annual is not None
            )
            if not chosen_customers:
                customer_facts = []
            if chosen_customers:
                cust_values = [
                    sf.fact.normalized_value
                    for sf in chosen_customers
                    if sf.fact.normalized_value is not None
                ]
                total_customers = float(median(cust_values))
                cust_source_ids = _dedupe_ids([sf.source_id for sf in chosen_customers])
                cust_years = [sf.fact.year for sf in chosen_customers if sf.fact.year is not None]
                year = cust_years[0] if cust_years else None

                if arpu_facts:
                    arpu_values = [
                        sf.fact.normalized_value
                        for sf in arpu_facts
                        if sf.fact.normalized_value is not None
                    ]
                    arpu = float(median(arpu_values))
                    arpu_source_ids = _dedupe_ids([sf.source_id for sf in arpu_facts])
                    pricing_note = (
                        f"Annual spending/ARPU per customer: {currency} {arpu:,.2f} "
                        f"(median of sourced figures from {', '.join(arpu_source_ids)})."
                    )
                else:
                    arpu = float(pricing_hint_annual)  # type: ignore[arg-type]
                    arpu_source_ids = []
                    pricing_note = (
                        f"Annual revenue per customer: {currency} {arpu:,.2f} "
                        "(user-supplied pricing_hint_annual assumption, "
                        "not independently sourced)."
                    )

                serviceable_share: float | None = None
                sam_source_ids: list[str] = []
                compatible_shares = _compatible_bottom_up_share_facts(
                    share_facts, chosen_customers, arpu_facts, target_geography=target_geography
                )
                if compatible_shares:
                    serviceable_share = float(
                        median(
                            [
                                sf.fact.normalized_value
                                for sf in compatible_shares
                                if sf.fact.normalized_value is not None
                            ]
                        )
                    )
                    sam_source_ids = _dedupe_ids(
                        cust_source_ids
                        + arpu_source_ids
                        + [sf.source_id for sf in compatible_shares]
                    )

                breakdown = self.calculate_bottom_up(
                    total_customers=total_customers,
                    annual_revenue_per_customer=arpu,
                    currency=currency,
                    geography=target_geography,
                    source_ids=_dedupe_ids(cust_source_ids + arpu_source_ids),
                    year=year,
                    serviceable_share=serviceable_share,
                    customer_assumption_note=(
                        f"Target customer count in {target_geography}: {total_customers:,.0f} "
                        f"(from {', '.join(cust_source_ids)})."
                    ),
                    pricing_assumption_note=pricing_note,
                    sam_source_ids=sam_source_ids,
                )
                if share_facts and not compatible_shares:
                    breakdown.discrepancies.append(
                        "Excluded serviceable-share evidence because geography, period, or "
                        "customer segment did not match the bottom-up inputs; excluded sources: "
                        f"{', '.join(_dedupe_ids([sf.source_id for sf in share_facts]))}."
                    )
                if unverified_share_discrepancy:
                    breakdown.discrepancies.append(unverified_share_discrepancy)
                tam_input_ids = ids_for(chosen_customers + arpu_facts)
                if not arpu_facts and pricing_assumption_id:
                    tam_input_ids.append(pricing_assumption_id)
                sam_input_ids = (
                    tam_input_ids + ids_for(compatible_shares)
                    if compatible_shares else []
                )
                return attach_lineage(
                    breakdown,
                    {
                        "tam": _dedupe_ids(tam_input_ids),
                        "sam": _dedupe_ids(sam_input_ids),
                        "som": [],
                    },
                )
        # 2. Otherwise use top-down when published market size baselines exist.
        if size_facts:
            global_facts = [
                sf
                for sf in size_facts
                if (sf.fact.geography or "").casefold() == "global"
            ]
            target_facts = [
                sf
                for sf in size_facts
                if geographies_match(sf.fact.geography, target_geography)
                and (sf.fact.geography or "").casefold() != "global"
            ]
            # Unscoped figures remain context; they cannot be promoted to a geographic estimate.

            discrepancies: list[str] = []
            if unverified_share_discrepancy:
                discrepancies.append(unverified_share_discrepancy)
            unscoped_count = sum(1 for sf in size_facts if not sf.fact.geography)
            if unscoped_count:
                discrepancies.append(
                    f"Excluded {unscoped_count} unscoped market-size fact(s) from geographic "
                    "TAM/SAM calculations; retained as evidence only. Sources: "
                    + ", ".join(
                        _dedupe_ids(
                            [sf.source_id for sf in size_facts if not sf.fact.geography]
                        )
                    )
                    + "."
                )
            unverified_count = sum(
                1 for item in evidence if item.reliability == EvidenceReliability.UNVERIFIED
                for fact in item.numeric_facts if fact.metric_type == NumericMetricType.MARKET_SIZE
            )
            if unverified_count:
                discrepancies.append(
                    f"Excluded {unverified_count} UNVERIFIED market-size fact(s) from "
                    "calculated estimates; retained as evidence only."
                )
            discrepancies.extend(
                _detect_value_discrepancies(global_facts, scope_label="global", currency=currency)
            )
            raw_global_facts = global_facts
            raw_target_facts = target_facts
            global_facts = _compatible_market_cohort(global_facts)
            if raw_global_facts and not global_facts:
                discrepancies.append(
                    "Excluded global market-size facts because no single explicit period and "
                    "compatible market definition could be established; sources: "
                    f"{', '.join(_dedupe_ids([sf.source_id for sf in raw_global_facts]))}."
                )

            if global_facts:
                tam_pool = global_facts
                tam_geo = "Global"
                compatible_targets = [
                    sf for sf in target_facts
                    if _period_key(sf) in {_period_key(tam) for tam in tam_pool}
                    and any(_definitions_compatible(tam, sf) for tam in tam_pool)
                ]
                if raw_target_facts and not compatible_targets:
                    discrepancies.append(
                        "Excluded target-geography market-size facts because their period or "
                        "market definition did not match the global TAM baseline; sources: "
                        f"{', '.join(_dedupe_ids([sf.source_id for sf in raw_target_facts]))}."
                    )
                target_facts = _compatible_market_cohort(compatible_targets)
                discrepancies.extend(
                    _detect_value_discrepancies(
                        target_facts, scope_label=target_geography, currency=currency
                    )
                )
            elif target_facts:
                discrepancies.extend(
                    _detect_value_discrepancies(
                        target_facts, scope_label=target_geography, currency=currency
                    )
                )
                tam_pool = _compatible_market_cohort(target_facts)
                if raw_target_facts and not tam_pool:
                    discrepancies.append(
                        "Excluded target-geography market-size facts because no single explicit "
                        "period and compatible market definition could be established; sources: "
                        f"{', '.join(_dedupe_ids([sf.source_id for sf in raw_target_facts]))}."
                    )
                tam_geo = target_geography
                target_facts = []
            else:
                tam_pool = []
                tam_geo = target_geography

            indicative_sizing = False
            if not tam_pool:
                # Evidence-tier fallback (Tier B): use canonical-geography-matched secondary
                # or industry reports to form an explicitly labelled indicative TAM/SAM range
                # rather than discarding usable reports solely for lacking a narrow segment keyword.
                ind_target = _indicative_market_cohort(raw_target_facts)
                ind_global = _indicative_market_cohort(raw_global_facts)
                if ind_global and ind_target:
                    tam_pool = ind_global
                    tam_geo = "Global"
                    target_facts = ind_target
                    indicative_sizing = True
                elif ind_target:
                    tam_pool = ind_target
                    tam_geo = canonical_target_label
                    target_facts = []
                    indicative_sizing = True
                elif ind_global:
                    tam_pool = ind_global
                    tam_geo = "Global"
                    target_facts = []
                    indicative_sizing = True

            if not tam_pool:
                exclusion_summary = market_size_exclusion_summary()
                return attach_lineage(MarketSizeBreakdown(
                    currency=currency,
                    tam=_unavailable_estimate(
                        geography=target_geography,
                        currency=currency,
                        reason=(
                            exclusion_summary
                            or (
                                "No eligible global or target-geography market-size "
                                "evidence was found."
                            )
                        ),
                    ),
                    sam=_unavailable_estimate(geography=target_geography, currency=currency,
                        reason="SAM cannot be computed without an eligible TAM baseline."),
                    som=_unavailable_estimate(geography=target_geography, currency=currency,
                        reason="SOM cannot be computed without an eligible SAM baseline."),
                    discrepancies=discrepancies or [
                        exclusion_summary
                        or "No geographically scoped market-size fact had a usable period "
                        "and explicit market definition."
                    ],
                ), {"tam": [], "sam": [], "som": []})

            tam_values = [
                sf.fact.normalized_value
                for sf in tam_pool
                if sf.fact.normalized_value is not None
            ]
            tam_base = float(median(tam_values))
            tam_source_ids = _dedupe_ids([sf.source_id for sf in tam_pool])
            tam_years = [sf.fact.year for sf in tam_pool if sf.fact.year is not None]
            tam_year = tam_years[0] if tam_years else None

            sam_base: float | None = None
            sam_share: float | None = None
            sam_source_ids: list[str] = []
            sam_year: int | None = None
            sam_assumptions: list[str] | None = None
            compatible_shares: list[_SourcedFact] = []

            if tam_geo == "Global" and target_facts:
                target_values = [
                    sf.fact.normalized_value
                    for sf in target_facts
                    if sf.fact.normalized_value is not None
                ]
                sam_base = float(median(target_values))
                sam_source_ids = _dedupe_ids([sf.source_id for sf in target_facts])
                target_years = [sf.fact.year for sf in target_facts if sf.fact.year is not None]
                sam_year = target_years[0] if target_years else None
                sam_assumptions = [
                    f"Target-geography ({target_geography}) market baseline from "
                    f"{', '.join(sam_source_ids)}."
                ]
            else:
                compatible_shares = _compatible_share_facts(
                    share_facts, tam_pool, tam_geography=tam_geo, target_geography=target_geography
                )
            if sam_base is None and compatible_shares:
                sam_share = float(
                    median(
                        [
                            sf.fact.normalized_value
                            for sf in compatible_shares
                            if sf.fact.normalized_value is not None
                        ]
                    )
                )
                sam_source_ids = _dedupe_ids(
                    tam_source_ids + [sf.source_id for sf in compatible_shares]
                )
                sam_assumptions = [
                    f"Sourced serviceable-market share ({sam_share * 100:.2f}%) from "
                    f"{', '.join(_dedupe_ids([sf.source_id for sf in compatible_shares]))} "
                    "applied deterministically to TAM."
                ]
            elif sam_base is None and share_facts and not compatible_shares:
                discrepancies.append(
                    "Excluded serviceable-share evidence because geography, period, or "
                    "market definition did not match the TAM baseline; sources: "
                    f"{', '.join(_dedupe_ids([sf.source_id for sf in share_facts]))}."
                )

            tam_range_note = ""
            if len(tam_values) >= 2:
                lo_v, lo_u = _format_monetary_amount(min(tam_values), currency)
                hi_v, hi_u = _format_monetary_amount(max(tam_values), currency)
                tam_range_note = (
                    f" (indicative range across {len(tam_values)} sources: "
                    f"{currency} {lo_v} {lo_u} – {hi_v} {hi_u})"
                )

            tam_assumption_line = (
                f"Indicative estimate (secondary/industry reports, not independently audited): "
                f"median of {len(tam_pool)} deduplicated {tam_geo} market-size figure(s) from "
                f"{', '.join(tam_source_ids)}{tam_range_note}."
                if indicative_sizing
                else (
                    f"Deterministic median of {len(tam_pool)} retrieved {tam_geo} market size "
                    f"figure(s) from {', '.join(tam_source_ids)}{tam_range_note}."
                )
            )
            if indicative_sizing and sam_assumptions:
                sam_assumptions = [
                    f"Indicative SAM (secondary/industry reports): {line}"
                    for line in sam_assumptions
                ]

            top_down = self.calculate_top_down(
                tam_baseline_base_units=tam_base,
                currency=currency,
                tam_geography=tam_geo,
                tam_source_ids=tam_source_ids,
                target_geography=canonical_target_label,
                tam_year=tam_year,
                sam_baseline_base_units=sam_base,
                sam_share_ratio=sam_share,
                sam_source_ids=sam_source_ids,
                sam_year=sam_year,
                tam_assumptions=[tam_assumption_line],
                sam_assumptions=sam_assumptions,
                discrepancies=discrepancies,
            )
            tam_input_ids = ids_for(tam_pool)
            if top_down.sam.value is None:
                sam_input_ids = []
            elif sam_base is not None:
                sam_input_ids = ids_for(target_facts)
            else:
                sam_input_ids = tam_input_ids + ids_for(compatible_shares)
            return attach_lineage(
                top_down,
                {"tam": tam_input_ids, "sam": _dedupe_ids(sam_input_ids), "som": []},
                selected_tam_facts=tam_pool,
            )

        # 3. Missing data: explicitly return unavailable estimates with transparent reasons.
        missing_parts: list[str] = []
        if not size_facts:
            missing_parts.append(f"published {currency} market size baselines")
        if not customer_facts:
            missing_parts.append("sourced target customer counts")
        if not arpu_facts and pricing_hint_annual is None:
            missing_parts.append("sourced annual customer spending/ARPU or pricing hint")
        missing_summary = ", ".join(missing_parts)
        exclusion_summary = market_size_exclusion_summary()
        missing_discrepancies = (
            [unverified_share_discrepancy] if unverified_share_discrepancy else []
        )

        return attach_lineage(MarketSizeBreakdown(
            currency=currency,
            tam=_unavailable_estimate(
                geography=target_geography,
                currency=currency,
                reason=(
                    f"Insufficient quantitative inputs to calculate TAM ({missing_summary})."
                    + (f" {exclusion_summary}" if exclusion_summary else "")
                ),
            ),
            sam=_unavailable_estimate(
                geography=target_geography,
                currency=currency,
                reason="SAM cannot be computed because TAM baseline inputs are missing.",
            ),
            som=_unavailable_estimate(
                geography=target_geography,
                currency=currency,
                reason="SOM cannot be computed because SAM baseline inputs are missing.",
            ),
            discrepancies=missing_discrepancies,
        ), {"tam": [], "sam": [], "som": []})

    def extract_growth_metrics(
        self,
        evidence: list[MarketEvidenceItem],
    ) -> MarketGrowth:
        """Deterministically aggregate sourced CAGR and historical growth rates."""
        cagr_facts = _collect_facts(evidence, NumericMetricType.CAGR)
        hist_facts = _collect_facts(evidence, NumericMetricType.HISTORICAL_GROWTH)

        discrepancies: list[str] = []
        cagr_value: float | None = None
        forecast_period: str | None = None
        source_ids: list[str] = []

        if cagr_facts:
            cagr_values = [sf.fact.value for sf in cagr_facts]
            cagr_value = round(float(median(cagr_values)), 2)
            cagr_sources = _dedupe_ids([sf.source_id for sf in cagr_facts])
            source_ids.extend(cagr_sources)
            forecast_period = next(
                (sf.fact.forecast_period for sf in cagr_facts if sf.fact.forecast_period),
                None,
            )
            if len(cagr_values) >= 2 and (max(cagr_values) - min(cagr_values)) >= 5.0:
                discrepancies.append(
                    f"Retrieved CAGR projections vary across sources "
                    f"({min(cagr_values):.1f}% to {max(cagr_values):.1f}% across "
                    f"{', '.join(cagr_sources)}); deterministic median "
                    f"({cagr_value:.2f}%) reported."
                )

        historical_value: float | None = None
        if hist_facts:
            hist_values = [sf.fact.value for sf in hist_facts]
            historical_value = round(float(median(hist_values)), 2)
            source_ids.extend(_dedupe_ids([sf.source_id for sf in hist_facts]))

        return MarketGrowth(
            historical_growth_rate=historical_value,
            cagr=cagr_value,
            forecast_period=forecast_period,
            trends=[],
            source_ids=_dedupe_ids(source_ids),
            discrepancies=discrepancies,
        )
