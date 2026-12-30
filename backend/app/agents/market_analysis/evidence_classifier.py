"""Deterministic 6-tier evidence classification, tier eligibility, and explanations.

Generates every `EvidenceClassificationExplanation` strictly from actual validation
checks performed on retrieved evidence, keeping four concepts strictly separate:

1. Source credibility (publisher / domain tier)
2. Claim support (verbatim excerpt + independent cross-domain corroboration)
3. Metadata completeness (explicit geography, currency, reporting period, market definition)
4. Calculation eligibility (independent per-tier TAM, SAM, and SOM eligibility) and
   actual calculation usage (whether and how a tier actually consumed the input).
"""

from __future__ import annotations

import math
from urllib.parse import urlparse

from app.agents.market_analysis.evidence_extractor import (
    classify_geography_match,
    normalize_geography_name,
)
from app.agents.market_analysis.schemas import (
    ConflictingMarketEstimate,
    EvidenceCalculationUsage,
    EvidenceClassification,
    EvidenceClassificationExplanation,
    EvidenceClassificationSourceRef,
    EvidenceReliability,
    GeographyMatchStatus,
    MarketEvidenceItem,
    MarketSizeBreakdown,
    MarketSizeEstimate,
    MarketSizeExclusionReason,
    MarketSizingInput,
    MarketSizingMethod,
    NumericMetricType,
    PricingAffordabilitySummary,
    TAMBasisType,
    TierEligibilityAssessment,
)
from app.services.deduplication import near_duplicate

_CREDIBLE_RELIABILITIES: frozenset[EvidenceReliability] = frozenset(
    {
        EvidenceReliability.OFFICIAL_STATISTICS,
        EvidenceReliability.INDUSTRY_REPORT,
    }
)


def _domain_from_url(url: str | None) -> str:
    if not url:
        return ""
    try:
        host = (urlparse(url.strip()).hostname or "").strip().lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def _format_reported_value(
    original_value: float | None,
    original_unit: str | None,
    currency: str | None,
) -> str | None:
    if original_value is None:
        return None
    val_str = f"{original_value:,.2f}".rstrip("0").rstrip(".")
    parts = [p for p in (currency, val_str, original_unit) if p]
    return " ".join(parts)


def _explicit_market_definition_key(
    entry: MarketSizingInput,
) -> tuple[str, tuple[str, ...]] | None:
    """Return a canonical comparable market-definition key only when explicit."""
    if entry.customer_segment and entry.market_category:
        return (
            entry.customer_segment.strip().casefold(),
            tuple(
                sorted(term.strip().casefold() for term in entry.market_category if term.strip())
            ),
        )
    if entry.market_definition and entry.market_definition.strip():
        return (entry.market_definition.strip().casefold(), ())
    return None


def _find_independent_corroborators(
    candidate: MarketSizingInput,
    all_candidates: list[MarketSizingInput],
) -> list[str]:
    """Return credible independent source IDs corroborating a candidate within +/-25%.

    Rejects same-domain, same-URL, or identical-excerpt duplicates, and requires
    explicit matching geography, currency, reporting period, and market definition.
    """
    if candidate.normalized_value is None or candidate.normalized_value <= 0:
        return []
    cand_geo = normalize_geography_name(candidate.fact_geography)
    cand_curr = (candidate.currency or "").strip().upper()
    cand_period = (candidate.reporting_period or "").strip().casefold()
    cand_def = _explicit_market_definition_key(candidate)
    if not (cand_geo and cand_curr and cand_period and cand_def):
        return []

    cand_domain = _domain_from_url(candidate.source_url)
    cand_url = (candidate.source_url or "").strip().casefold()
    cand_excerpt = (candidate.excerpt or "").strip().casefold()

    corroborators: list[str] = []
    for other in all_candidates:
        if other.input_id == candidate.input_id or other.role != candidate.role:
            continue
        if other.reliability not in _CREDIBLE_RELIABILITIES:
            continue
        if other.normalized_value is None or other.normalized_value <= 0:
            continue
        if not other.source_id:
            continue
        other_domain = _domain_from_url(other.source_url)
        other_url = (other.source_url or "").strip().casefold()
        other_excerpt = (other.excerpt or "").strip().casefold()
        if cand_url and other_url and cand_url == other_url:
            continue
        if cand_domain and other_domain and cand_domain == other_domain:
            continue
        if cand_excerpt and other_excerpt and (
            cand_excerpt == other_excerpt
            or near_duplicate(cand_excerpt, other_excerpt, threshold=0.6)
        ):
            continue
        if (other.currency or "").strip().upper() != cand_curr:
            continue
        if normalize_geography_name(other.fact_geography) != cand_geo:
            continue
        if (other.reporting_period or "").strip().casefold() != cand_period:
            continue
        if _explicit_market_definition_key(other) != cand_def:
            continue
        if (other.unit or "").strip().casefold() != (candidate.unit or "").strip().casefold():
            continue

        ratio = max(candidate.normalized_value, other.normalized_value) / min(
            candidate.normalized_value, other.normalized_value
        )
        if ratio <= 1.25 and other.source_id not in corroborators:
            corroborators.append(other.source_id)

    return corroborators


def build_pricing_affordability_summary(
    evidence: list[MarketEvidenceItem],
    *,
    pricing_hint_annual: float | None,
    currency: str,
) -> PricingAffordabilitySummary | None:
    """Compile retrieved pricing benchmarks, monthly/annual prices, ARPU, and assumptions."""
    benchmarks: list[str] = []
    monthly: list[str] = []
    annual: list[str] = []
    arpu: list[str] = []
    assumptions: list[str] = []
    source_ids: list[str] = []

    for item in evidence:
        for fact in item.numeric_facts:
            if fact.metric_type not in {
                NumericMetricType.SPENDING_OR_ARPU,
                NumericMetricType.SUBSCRIPTION_PRICE,
                NumericMetricType.WILLINGNESS_TO_PAY,
                NumericMetricType.ONE_TIME_LICENSE_FEE,
            }:
                continue
            explicit_curr = (fact.currency or "").strip().upper() or None
            val_str = f"{fact.value:,.2f}".rstrip("0").rstrip(".")
            if explicit_curr is not None:
                label = f"{explicit_curr} {val_str}"
                if fact.unit == "currency_per_month":
                    ann_val = fact.value * 12.0
                    entry = (
                        f"{label}/month ({explicit_curr} {ann_val:,.2f}/year annualized) "
                        f"[{item.source_id}]"
                    )
                    monthly.append(entry)
                    if fact.metric_type == NumericMetricType.SPENDING_OR_ARPU:
                        arpu.append(entry)
                    else:
                        benchmarks.append(entry)
                elif fact.unit == "currency_per_year":
                    entry = f"{label}/year [{item.source_id}]"
                    annual.append(entry)
                    if fact.metric_type == NumericMetricType.SPENDING_OR_ARPU:
                        arpu.append(entry)
                    else:
                        benchmarks.append(entry)
                else:
                    entry = f"{label} ({fact.unit}) [{item.source_id}]"
                    benchmarks.append(entry)
            else:
                # Never substitute selected currency when source currency is unspecified.
                unit_suffix = (
                    "/month"
                    if fact.unit == "currency_per_month"
                    else "/year"
                    if fact.unit == "currency_per_year"
                    else f" ({fact.unit})"
                )
                entry = f"{val_str}{unit_suffix} (currency unspecified) [{item.source_id}]"
                if fact.unit == "currency_per_month":
                    monthly.append(entry)
                elif fact.unit == "currency_per_year":
                    annual.append(entry)
                if fact.metric_type == NumericMetricType.SPENDING_OR_ARPU:
                    arpu.append(entry)
                else:
                    benchmarks.append(entry)
                unspec_note = (
                    f"Pricing figure from {item.source_id} omitted explicit currency; "
                    "retained without assuming or converting to the selected currency."
                )
                if unspec_note not in assumptions:
                    assumptions.append(unspec_note)
            if item.source_id not in source_ids:
                source_ids.append(item.source_id)

    if pricing_hint_annual is not None:
        assumptions.append(
            f"User-supplied annual revenue per customer assumption: "
            f"{currency} {pricing_hint_annual:,.2f}/year (not independently sourced)."
        )

    if not (benchmarks or monthly or annual or arpu or assumptions):
        return None

    return PricingAffordabilitySummary(
        pricing_benchmarks=benchmarks,
        monthly_prices=monthly,
        annual_prices=annual,
        arpu_estimates=arpu,
        spending_assumptions=assumptions,
        source_ids=source_ids,
    )


def build_conflicting_market_estimates(
    market_size_inputs: list[MarketSizingInput],
    *,
    used_input_ids: set[str],
    currency: str,  # noqa: ARG001 — intentionally never substituted for unspecified currency
) -> tuple[list[ConflictingMarketEstimate], set[str]]:
    """Detect >=1.5x divergences strictly among explicitly comparable market-size estimates.

    Requires ALL five comparability dimensions to be explicitly present and matching:
    - Explicit geography (never missing/unspecified)
    - Explicit reporting period (never missing/unspecified)
    - Explicit currency (never substituted with selected currency)
    - Explicit normalized unit and positive normalized value
    - Explicit compatible market definition (segment + category terms)

    Estimates missing any dimension or with different market definitions are never
    grouped as CONFLICTING and are retained separately as non-comparable evidence.
    """
    by_comparable_scope: dict[
        tuple[str, str, str, str, tuple[str, tuple[str, ...]]],
        list[MarketSizingInput],
    ] = {}
    for entry in market_size_inputs:
        if entry.normalized_value is None or entry.normalized_value <= 0:
            continue
        if not entry.source_id:
            continue
        explicit_geo = normalize_geography_name(entry.fact_geography)
        explicit_period = (entry.reporting_period or "").strip().casefold()
        explicit_currency = (entry.currency or "").strip().upper()
        explicit_unit = (entry.unit or "").strip().casefold()
        explicit_def = _explicit_market_definition_key(entry)

        # Do not treat missing values as compatible; skip non-comparable estimates.
        if not (
            explicit_geo
            and explicit_period
            and explicit_currency
            and explicit_unit
            and explicit_def
        ):
            continue

        scope_key = (
            explicit_geo.casefold(),
            explicit_period,
            explicit_currency,
            explicit_unit,
            explicit_def,
        )
        by_comparable_scope.setdefault(scope_key, []).append(entry)

    conflicts: list[ConflictingMarketEstimate] = []
    conflicting_input_ids: set[str] = set()

    for (geo_key, period_key, curr_key, _unit_key, _def_key), group in by_comparable_scope.items():
        distinct_sources = {item.source_id for item in group if item.source_id}
        if len(distinct_sources) < 2:
            continue
        values = [item.normalized_value for item in group if item.normalized_value is not None]
        min_val = min(values)
        max_val = max(values)
        if min_val <= 0 or (max_val / min_val) < 1.5:
            continue

        for item in group:
            conflicting_input_ids.add(item.input_id)

        source_refs = [
            EvidenceClassificationSourceRef(
                source_id=item.source_id or "unknown",
                title=item.source_title,
                url=item.source_url,
                excerpt=item.excerpt,
                reported_value=_format_reported_value(
                    item.original_value, item.original_unit, item.currency
                ),
                geography=item.fact_geography,
                reporting_period=item.reporting_period,
                reliability=item.reliability,
            )
            for item in group
        ]
        market_def_label = group[0].market_definition or "compatible market definition"
        preferred = list(
            dict.fromkeys(
                item.source_id
                for item in group
                if item.source_id and item.input_id in used_input_ids
            )
        )
        diff_expl = (
            f"Comparable sources report divergent {curr_key} market-size figures "
            f"({max_val / min_val:.1f}x spread) for geography='{group[0].fact_geography}', "
            f"period='{group[0].reporting_period}', and market definition='{market_def_label}', "
            "reflecting differences in publisher methodology or estimation scope."
        )
        selection_rationale = (
            f"Deterministic median baseline was computed across comparable eligible sources "
            f"({', '.join(preferred)}) rather than selecting the largest figure."
            if preferred
            else "Conflicting comparable estimates were not directly used in the active baseline."
        )
        conflicts.append(
            ConflictingMarketEstimate(
                scope_label=f"{group[0].fact_geography} · {group[0].reporting_period}",
                currency=curr_key,
                estimates=source_refs,
                difference_explanation=diff_expl,
                preferred_source_ids=preferred,
                selection_rationale=selection_rationale,
                prevents_direct_calculation=not bool(preferred),
            )
        )

    return conflicts, conflicting_input_ids


def annotate_tam_sam_som_transparency(
    breakdown: MarketSizeBreakdown,
    *,
    pricing_hint_used: bool,
    target_geography: str,
) -> None:
    """Populate additive TAM basis type, intermediate values, and segment labels."""
    tam = breakdown.tam
    if tam.value is None:
        tam.tam_basis_type = TAMBasisType.TAM_UNAVAILABLE
    elif tam.method == MarketSizingMethod.TOP_DOWN:
        tam.tam_basis_type = TAMBasisType.RESEARCH_BACKED_TAM
    elif pricing_hint_used:
        tam.tam_basis_type = TAMBasisType.ASSUMPTION_BASED_TAM
    else:
        tam.tam_basis_type = TAMBasisType.CALCULATED_TAM

    for tier_name, est in (("TAM", breakdown.tam), ("SAM", breakdown.sam), ("SOM", breakdown.som)):
        if est.value is not None:
            est.intermediate_values.setdefault("method", est.method.value)
            est.intermediate_values.setdefault(
                "final_result",
                f"{est.currency or breakdown.currency} {est.value} {est.unit or ''}".strip(),
            )
            if est.source_ids:
                est.intermediate_values.setdefault("source_ids", ", ".join(est.source_ids))
        if tier_name == "SAM" and not est.serviceable_or_obtainable_segment:
            est.serviceable_or_obtainable_segment = (
                f"Serviceable segment in {est.geography or target_geography}"
            )
        elif tier_name == "SOM" and not est.serviceable_or_obtainable_segment:
            est.serviceable_or_obtainable_segment = (
                f"Near-term obtainable share in {est.geography or target_geography}"
            )


def _tiers_using_input(
    input_id: str,
    breakdown: MarketSizeBreakdown,
) -> list[tuple[str, MarketSizeEstimate]]:
    tiers: list[tuple[str, MarketSizeEstimate]] = []
    for label, est in (("TAM", breakdown.tam), ("SAM", breakdown.sam), ("SOM", breakdown.som)):
        if input_id in est.input_ids and est.value is not None:
            tiers.append((label, est))
    return tiers


def _assess_tier_eligibility(
    *,
    entry: MarketSizingInput,
    geo_match: GeographyMatchStatus,
    breakdown: MarketSizeBreakdown,
    target_geography: str,
    tiers_used: list[tuple[str, MarketSizeEstimate]],
) -> TierEligibilityAssessment:
    """Compute independent TAM, SAM, and SOM eligibility separate from actual usage."""
    used_labels = [t[0] for t in tiers_used]
    actually_used = bool(used_labels)

    if entry.origin == "user_assumption":
        tam_ok = True
        tam_reason = (
            "Eligible as a declared user-supplied annual revenue assumption for bottom-up TAM "
            "(when paired with sourced target customer counts)."
        )
        sam_ok = True
        sam_reason = (
            "Eligible as a declared user-supplied annual revenue assumption for bottom-up SAM "
            "(when paired with serviceable customer counts or share)."
        )
        som_ok = True
        som_reason = (
            "Eligible as a declared user-supplied annual revenue assumption for bottom-up SOM "
            "(when paired with obtainable customer counts or share)."
        )
        unused_reason = (
            None
            if actually_used
            else (
                "Not used because top-down market-size baselines took precedence or compatible "
                "sourced customer counts were unavailable."
            )
        )
        return TierEligibilityAssessment(
            tam_eligible=tam_ok,
            tam_eligibility_reason=tam_reason,
            sam_eligible=sam_ok,
            sam_eligibility_reason=sam_reason,
            som_eligible=som_ok,
            som_eligibility_reason=som_reason,
            actually_used=actually_used,
            used_in_tiers=used_labels,  # type: ignore[arg-type]
            unused_reason=unused_reason,
        )

    # Check common structural / reliability / currency / period / definition gates.
    common_blocker: str | None = None
    if entry.reliability == EvidenceReliability.UNVERIFIED:
        common_blocker = "Excluded because source reliability is UNVERIFIED."
    elif entry.reliability == EvidenceReliability.CUSTOMER_SIGNAL:
        common_blocker = (
            "Excluded from direct quantitative TAM/SAM/SOM sizing because source reliability "
            "is CUSTOMER_SIGNAL (anecdotal community/review feedback retained for qualitative "
            "context)."
        )
    elif (
        not entry.source_id
        or not entry.source_id.startswith("SRC")
        or not (entry.excerpt or "").strip()
    ):
        common_blocker = "Excluded because traceable source ID or supporting excerpt is missing."
    elif entry.normalized_value is None or entry.normalized_value <= 0:
        common_blocker = "Excluded because positive normalized numeric value is missing or invalid."
    elif entry.exclusion_code == MarketSizeExclusionReason.CURRENCY_MISMATCH:
        common_blocker = (
            entry.exclusion_detail
            or f"Excluded due to currency mismatch with selected currency {breakdown.currency}."
        )
    elif not entry.reporting_period:
        common_blocker = "Excluded because explicit reporting year or forecast period is missing."

    if common_blocker is not None:
        return TierEligibilityAssessment(
            tam_eligible=False,
            tam_eligibility_reason=common_blocker,
            sam_eligible=False,
            sam_eligibility_reason=common_blocker,
            som_eligible=False,
            som_eligibility_reason=common_blocker,
            actually_used=actually_used,
            used_in_tiers=used_labels,  # type: ignore[arg-type]
            unused_reason=None,
        )

    # Role-specific tier eligibility
    if entry.role == NumericMetricType.MARKET_SIZE.value:
        if not entry.customer_segment or not entry.market_category:
            def_blocker = (
                "Excluded because market definition (customer segment or category terms) "
                "is incomplete or ambiguous."
            )
            return TierEligibilityAssessment(
                tam_eligible=False,
                tam_eligibility_reason=def_blocker,
                sam_eligible=False,
                sam_eligibility_reason=def_blocker,
                som_eligible=False,
                som_eligibility_reason=def_blocker,
                actually_used=actually_used,
                used_in_tiers=used_labels,  # type: ignore[arg-type]
                unused_reason=None,
            )

        fact_geo_norm = (normalize_geography_name(entry.fact_geography) or "").casefold()
        if geo_match == GeographyMatchStatus.EXPLICIT_MATCH:
            tam_ok = True
            tam_reason = (
                f"Eligible for target-geography ({target_geography}) top-down TAM baseline."
            )
            sam_ok = True
            sam_reason = (
                f"Eligible for target-geography ({target_geography}) top-down SAM baseline "
                "(when paired with a compatible Global TAM baseline)."
            )
        elif geo_match == GeographyMatchStatus.BROADER_GEOGRAPHY and fact_geo_norm == "global":
            tam_ok = True
            tam_reason = (
                f"Eligible for Global TAM baseline only (broader market scope; must not be "
                f"treated as {target_geography}-specific TAM)."
            )
            sam_ok = False
            sam_reason = (
                f"Global market estimate cannot be used as target-country ({target_geography}) SAM."
            )
        elif geo_match == GeographyMatchStatus.BROADER_GEOGRAPHY:
            tam_ok = False
            tam_reason = (
                f"Regional broader geography ('{entry.fact_geography}') does not match "
                f"Global or target-country ({target_geography}) TAM scope."
            )
            sam_ok = False
            sam_reason = (
                f"Regional broader geography ('{entry.fact_geography}') cannot be used as "
                f"target-country ({target_geography}) SAM."
            )
        elif geo_match == GeographyMatchStatus.EXPLICIT_MISMATCH:
            mismatch_msg = (
                f"Geography ('{entry.fact_geography}') does not match target geography "
                f"'{target_geography}' or Global."
            )
            tam_ok, tam_reason = False, mismatch_msg
            sam_ok, sam_reason = False, mismatch_msg
        elif geo_match == GeographyMatchStatus.INFERRED_FROM_CONTEXT:
            inferred_msg = (
                "Geography was only inferred from surrounding page context rather than stated "
                "explicitly beside the figure; excluded from direct geographic sizing."
            )
            tam_ok, tam_reason = False, inferred_msg
            sam_ok, sam_reason = False, inferred_msg
        else:
            unspec_msg = (
                "Geographic scope is unspecified; excluded from geographic TAM/SAM calculations."
            )
            tam_ok, tam_reason = False, unspec_msg
            sam_ok, sam_reason = False, unspec_msg

        som_ok = False
        som_reason = (
            "Total market-size baseline cannot directly compute SOM without a sourced "
            "obtainable share or customer capture target."
        )
    elif entry.role in {
        NumericMetricType.CUSTOMER_COUNT.value,
        NumericMetricType.SPENDING_OR_ARPU.value,
    }:
        is_target_geo = geo_match == GeographyMatchStatus.EXPLICIT_MATCH
        tam_ok = is_target_geo
        tam_reason = (
            f"Eligible as a bottom-up TAM input for '{target_geography}'."
            if is_target_geo
            else (
                f"Requires explicit target-geography ('{target_geography}') match "
                "for bottom-up TAM."
            )
        )
        sam_ok = is_target_geo
        sam_reason = (
            f"Eligible as a bottom-up SAM input for '{target_geography}' when paired with "
            "serviceable customer count or share."
            if is_target_geo
            else (
                f"Requires explicit target-geography ('{target_geography}') match "
                "for bottom-up SAM."
            )
        )
        som_ok = is_target_geo
        som_reason = (
            f"Eligible as a bottom-up SOM input for '{target_geography}' when paired with "
            "obtainable customer count or share."
            if is_target_geo
            else (
                f"Requires explicit target-geography ('{target_geography}') match "
                "for bottom-up SOM."
            )
        )
    elif entry.role == NumericMetricType.MARKET_SHARE.value:
        tam_ok = False
        tam_reason = "Market-share percentage narrows TAM into SAM and does not compute TAM."
        sam_ok = geo_match in {
            GeographyMatchStatus.EXPLICIT_MATCH,
            GeographyMatchStatus.BROADER_GEOGRAPHY,
        }
        sam_reason = (
            "Potentially eligible as a serviceable-share multiplier for SAM if clause wording, "
            "period, and market definition match the TAM baseline."
            if sam_ok
            else "Excluded from SAM due to missing or mismatching geography."
        )
        som_ok = False
        som_reason = "Market-share percentage is not treated as an obtainable SOM capture share."
    else:
        non_sizing_msg = (
            f"Metric role '{entry.role}' is contextual and not a direct TAM/SAM/SOM input."
        )
        tam_ok, tam_reason = False, non_sizing_msg
        sam_ok, sam_reason = False, non_sizing_msg
        som_ok, som_reason = False, non_sizing_msg

    unused_reason: str | None = None
    if (tam_ok or sam_ok or som_ok) and not actually_used:
        if entry.role == NumericMetricType.MARKET_SIZE.value and (
            breakdown.tam.method == MarketSizingMethod.BOTTOM_UP
        ):
            unused_reason = (
                "Eligible for top-down sizing, but bottom-up calculation took precedence."
            )
        elif entry.exclusion_detail:
            unused_reason = entry.exclusion_detail
        else:
            unused_reason = (
                "Eligible individually, but not selected into the final compatible cohort "
                "for the active calculation."
            )

    return TierEligibilityAssessment(
        tam_eligible=tam_ok,
        tam_eligibility_reason=tam_reason,
        sam_eligible=sam_ok,
        sam_eligibility_reason=sam_reason,
        som_eligible=som_ok,
        som_eligibility_reason=som_reason,
        actually_used=actually_used,
        used_in_tiers=used_labels,  # type: ignore[arg-type]
        unused_reason=unused_reason,
    )


def classify_and_explain_all(
    *,
    breakdown: MarketSizeBreakdown,
    evidence: list[MarketEvidenceItem],
    target_geography: str,
    pricing_hint_annual: float | None,
) -> None:
    """Populate 6-tier classifications, per-tier eligibility, usage, and explanations."""
    evidence_by_id = {item.source_id: item for item in evidence}
    market_size_inputs = [
        entry
        for entry in breakdown.estimation_inputs
        if entry.role == NumericMetricType.MARKET_SIZE.value
        and entry.origin == "sourced_evidence"
    ]
    used_ids = {
        iid
        for est in (breakdown.tam, breakdown.sam, breakdown.som)
        if est.value is not None
        for iid in est.input_ids
    }
    conflicts, conflicting_input_ids = build_conflicting_market_estimates(
        market_size_inputs,
        used_input_ids=used_ids,
        currency=breakdown.currency,
    )
    breakdown.conflicting_estimates = conflicts
    breakdown.pricing_summary = build_pricing_affordability_summary(
        evidence,
        pricing_hint_annual=pricing_hint_annual,
        currency=breakdown.currency,
    )

    conflict_by_input_id: dict[str, ConflictingMarketEstimate] = {}
    for c_rec in conflicts:
        ref_source_ids = {ref.source_id for ref in c_rec.estimates}
        for item in market_size_inputs:
            if item.input_id in conflicting_input_ids and item.source_id in ref_source_ids:
                conflict_by_input_id.setdefault(item.input_id, c_rec)

    for entry in breakdown.estimation_inputs:
        tiers = _tiers_using_input(entry.input_id, breakdown)

        # 1. User Assumption
        if entry.origin == "user_assumption":
            tier_elig = _assess_tier_eligibility(
                entry=entry,
                geo_match=GeographyMatchStatus.EXPLICIT_MATCH,
                breakdown=breakdown,
                target_geography=target_geography,
                tiers_used=tiers,
            )
            entry.tier_eligibility = tier_elig
            entry.eligible_for_tam_sam_som = (
                tier_elig.tam_eligible or tier_elig.sam_eligible or tier_elig.som_eligible
            )
            usage = EvidenceCalculationUsage(
                actually_used=tier_elig.actually_used,
                used_in_tiers=list(tier_elig.used_in_tiers),
                original_value=entry.value,
                original_unit=entry.unit,
                normalized_value=entry.value,
                currency=entry.currency,
                normalization_applied=False,
                formula=tiers[0][1].calculation if tiers else None,
                contribution_summary=(
                    f"Used as a declared user-supplied input in "
                    f"{', '.join(tier_elig.used_in_tiers)}."
                    if tiers
                    else None
                ),
                unused_reason=tier_elig.unused_reason,
            )
            entry.evidence_classification = EvidenceClassification.ASSUMPTION
            entry.confidence_note = (
                "User-provided assumption; not independently verified from external sources."
            )
            entry.explanation = EvidenceClassificationExplanation(
                classification=EvidenceClassification.ASSUMPTION,
                classification_reason=(
                    f"Value ({entry.currency or ''} {entry.value:,.2f} {entry.unit}) was "
                    "supplied by the user as an explicit pricing assumption rather than "
                    "extracted from external research."
                ),
                validation_checks=["positive_finite_numeric_value_checked"],
                failed_or_incomplete_checks=["no_independent_external_source"],
                geography_assessment=(
                    f"Applied to target geography '{entry.geography or target_geography}'."
                ),
                source_reliability_assessment="User-provided assumption (not an external source).",
                claim_support_assessment=(
                    "Assumption-only input; no external publication supports this figure."
                ),
                calculation_eligibility=entry.eligible_for_tam_sam_som,
                calculation_exclusion_reason=tier_elig.unused_reason,
                tier_eligibility=tier_elig,
                calculation_usage=usage,
                limitations=[
                    "TAM/SAM/SOM estimates incorporating this value are assumption-dependent."
                ],
                uncertainty_explanation=(
                    "Actual customer willingness to pay or realized ARPU may differ materially "
                    "from this assumed figure."
                ),
                recommended_verification_steps=[
                    "Validate annual revenue per customer via target customer interviews, "
                    "pilot invoices, or comparable competitor pricing benchmarks."
                ],
            )
            continue

        # 2. Sourced Evidence Input
        ev_item = evidence_by_id.get(entry.source_id or "")
        geo_match = classify_geography_match(
            fact_geography=entry.fact_geography,
            item_geography=ev_item.geography if ev_item else entry.geography,
            target_geography=target_geography,
        )
        entry.geography_match_status = geo_match

        corroborators: list[str] = []
        if entry.role == NumericMetricType.MARKET_SIZE.value:
            corroborators = _find_independent_corroborators(entry, market_size_inputs)
            entry.corroborated_by_source_ids = corroborators

        # Independent tier eligibility & actual usage (decoupled from classification)
        tier_elig = _assess_tier_eligibility(
            entry=entry,
            geo_match=geo_match,
            breakdown=breakdown,
            target_geography=target_geography,
            tiers_used=tiers,
        )
        entry.tier_eligibility = tier_elig
        any_tier_eligible = (
            tier_elig.tam_eligible or tier_elig.sam_eligible or tier_elig.som_eligible
        )
        entry.eligible_for_tam_sam_som = any_tier_eligible
        calc_exclusion = (
            None if any_tier_eligible else (entry.exclusion_detail or entry.exclusion_reason)
        )

        checks_passed: list[str] = []
        checks_failed: list[str] = []
        missing_for_comparison: list[str] = []

        if entry.source_id and entry.source_id.startswith("SRC"):
            checks_passed.append("traceable_source_id_present")
        else:
            checks_failed.append("missing_traceable_source_id")

        if entry.excerpt and entry.excerpt.strip():
            checks_passed.append("supporting_excerpt_present")
        else:
            checks_failed.append("missing_supporting_excerpt")

        if entry.normalized_value is not None and entry.normalized_value > 0:
            checks_passed.append("numeric_value_valid_and_normalized")
        else:
            checks_failed.append("invalid_or_missing_numeric_value")

        if entry.currency:
            if entry.exclusion_code == MarketSizeExclusionReason.CURRENCY_MISMATCH:
                checks_failed.append(
                    f"currency_mismatch ({entry.currency} vs {breakdown.currency})"
                )
            else:
                checks_passed.append(f"currency_explicit ({entry.currency})")
        else:
            checks_failed.append("currency_unspecified")
            missing_for_comparison.append("currency")

        if entry.reporting_period:
            checks_passed.append(f"reporting_period_explicit ({entry.reporting_period})")
        else:
            checks_failed.append("reporting_period_unspecified")
            missing_for_comparison.append("reporting_period")

        if geo_match == GeographyMatchStatus.EXPLICIT_MATCH:
            checks_passed.append(f"geography_explicit_match ({entry.fact_geography})")
            geo_assessment = (
                f"Explicitly matches target geography '{target_geography}'."
            )
        elif geo_match == GeographyMatchStatus.BROADER_GEOGRAPHY:
            checks_passed.append(f"geography_explicit_broader_scope ({entry.fact_geography})")
            geo_assessment = (
                f"Explicitly scoped to broader geography '{entry.fact_geography}' "
                f"(target is '{target_geography}'); eligible for Global TAM only if Global, "
                "never for target-country SAM."
            )
        elif geo_match == GeographyMatchStatus.EXPLICIT_MISMATCH:
            checks_passed.append(f"geography_explicit ({entry.fact_geography})")
            checks_failed.append(f"geography_mismatch_with_target ({entry.fact_geography})")
            geo_assessment = (
                f"Explicitly scoped to '{entry.fact_geography}', which differs from target "
                f"geography '{target_geography}'; retained for context but excluded from direct "
                "target-market calculations."
            )
        elif geo_match == GeographyMatchStatus.INFERRED_FROM_CONTEXT:
            checks_failed.append("geography_inferred_from_surrounding_page")
            missing_for_comparison.append("explicit_geography")
            geo_assessment = (
                f"Geographic scope was not explicit beside this figure; surrounding document "
                f"context mentions '{ev_item.geography if ev_item else entry.geography}' (marked "
                "as inferred and not treated as an explicit geographic claim)."
            )
        else:
            checks_failed.append("geography_unspecified")
            missing_for_comparison.append("explicit_geography")
            geo_assessment = (
                "No geographic scope was stated in the excerpt or source context; retained "
                "for context and excluded from geographic TAM/SAM/SOM calculations."
            )

        has_explicit_def = bool(entry.customer_segment and entry.market_category)
        if has_explicit_def:
            checks_passed.append(f"market_definition_explicit ({entry.market_definition})")
        elif entry.role == NumericMetricType.MARKET_SIZE.value:
            checks_failed.append("market_definition_incomplete_or_ambiguous")
            missing_for_comparison.append("market_definition")

        if entry.reliability in _CREDIBLE_RELIABILITIES:
            checks_passed.append(f"credible_publisher_domain ({entry.reliability.value})")
            pub_label = ev_item.publisher if ev_item and ev_item.publisher else "recognized domain"
            rel_assessment = (
                f"Publisher '{pub_label}' "
                f"is classified as {entry.reliability.value} (source identity credible, though "
                "primary report methodology is not independently audited)."
            )
        elif entry.reliability == EvidenceReliability.SECONDARY_RESEARCH:
            checks_passed.append("secondary_business_press_source")
            pub_label = ev_item.publisher if ev_item and ev_item.publisher else "business media"
            rel_assessment = (
                f"Secondary press source ({pub_label}); "
                "may summarize third-party reports without primary methodology."
            )
        elif entry.reliability == EvidenceReliability.CUSTOMER_SIGNAL:
            checks_passed.append("customer_community_signal")
            rel_assessment = (
                "Community/review platform signal; reflects anecdotal user feedback rather than "
                "representative market statistics."
            )
        else:
            checks_failed.append("source_reliability_unverified")
            rel_assessment = (
                "Publisher reliability could not be independently established from the source "
                "domain; retained for contextual analysis."
            )

        if corroborators:
            checks_passed.append(
                f"independently_corroborated_by ({', '.join(corroborators)})"
            )

        # Metadata completeness (independent of target-country calculation eligibility!)
        has_complete_metadata = bool(
            entry.source_id
            and entry.source_id.startswith("SRC")
            and (entry.excerpt or "").strip()
            and entry.normalized_value is not None
            and entry.normalized_value > 0
            and entry.currency
            and entry.reporting_period
            and geo_match
            in {
                GeographyMatchStatus.EXPLICIT_MATCH,
                GeographyMatchStatus.BROADER_GEOGRAPHY,
                GeographyMatchStatus.EXPLICIT_MISMATCH,
            }
            and (
                has_explicit_def
                or entry.role != NumericMetricType.MARKET_SIZE.value
            )
        )

        # Determine 6-tier EvidenceClassification (decoupled from calculation eligibility!)
        conflict_rec = conflict_by_input_id.get(entry.input_id)
        if conflict_rec is not None:
            classification = EvidenceClassification.CONFLICTING
            reason = conflict_rec.difference_explanation
            claim_support = (
                "Figure is directly excerpted from the source, but disagrees materially (>=1.5x) "
                "with another explicitly comparable source (matching geography, period, currency, "
                "unit, and market definition)."
            )
            uncertainty = (
                "Material spread across comparable sources indicates methodology or scope "
                "differences; audit primary reports before treating any single figure as "
                "definitive."
            )
            rec_steps = [
                "Inspect each conflicting source's primary methodology and market boundary.",
                "Verify whether figures represent revenue, GMV, or different sub-segments.",
            ]
        elif (
            entry.reliability == EvidenceReliability.UNVERIFIED
            and not corroborators
        ) or entry.exclusion_code == MarketSizeExclusionReason.MISSING_SOURCE_REFERENCE:
            classification = EvidenceClassification.UNVERIFIED
            reason = (
                "This estimate was retained because it contains a relevant numerical claim, "
                "but publisher reliability could not be independently established"
                + (
                    f" and comparable metadata is incomplete ({', '.join(missing_for_comparison)})."
                    if missing_for_comparison
                    else "."
                )
            )
            claim_support = (
                "Verbatim numeric excerpt was extracted from the retrieved page, but publisher "
                "credibility and primary methodology remain unverified."
            )
            uncertainty = (
                "Unverified web sources may republish outdated, misquoted, or promotional figures."
            )
            rec_steps = [
                "Corroborate this figure against an official statistical agency or recognized "
                "industry research report.",
                "Confirm publication date, geography, and market scope in the primary source.",
            ]
        elif geo_match == GeographyMatchStatus.INFERRED_FROM_CONTEXT:
            classification = EvidenceClassification.INFERRED
            reason = (
                "The numeric figure is extracted verbatim, but its geographic applicability "
                f"('{ev_item.geography if ev_item else entry.geography}') was inferred from "
                "surrounding document context rather than stated explicitly beside the number."
            )
            claim_support = (
                "Numeric value is source-excerpted, while geographic scope is a contextual "
                "inference and is not treated as an explicitly verified geographic claim."
            )
            uncertainty = (
                "The figure may refer to a different region or broader market than the page's "
                "general geographic context."
            )
            rec_steps = [
                f"Verify in the original publication whether the figure explicitly covers "
                f"{target_geography}."
            ]
        elif entry.reliability in _CREDIBLE_RELIABILITIES and has_complete_metadata:
            # VERIFIED means: credible publisher + direct verbatim excerpt + complete explicit
            # metadata (independent of whether it matches target country or is used in sizing).
            # Always distinguish single-source credible attribution vs independent corroboration.
            classification = EvidenceClassification.VERIFIED
            corrob_clause = (
                f" Independently corroborated within +/-25% by {', '.join(corroborators)}."
                if corroborators
                else (
                    " Single-source credible attribution (no independent second-source "
                    "corroboration retrieved)."
                )
            )
            reason = (
                f"Source attribution and metadata verified: retrieved from a recognized "
                f"{entry.reliability.value.replace('_', ' ')} domain with direct verbatim excerpt "
                f"and complete explicit metadata (geography={entry.fact_geography}, "
                f"currency={entry.currency}, period={entry.reporting_period}).{corrob_clause}"
            )
            claim_support = (
                "Directly supported by a verbatim excerpt from a recognized publisher and "
                f"independently corroborated by {', '.join(corroborators)}."
                if corroborators
                else (
                    "Directly supported by a verbatim excerpt from a single recognized publisher; "
                    "publisher domain credibility does not independently audit primary methodology."
                )
            )
            uncertainty = (
                "Even corroborated industry estimates depend on underlying research methodology; "
                "check primary report definitions."
                if corroborators
                else (
                    "Single-source estimate without independent corroboration; primary report "
                    "methodology has not been independently audited."
                )
            )
            rec_steps = [
                "Review the original publication to confirm segment definitions and base year."
            ] + (
                []
                if corroborators
                else ["Cross-check against a second independent institutional or industry source."]
            )
        else:
            classification = EvidenceClassification.PARTIALLY_SUPPORTED
            if corroborators and entry.reliability == EvidenceReliability.UNVERIFIED:
                reason = (
                    f"Extracted from an unverified web domain, but independently corroborated "
                    f"within +/-25% by credible source(s) {', '.join(corroborators)}."
                )
            elif missing_for_comparison:
                reason = (
                    "Claim is backed by a retrieved source excerpt, but cannot be directly "
                    "compared or fully verified because explicit metadata is missing: "
                    f"{', '.join(missing_for_comparison)}."
                )
            else:
                reason = (
                    "Claim is backed by a retrieved source excerpt, though publisher reliability "
                    f"({entry.reliability.value if entry.reliability else 'unknown'}) or metadata "
                    "checks remain partial."
                )
            claim_support = (
                "Source excerpt supports the extracted figure, though source credibility or "
                "explicit metadata completeness is partial."
            )
            uncertainty = (
                "Incomplete metadata prevents direct cross-source comparability and may limit "
                "calculation eligibility."
                if missing_for_comparison
                else "Secondary or partial provenance limits authoritative certainty."
            )
            rec_steps = [
                "Obtain primary-source confirmation for any missing geography, currency, "
                "reporting period, or market-definition metadata."
            ]

        entry.evidence_classification = classification
        entry.confidence_note = uncertainty

        primary_ref = EvidenceClassificationSourceRef(
            source_id=entry.source_id or "unknown",
            title=entry.source_title or (ev_item.title if ev_item else None),
            url=entry.source_url or (ev_item.url if ev_item else None),
            excerpt=entry.excerpt,
            reported_value=_format_reported_value(
                entry.original_value, entry.original_unit, entry.currency
            ),
            geography=entry.fact_geography or entry.geography,
            reporting_period=entry.reporting_period,
            reliability=entry.reliability,
        )
        supporting_sources = (
            list(conflict_rec.estimates) if conflict_rec is not None else [primary_ref]
        )
        if corroborators and conflict_rec is None:
            for corr_sid in corroborators:
                corr_ev = evidence_by_id.get(corr_sid)
                supporting_sources.append(
                    EvidenceClassificationSourceRef(
                        source_id=corr_sid,
                        title=corr_ev.title if corr_ev else None,
                        url=corr_ev.url if corr_ev else None,
                        excerpt=corr_ev.claim if corr_ev else None,
                        geography=corr_ev.geography if corr_ev else None,
                        reporting_period=corr_ev.reporting_period if corr_ev else None,
                        reliability=corr_ev.reliability if corr_ev else None,
                    )
                )

        usage = EvidenceCalculationUsage(
            actually_used=tier_elig.actually_used,
            used_in_tiers=list(tier_elig.used_in_tiers),
            original_value=entry.original_value,
            original_unit=entry.original_unit,
            normalized_value=entry.normalized_value,
            currency=entry.currency,
            normalization_applied=(
                entry.original_value is not None
                and entry.normalized_value is not None
                and not math.isclose(
                    float(entry.original_value),
                    float(entry.normalized_value),
                    rel_tol=1e-9,
                    abs_tol=0.0,
                )
            ),
            formula=tiers[0][1].calculation if tiers else None,
            contribution_summary=(
                f"Contributed to {', '.join(tier_elig.used_in_tiers)} "
                f"({tiers[0][1].method.value})."
                if tiers
                else None
            ),
            unused_reason=tier_elig.unused_reason,
        )

        entry.explanation = EvidenceClassificationExplanation(
            classification=classification,
            classification_reason=reason,
            supporting_source_ids=list(
                dict.fromkeys(ref.source_id for ref in supporting_sources if ref.source_id)
            ),
            supporting_sources=supporting_sources,
            supporting_excerpts=list(
                dict.fromkeys(ref.excerpt for ref in supporting_sources if ref.excerpt)
            ),
            validation_checks=checks_passed,
            failed_or_incomplete_checks=checks_failed,
            geography_assessment=geo_assessment,
            source_reliability_assessment=rel_assessment,
            claim_support_assessment=claim_support,
            calculation_eligibility=any_tier_eligible,
            calculation_exclusion_reason=calc_exclusion,
            tier_eligibility=tier_elig,
            calculation_usage=usage,
            limitations=[
                ev_item.reliability_note
                if ev_item is not None
                else "Web-retrieved evidence is not independently audited."
            ],
            uncertainty_explanation=uncertainty,
            recommended_verification_steps=rec_steps,
        )

    # 3. Propagate classification & explanation onto every MarketEvidenceItem
    inputs_by_source_id: dict[str, list[MarketSizingInput]] = {}
    for entry in breakdown.estimation_inputs:
        if entry.source_id:
            inputs_by_source_id.setdefault(entry.source_id, []).append(entry)

    for item in evidence:
        linked = inputs_by_source_id.get(item.source_id, [])
        if linked:
            primary_input = next(
                (e for e in linked if e.role == NumericMetricType.MARKET_SIZE.value),
                linked[0],
            )
            item.evidence_classification = primary_input.evidence_classification
            item.explanation = primary_input.explanation
            continue

        if item.reliability in _CREDIBLE_RELIABILITIES:
            cls = EvidenceClassification.PARTIALLY_SUPPORTED
            reason = (
                f"Qualitative evidence from recognized {item.reliability.value.replace('_', ' ')} "
                "source; contains no extracted numeric market-size figure."
            )
        elif item.reliability == EvidenceReliability.UNVERIFIED:
            cls = EvidenceClassification.UNVERIFIED
            reason = (
                "Qualitative web evidence from a domain whose reliability could not be "
                "independently established; retained for contextual analysis."
            )
        else:
            cls = EvidenceClassification.PARTIALLY_SUPPORTED
            reason = (
                f"Contextual qualitative signal ({item.reliability.value.replace('_', ' ')}); "
                "supports market context but not direct quantitative sizing."
            )
        qual_tier = TierEligibilityAssessment(
            tam_eligible=False,
            tam_eligibility_reason="Qualitative source contains no numeric TAM input.",
            sam_eligible=False,
            sam_eligibility_reason="Qualitative source contains no numeric SAM input.",
            som_eligible=False,
            som_eligibility_reason="Qualitative source contains no numeric SOM input.",
            actually_used=False,
            used_in_tiers=[],
            unused_reason=None,
        )
        item.evidence_classification = cls
        item.explanation = EvidenceClassificationExplanation(
            classification=cls,
            classification_reason=reason,
            supporting_source_ids=[item.source_id],
            supporting_sources=[
                EvidenceClassificationSourceRef(
                    source_id=item.source_id,
                    title=item.title,
                    url=item.url,
                    excerpt=item.claim,
                    geography=item.geography,
                    reporting_period=item.reporting_period,
                    reliability=item.reliability,
                )
            ],
            supporting_excerpts=[item.claim],
            validation_checks=["traceable_source_id_present", "supporting_excerpt_present"],
            failed_or_incomplete_checks=["no_extracted_numeric_market_size"],
            geography_assessment=(
                f"Context geography: {item.geography}."
                if item.geography
                else "No explicit geographic scope detected."
            ),
            source_reliability_assessment=item.reliability_note,
            claim_support_assessment=(
                "Qualitative excerpt directly retrieved from source; "
                "not a quantitative sizing input."
            ),
            calculation_eligibility=False,
            calculation_exclusion_reason=(
                "Qualitative source contains no numeric TAM/SAM/SOM input."
            ),
            tier_eligibility=qual_tier,
            calculation_usage=EvidenceCalculationUsage(
                actually_used=False,
                used_in_tiers=[],
                unused_reason=None,
            ),
            limitations=[item.reliability_note],
            uncertainty_explanation=(
                "Qualitative context cannot directly establish quantitative market size."
            ),
            recommended_verification_steps=[
                "Pair qualitative insights with primary quantitative market reports or "
                "official census data."
            ],
        )


__all__ = [
    "annotate_tam_sam_som_transparency",
    "build_conflicting_market_estimates",
    "build_pricing_affordability_summary",
    "classify_and_explain_all",
]
