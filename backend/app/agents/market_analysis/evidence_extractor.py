"""Deterministic extraction of structured evidence and numeric facts from search hits."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime

from app.agents.market_analysis.schemas import (
    EvidenceReliability,
    EvidenceType,
    ExtractedNumericFact,
    GeographyMatchStatus,
    GeographyOrigin,
    MarketEvidenceItem,
    MarketQueryCategory,
    MarketSearchHit,
    MarketSearchReport,
    NumericMetricType,
    PublisherTier,
)
from app.services.geography import (
    COMPILED_GEOGRAPHY_PATTERNS as _COMPILED_GEOGRAPHY_PATTERNS,
)
from app.services.geography import (
    GEOGRAPHY_ALIAS_LOOKUP as _GEOGRAPHY_ALIAS_LOOKUP,
)
from app.services.geography import (
    classify_geography_level,
    is_broader_geography,
    normalize_geography_name,
)
from app.services.geography import (
    compile_geography_regex as _compile_geography_regex,
)
from app.services.geography import (
    normalize_geography_key as _normalize_geography_key,
)

_KNOWN_PUBLISHERS: dict[str, tuple[str, EvidenceReliability]] = {
    "worldbank.org": ("World Bank", EvidenceReliability.OFFICIAL_STATISTICS),
    "data.worldbank.org": ("World Bank", EvidenceReliability.OFFICIAL_STATISTICS),
    "imf.org": ("International Monetary Fund", EvidenceReliability.OFFICIAL_STATISTICS),
    "oecd.org": ("OECD", EvidenceReliability.OFFICIAL_STATISTICS),
    "who.int": ("World Health Organization", EvidenceReliability.OFFICIAL_STATISTICS),
    "un.org": ("United Nations", EvidenceReliability.OFFICIAL_STATISTICS),
    "census.gov": ("U.S. Census Bureau", EvidenceReliability.OFFICIAL_STATISTICS),
    "sba.gov": ("U.S. Small Business Administration", EvidenceReliability.OFFICIAL_STATISTICS),
    "bls.gov": ("U.S. Bureau of Labor Statistics", EvidenceReliability.OFFICIAL_STATISTICS),
    "rbi.org.in": ("Reserve Bank of India", EvidenceReliability.OFFICIAL_STATISTICS),
    "msme.gov.in": ("Ministry of MSME (India)", EvidenceReliability.OFFICIAL_STATISTICS),
    "mospi.gov.in": ("MoSPI (India)", EvidenceReliability.OFFICIAL_STATISTICS),
    "niti.gov.in": ("NITI Aayog", EvidenceReliability.OFFICIAL_STATISTICS),
    "ons.gov.uk": ("UK Office for National Statistics", EvidenceReliability.OFFICIAL_STATISTICS),
    "ec.europa.eu": ("European Commission / Eurostat", EvidenceReliability.OFFICIAL_STATISTICS),
    "statista.com": ("Statista", EvidenceReliability.INDUSTRY_REPORT),
    "grandviewresearch.com": ("Grand View Research", EvidenceReliability.INDUSTRY_REPORT),
    "mckinsey.com": ("McKinsey & Company", EvidenceReliability.INDUSTRY_REPORT),
    "bain.com": ("Bain & Company", EvidenceReliability.INDUSTRY_REPORT),
    "bcg.com": ("Boston Consulting Group", EvidenceReliability.INDUSTRY_REPORT),
    "deloitte.com": ("Deloitte", EvidenceReliability.INDUSTRY_REPORT),
    "pwc.com": ("PwC", EvidenceReliability.INDUSTRY_REPORT),
    "kpmg.com": ("KPMG", EvidenceReliability.INDUSTRY_REPORT),
    "ey.com": ("EY", EvidenceReliability.INDUSTRY_REPORT),
    "gartner.com": ("Gartner", EvidenceReliability.INDUSTRY_REPORT),
    "idc.com": ("IDC", EvidenceReliability.INDUSTRY_REPORT),
    "forrester.com": ("Forrester", EvidenceReliability.INDUSTRY_REPORT),
    "ibef.org": ("India Brand Equity Foundation", EvidenceReliability.INDUSTRY_REPORT),
    "nasscom.in": ("NASSCOM", EvidenceReliability.INDUSTRY_REPORT),
    "imarcgroup.com": ("IMARC Group", EvidenceReliability.INDUSTRY_REPORT),
    "mordorintelligence.com": ("Mordor Intelligence", EvidenceReliability.INDUSTRY_REPORT),
    "fortunebusinessinsights.com": (
        "Fortune Business Insights",
        EvidenceReliability.INDUSTRY_REPORT,
    ),
    "marketsandmarkets.com": ("MarketsandMarkets", EvidenceReliability.INDUSTRY_REPORT),
    "precedenceresearch.com": ("Precedence Research", EvidenceReliability.INDUSTRY_REPORT),
    "researchandmarkets.com": ("Research and Markets", EvidenceReliability.INDUSTRY_REPORT),
    "alliedmarketresearch.com": ("Allied Market Research", EvidenceReliability.INDUSTRY_REPORT),
    "verifiedmarketresearch.com": ("Verified Market Research", EvidenceReliability.INDUSTRY_REPORT),
    "technavio.com": ("Technavio", EvidenceReliability.INDUSTRY_REPORT),
    "frost.com": ("Frost & Sullivan", EvidenceReliability.INDUSTRY_REPORT),
    "euromonitor.com": ("Euromonitor International", EvidenceReliability.INDUSTRY_REPORT),
    "ibisworld.com": ("IBISWorld", EvidenceReliability.INDUSTRY_REPORT),
    "spglobal.com": ("S&P Global", EvidenceReliability.INDUSTRY_REPORT),
    "fitchsolutions.com": ("Fitch Solutions", EvidenceReliability.INDUSTRY_REPORT),
    "eiu.com": ("Economist Intelligence Unit", EvidenceReliability.INDUSTRY_REPORT),
    "cbinsights.com": ("CB Insights", EvidenceReliability.INDUSTRY_REPORT),
    "pitchbook.com": ("PitchBook", EvidenceReliability.INDUSTRY_REPORT),
    "accenture.com": ("Accenture", EvidenceReliability.INDUSTRY_REPORT),
    "capgemini.com": ("Capgemini", EvidenceReliability.INDUSTRY_REPORT),
    "6wresearch.com": ("6Wresearch", EvidenceReliability.INDUSTRY_REPORT),
    "factmr.com": ("Fact.MR", EvidenceReliability.INDUSTRY_REPORT),
    "futuremarketinsights.com": ("Future Market Insights", EvidenceReliability.INDUSTRY_REPORT),
    "transparencymarketresearch.com": (
        "Transparency Market Research",
        EvidenceReliability.INDUSTRY_REPORT,
    ),
    "databridgemarketresearch.com": (
        "Data Bridge Market Research",
        EvidenceReliability.INDUSTRY_REPORT,
    ),
    "expertmarketresearch.com": ("Expert Market Research", EvidenceReliability.INDUSTRY_REPORT),
    "kenresearch.com": ("Ken Research", EvidenceReliability.INDUSTRY_REPORT),
    "redseer.com": ("Redseer Strategy Consultants", EvidenceReliability.INDUSTRY_REPORT),
    "coherentmarketinsights.com": (
        "Coherent Market Insights",
        EvidenceReliability.INDUSTRY_REPORT,
    ),
    "marketresearchfuture.com": ("Market Research Future", EvidenceReliability.INDUSTRY_REPORT),
    "persistencemarketresearch.com": (
        "Persistence Market Research",
        EvidenceReliability.INDUSTRY_REPORT,
    ),
    "maximizemarketresearch.com": (
        "Maximize Market Research",
        EvidenceReliability.INDUSTRY_REPORT,
    ),
    "sec.gov": ("U.S. Securities and Exchange Commission", EvidenceReliability.OFFICIAL_STATISTICS),
    "reuters.com": ("Reuters", EvidenceReliability.SECONDARY_RESEARCH),
    "bloomberg.com": ("Bloomberg", EvidenceReliability.SECONDARY_RESEARCH),
    "techcrunch.com": ("TechCrunch", EvidenceReliability.SECONDARY_RESEARCH),
    "forbes.com": ("Forbes", EvidenceReliability.SECONDARY_RESEARCH),
    "hbr.org": ("Harvard Business Review", EvidenceReliability.SECONDARY_RESEARCH),
    "economictimes.indiatimes.com": ("The Economic Times", EvidenceReliability.SECONDARY_RESEARCH),
    "livemint.com": ("Mint", EvidenceReliability.SECONDARY_RESEARCH),
    "moneycontrol.com": ("Moneycontrol", EvidenceReliability.SECONDARY_RESEARCH),
    "business-standard.com": ("Business Standard", EvidenceReliability.SECONDARY_RESEARCH),
    "financialexpress.com": ("Financial Express", EvidenceReliability.SECONDARY_RESEARCH),
    "inc42.com": ("Inc42", EvidenceReliability.SECONDARY_RESEARCH),
    "yourstory.com": ("YourStory", EvidenceReliability.SECONDARY_RESEARCH),
    "entrackr.com": ("Entrackr", EvidenceReliability.SECONDARY_RESEARCH),
    "vccircle.com": ("VCCircle", EvidenceReliability.SECONDARY_RESEARCH),
    "cnbc.com": ("CNBC", EvidenceReliability.SECONDARY_RESEARCH),
    "ft.com": ("Financial Times", EvidenceReliability.SECONDARY_RESEARCH),
    "wsj.com": ("The Wall Street Journal", EvidenceReliability.SECONDARY_RESEARCH),
    "globenewswire.com": ("GlobeNewswire", EvidenceReliability.SECONDARY_RESEARCH),
    "prnewswire.com": ("PR Newswire", EvidenceReliability.SECONDARY_RESEARCH),
    "businesswire.com": ("Business Wire", EvidenceReliability.SECONDARY_RESEARCH),
    "reddit.com": ("Reddit", EvidenceReliability.CUSTOMER_SIGNAL),
    "g2.com": ("G2", EvidenceReliability.CUSTOMER_SIGNAL),
    "capterra.com": ("Capterra", EvidenceReliability.CUSTOMER_SIGNAL),
    "trustpilot.com": ("Trustpilot", EvidenceReliability.CUSTOMER_SIGNAL),
    "trustradius.com": ("TrustRadius", EvidenceReliability.CUSTOMER_SIGNAL),
    "quora.com": ("Quora", EvidenceReliability.CUSTOMER_SIGNAL),
    "producthunt.com": ("Product Hunt", EvidenceReliability.CUSTOMER_SIGNAL),
    "news.ycombinator.com": ("Hacker News", EvidenceReliability.CUSTOMER_SIGNAL),
}

_OFFICIAL_DOMAIN_SUFFIXES = (
    ".gov",
    ".gov.in",
    ".gov.uk",
    ".gov.au",
    ".gov.sg",
    ".gov.ca",
    ".gc.ca",
    ".europa.eu",
    ".nic.in",
)

_RELIABILITY_NOTES: dict[EvidenceReliability, str] = {
    EvidenceReliability.OFFICIAL_STATISTICS: (
        "Retrieved from an official or institutional domain via web search; "
        "not independently audited and should be checked against the original publication."
    ),
    EvidenceReliability.INDUSTRY_REPORT: (
        "Retrieved from an industry research or consulting source via web search; "
        "estimates depend on publisher methodology and are not independently verified."
    ),
    EvidenceReliability.SECONDARY_RESEARCH: (
        "Retrieved from secondary business press via web search; "
        "may summarize third-party reports and is not independently verified."
    ),
    EvidenceReliability.CUSTOMER_SIGNAL: (
        "Retrieved from a community or review platform via web search; "
        "represents anecdotal customer sentiment rather than representative statistics."
    ),
    EvidenceReliability.UNVERIFIED: (
        "Retrieved from a general web page via Tavily search; "
        "source provenance and figures are unverified."
    ),
}

_SCALE_MAP: dict[str, tuple[str, float]] = {
    "trillion": ("trillion", 1_000_000_000_000.0),
    "tn": ("trillion", 1_000_000_000_000.0),
    "billion": ("billion", 1_000_000_000.0),
    "bn": ("billion", 1_000_000_000.0),
    "million": ("million", 1_000_000.0),
    "mn": ("million", 1_000_000.0),
    "thousand": ("thousand", 1_000.0),
    "crore": ("crore", 10_000_000.0),
    "crores": ("crore", 10_000_000.0),
    "lakh": ("lakh", 100_000.0),
    "lakhs": ("lakh", 100_000.0),
}

_CURRENCY_SYMBOL_MAP: dict[str, str] = {
    "$": "USD",
    "us$": "USD",
    "usd": "USD",
    "₹": "INR",
    "rs": "INR",
    "rs.": "INR",
    "inr": "INR",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
}

# Supports both Indian (e.g. 5,39,573 / 4,71,55,579) and international (e.g. 1,000,000) grouping.
_NUMBER_RE = r"(?:\d{1,2}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

_MARKET_SIZE_PREFIX_RE = re.compile(
    rf"(?P<currency>US\$|USD|INR|EUR|GBP|Rs\.?|\$|₹|€|£)\s*"
    rf"(?P<value>{_NUMBER_RE})\s*"
    r"(?P<scale>trillion|tn|billion|bn|million|mn|thousand|crores?|lakhs?)\b",
    re.IGNORECASE,
)

_MARKET_SIZE_SUFFIX_RE = re.compile(
    rf"(?P<value>{_NUMBER_RE})\s*"
    r"(?P<scale>trillion|tn|billion|bn|million|mn|crores?|lakhs?)\s*"
    r"(?P<currency>USD|INR|EUR|GBP)\b",
    re.IGNORECASE,
)

_CAGR_RE = re.compile(
    r"(?:cagr|compound\s+annual\s+growth\s+rate)\s*(?:of|at|is|estimated\s+at|projected\s+at)?\s*"
    r"(?P<val1>-?\d+(?:\.\d+)?)\s*%"
    r"|(?P<val2>-?\d+(?:\.\d+)?)\s*%\s*(?:cagr|compound\s+annual\s+growth\s+rate)",
    re.IGNORECASE,
)

_HISTORICAL_GROWTH_RE = re.compile(
    r"(?:grew|grow(?:ing|th)?|expanded|increased)\s*(?:by|at|rate\s+of)?\s*"
    r"(?P<val1>-?\d+(?:\.\d+)?)\s*%"
    r"|(?P<val2>-?\d+(?:\.\d+)?)\s*%\s*(?:yoy|year[- ]over[- ]year|annual\s+growth)",
    re.IGNORECASE,
)

_CUSTOMER_COUNT_RE = re.compile(
    rf"\b(?P<value>{_NUMBER_RE})\s*"
    r"(?P<scale>million|mn|thousand|crores?|lakhs?|billion|bn)?\s+"
    r"(?:registered\s+|active\s+|independent\s+|small\s+and\s+medium\s+|small\s+)?"
    r"(?P<entity>msmes?|smbs?|smes?|businesses|enterprises|companies|firms|clinics|"
    r"hospitals|doctors|physicians|merchants|retailers|kirana\s+stores|stores|"
    r"restaurants|pharmacies|schools|universities|students|farmers|households|"
    r"fleets|warehouses|customers|users|subscribers)\b",
    re.IGNORECASE,
)

_ARPU_RE = re.compile(
    r"(?:(?:arpu|average\s+annual\s+spend(?:ing)?|annual\s+spend(?:ing)?|"
    r"annual\s+revenue\s+per\s+(?:user|customer|account)|average\s+contract\s+value|acv)\s*"
    r"(?:of|is|at)?\s*)?"
    r"(?P<currency>US\$|USD|INR|EUR|GBP|Rs\.?|\$|₹|€|£)\s*"
    rf"(?P<value>{_NUMBER_RE})\s*"
    r"(?:(?P<period>per\s+year|/\s*year|annually|per\s+annum|/\s*yr|per\s+month|/\s*month|monthly)"
    r"|\s+per\s+(?:customer|user|clinic|store|business|smb|sme)\s+"
    r"(?P<period2>per\s+year|annually|per\s+month|monthly))",
    re.IGNORECASE,
)
_WILLINGNESS_TO_PAY_RE = re.compile(
    r"\b(?:willingness[- ]to[- ]pay|would\s+pay|customer\s+budget|budget\s+benchmark)\b",
    re.IGNORECASE,
)
_SUBSCRIPTION_PRICE_RE = re.compile(
    r"\b(?:subscription\s+(?:price|pricing|fee|tier)|pricing\s+(?:tier|plan)|"
    r"monthly\s+subscription|annual\s+subscription|vendor\s+pricing|"
    r"vendor\s+(?:price|charge|fee)|competitor\s+(?:price|pricing)|"
    r"listed\s+(?:price|subscription))\b",
    re.IGNORECASE,
)
_ONE_TIME_LICENSE_RE = re.compile(
    r"(?:(?:one[- ]time|perpetual|lifetime)\s+(?:software\s+)?licen[cs]e\s+"
    r"(?:fee|price)\s*(?:of|is|:)?\s*|"
    r"(?:one[- ]time|perpetual|lifetime)\s+(?:software\s+)?licen[cs]e\s+"
    r"(?:fee|price)\s+(?:of\s+)?)(?P<currency>US\$|USD|INR|EUR|GBP|Rs\.?|\$|₹|€|£)\s*"
    rf"(?P<value>{_NUMBER_RE})"
    r"|(?P<currency_after>US\$|USD|INR|EUR|GBP|Rs\.?|\$|₹|€|£)\s*"
    rf"(?P<value_after>{_NUMBER_RE})\s+"
    r"(?:one[- ]time|perpetual|lifetime)\s+(?:software\s+)?licen[cs]e\s+"
    r"(?:fee|price)",
    re.IGNORECASE,
)
_MEASURE_CLAUSE_BOUNDARY_RE = re.compile(
    r";|,|\b(?:but|whereas|however|while|and)\b", re.IGNORECASE
)

_MARKET_SHARE_RE = re.compile(
    r"(?:market\s+share\s+of|accounts?\s+for|represents?|adoption\s+rate\s+of|"
    r"penetration\s+(?:rate\s+)?of|addressable\s+share\s+of)\s*"
    r"(?P<val1>\d+(?:\.\d+)?)\s*%"
    r"|(?P<val2>\d+(?:\.\d+)?)\s*%\s*(?:market\s+share|of\s+the\s+market|"
    r"adoption\s+rate|addressable)",
    re.IGNORECASE,
)

_FORECAST_RANGE_RE = re.compile(
    r"\b(?P<start>20\d{2})\s*(?:[-–—]|to)\s*(?P<end>20\d{2})\b",
    re.IGNORECASE,
)

_YEAR_RE = re.compile(r"\b(20[0-4]\d|199\d)\b")
_CURRENCY_AMOUNT_PREFIX_RE = re.compile(
    r"(?:US\$|USD|INR|EUR|GBP|Rs\.?|\$|\u20b9|\u20ac|\u00a3)\s*$",
    re.IGNORECASE,
)
_CURRENCY_AMOUNT_SUFFIX_RE = re.compile(
    r"^\s*(?:(?:trillion|tn|billion|bn|million|mn|thousand|crores?|lakhs?)\s*)?"
    r"(?:USD|INR|EUR|GBP)\b",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _normalize_fact_scope(value: str | None, *, is_period: bool = False) -> str | None:
    """Normalize scope formatting without inferring geography or market equivalence."""
    if not value:
        return None
    normalized = re.sub(r"\s+", " ", value.strip().casefold())
    if is_period:
        normalized = re.sub(r"\s*[-–—]\s*", "-", normalized)
    return normalized or None


def _classify_domain(domain: str | None) -> tuple[str | None, EvidenceReliability]:
    """Resolve known publisher and reliability tier without fabricating unknown publishers."""
    if not domain:
        return None, EvidenceReliability.UNVERIFIED

    host = domain.strip().lower()
    if host.startswith("www."):
        host = host[4:]

    # Exact match or parent domain match in known registry.
    for known_domain, (publisher, reliability) in _KNOWN_PUBLISHERS.items():
        if host == known_domain or host.endswith(f".{known_domain}"):
            return publisher, reliability

    if any(host.endswith(suffix) for suffix in _OFFICIAL_DOMAIN_SUFFIXES):
        return None, EvidenceReliability.OFFICIAL_STATISTICS

    return None, EvidenceReliability.UNVERIFIED


_TIER3_PRESS_AND_TRADE_DOMAINS: frozenset[str] = frozenset(
    {
        "globenewswire.com",
        "prnewswire.com",
        "businesswire.com",
        "einpresswire.com",
    }
)


def classify_publisher_tier(
    domain: str | None,
    reliability: EvidenceReliability | None = None,
) -> PublisherTier:
    """Classify a source domain into Tier 1..Tier 4 credibility (separate from verification)."""
    host = (domain or "").strip().lower()
    if host.startswith("www."):
        host = host[4:]
    if host and any(
        host == d or host.endswith(f".{d}") for d in _TIER3_PRESS_AND_TRADE_DOMAINS
    ):
        return "tier_3"
    resolved_rel = reliability if reliability is not None else _classify_domain(domain)[1]
    if resolved_rel in {
        EvidenceReliability.OFFICIAL_STATISTICS,
        EvidenceReliability.INDUSTRY_REPORT,
    }:
        return "tier_1"
    if resolved_rel == EvidenceReliability.SECONDARY_RESEARCH:
        return "tier_2"
    return "tier_4"


def classify_source_reliability(
    domain: str | None,
) -> tuple[str | None, EvidenceReliability, str]:
    """Public wrapper around `_classify_domain` returning `(publisher, reliability, note)`."""
    publisher, reliability = _classify_domain(domain)
    return publisher, reliability, _RELIABILITY_NOTES[reliability]


def _parse_number(raw: str) -> float | None:
    try:
        value = float(raw.replace(",", "").strip())
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def _normalize_currency(raw: str) -> str | None:
    return _CURRENCY_SYMBOL_MAP.get(raw.strip().lower())


def _extract_forecast_and_year(text: str) -> tuple[int | None, str | None]:
    forecast_match = _FORECAST_RANGE_RE.search(text)
    forecast_period: str | None = None
    year: int | None = None
    if forecast_match:
        prefix = text[max(0, forecast_match.start() - 16):forecast_match.start()]
        suffix = text[forecast_match.end():forecast_match.end() + 32]
        if not (
            _CURRENCY_AMOUNT_PREFIX_RE.search(prefix)
            or _CURRENCY_AMOUNT_SUFFIX_RE.search(suffix)
        ):
            start = int(forecast_match.group("start"))
            end = int(forecast_match.group("end"))
            if start < end <= 2060:
                forecast_period = f"{start}-{end}"
                year = start
    if year is None:
        years = list(_year_matches(text))
        if years:
            year = int(years[0].group(0))
    return year, forecast_period


def _year_matches(text: str) -> list[re.Match[str]]:
    """Return year-shaped tokens except values immediately following a currency marker."""
    years: list[re.Match[str]] = []
    for match in _YEAR_RE.finditer(text):
        prefix = text[max(0, match.start() - 16):match.start()]
        suffix = text[match.end():match.end() + 32]
        if (
            _CURRENCY_AMOUNT_PREFIX_RE.search(prefix)
            or _CURRENCY_AMOUNT_SUFFIX_RE.search(suffix)
        ):
            continue
        years.append(match)
    return years


def _detect_geography(
    text: str, target_geography: str, start: int | None = None, end: int | None = None
) -> str | None:
    """Resolve geography from an exact mention nearest to this fact's numeric span."""
    def custom_geo_pattern(value: str) -> re.Pattern[str]:
        parts = re.split(r"[\s.-]+", value.strip())
        body = r"[\s.-]+".join(re.escape(part) for part in parts if part)
        return (
            re.compile(rf"(?<![\w]){body}(?![\w])", re.IGNORECASE)
            if body
            else re.compile(r"(?!)")
        )

    target = target_geography.strip()
    target_entry = _GEOGRAPHY_ALIAS_LOOKUP.get(_normalize_geography_key(target))
    target_canonical = target_entry[0] if target_entry is not None else None

    mentions: list[tuple[int, int, str]] = []
    if target_entry is not None:
        target_re = _compile_geography_regex(target_entry[0], target_entry[1])
        mentions.extend((m.start(), m.end(), target_geography) for m in target_re.finditer(text))
    elif target:
        mentions.extend(
            (m.start(), m.end(), target_geography)
            for m in custom_geo_pattern(target).finditer(text)
        )

    for canonical, pattern, _ in _COMPILED_GEOGRAPHY_PATTERNS:
        if target_canonical is not None and canonical == target_canonical:
            continue
        for m in pattern.finditer(text):
            if not any(left <= m.start() and m.end() <= right for left, right, _ in mentions):
                mentions.append((m.start(), m.end(), canonical))

    if not mentions:
        return None
    if start is None:
        kinds = {label for _, _, label in mentions}
        return next(iter(kinds)) if len(kinds) == 1 else None
    center = (start + (end if end is not None else start)) / 2
    distances = [
        (min(abs(center - left), abs(center - right)), label)
        for left, right, label in mentions
    ]
    nearest = min(distance for distance, _ in distances)
    labels = {label for distance, label in distances if distance == nearest}
    return next(iter(labels)) if len(labels) == 1 else None


def detect_explicit_geography(text: str, target_geography: str = "") -> str | None:
    """Return a single unambiguous geography explicitly mentioned in `text`, else None.

    Returns None when no recognized geography is mentioned or when multiple
    conflicting/ambiguous geographies appear in the same passage.
    """
    if not text or not text.strip():
        return None
    return _detect_geography(text, target_geography, start=None, end=None)


def classify_geography_match(
    *,
    fact_geography: str | None,
    item_geography: str | None,
    target_geography: str,
) -> GeographyMatchStatus:
    """Distinguish explicit match, mismatch, unspecified, broader, and inferred geography."""
    target_norm = (
        normalize_geography_name(target_geography) or target_geography.strip()
    ).casefold()
    if fact_geography and fact_geography.strip():
        fact_norm = (normalize_geography_name(fact_geography) or fact_geography.strip()).casefold()
        if fact_norm == target_norm:
            return GeographyMatchStatus.EXPLICIT_MATCH
        if is_broader_geography(fact_geography):
            return GeographyMatchStatus.BROADER_GEOGRAPHY
        return GeographyMatchStatus.EXPLICIT_MISMATCH
    if item_geography and item_geography.strip():
        return GeographyMatchStatus.INFERRED_FROM_CONTEXT
    return GeographyMatchStatus.UNSPECIFIED


def _short_excerpt(
    sentence: str, max_len: int = 220, *, start: int | None = None, end: int | None = None
) -> str:
    cleaned = re.sub(r"\s+", " ", sentence).strip()
    if len(cleaned) <= max_len:
        return cleaned
    if start is None:
        return cleaned[: max_len - 3].rstrip() + "..."
    clean_start = len(re.sub(r"\s+", " ", sentence[:start]))
    clean_end = len(re.sub(r"\s+", " ", sentence[:end or start]))
    width = max_len - 6
    left = max(0, clean_start - max(0, (width - (clean_end - clean_start)) // 2))
    left = min(left, max(0, len(cleaned) - width))
    right = min(len(cleaned), left + width)
    return (
        ("..." if left else "")
        + cleaned[left:right].strip()
        + ("..." if right < len(cleaned) else "")
    )


_MARKET_CONTEXT_BEFORE_RE = re.compile(
    r"\b(?:market|industry)\b.{0,60}\b(?:size|value|valuation|revenue|"
    r"(?:was|is)\s+valued\s+at|reached|stood\s+at|(?:was|is)\s+worth|is|was)\b.{0,30}$",
    re.IGNORECASE,
)
_MARKET_CONTEXT_AFTER_RE = re.compile(
    r"^.{0,30}\b(?:market|industry)\s+(?:size|value|valuation|revenue)\b",
    re.IGNORECASE,
)
_NON_MARKET_AMOUNT_CONTEXT_RE = re.compile(
    r"\b(?:fundrais(?:e|ing)|raised|raising|investment|invested|funding|"
    r"series\s+[a-f]\s+(?:round|funding)|"
    r"(?:company|vendor|startup|firm|business)(?:'s)?\s+(?:revenue|valuation|worth)|"
    r"(?:revenue|valuation)\s+of\s+(?:the\s+)?(?:company|vendor|startup|firm|business))\b",
    re.IGNORECASE,
)


def _has_market_size_context(sentence: str, start: int, end: int) -> bool:
    clause = _clause_for_match(sentence, start, end)
    relative_start = start - (sentence.find(clause) if clause else 0)
    relative_end = end - (sentence.find(clause) if clause else 0)
    before = clause[:relative_start]
    after = clause[relative_end:]
    market_context = _MARKET_CONTEXT_BEFORE_RE.search(
        before
    ) or _MARKET_CONTEXT_AFTER_RE.search(after)
    if not market_context:
        return False
    local_context = clause[max(0, relative_start - 90):min(len(clause), relative_end + 50)]
    return not _NON_MARKET_AMOUNT_CONTEXT_RE.search(local_context)


def _clause_for_match(sentence: str, start: int, end: int) -> str:
    left = 0
    right = len(sentence)
    for boundary in _MEASURE_CLAUSE_BOUNDARY_RE.finditer(sentence):
        if boundary.end() <= start:
            left = boundary.end()
        elif boundary.start() >= end:
            right = boundary.start()
            break
    return sentence[left:right]


def extract_numeric_facts(
    text: str,
    *,
    target_geography: str,
    page_title: str | None = None,
) -> list[ExtractedNumericFact]:
    """Deterministically extract structured numeric market facts from retrieved text."""
    if not text or not text.strip():
        return []

    # Unambiguous page-level geography from the page title only (never from target_geography).
    unambiguous_title_geo = (
        detect_explicit_geography(page_title, target_geography)
        if page_title and page_title.strip()
        else None
    )

    def _resolve_fact_geography(
        sentence: str, start: int, end: int
    ) -> tuple[str | None, GeographyOrigin, str | None]:
        explicit = _detect_geography(sentence, target_geography, start, end)
        if explicit:
            return explicit, "explicit_in_fact", explicit
        # Inherit unambiguous page-title geography ONLY when the sentence itself has no
        # competing geography mention (e.g. a table row under "India Laundry Services Market").
        if (
            unambiguous_title_geo
            and _detect_geography(sentence, target_geography, None, None) is None
        ):
            return (
                unambiguous_title_geo,
                "inherited_from_page_title",
                f"Inherited from unambiguous page title: '{(page_title or '').strip()[:120]}'",
            )
        return None, "unspecified", None

    facts: list[ExtractedNumericFact] = []
    seen_keys: set[
        tuple[str, float, str, str | None, int | None, str | None, str | None]
    ] = set()
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]

    def add_fact(fact: ExtractedNumericFact) -> None:
        key = (
            fact.metric_type.value,
            round(fact.value, 6),
            fact.unit,
            fact.currency,
            fact.year,
            _normalize_fact_scope(fact.geography),
            _normalize_fact_scope(fact.forecast_period, is_period=True),
        )
        if key not in seen_keys:
            seen_keys.add(key)
            facts.append(fact)

    for sentence in sentences:
        year, forecast_period = _extract_forecast_and_year(sentence)
        for match in _ONE_TIME_LICENSE_RE.finditer(sentence):
            raw_value = match.group("value") or match.group("value_after")
            raw_currency = match.group("currency") or match.group("currency_after")
            value = _parse_number(raw_value or "")
            currency = _normalize_currency(raw_currency or "")
            if value is None or value <= 0 or currency is None:
                continue
            add_fact(
                ExtractedNumericFact(
                    metric_type=NumericMetricType.ONE_TIME_LICENSE_FEE,
                    value=value,
                    normalized_value=value,
                    unit="currency_one_time",
                    currency=currency,
                    geography=_detect_geography(
                        sentence, target_geography, match.start(), match.end()
                    ),
                    year=year,
                    forecast_period=None,
                    raw_excerpt=_short_excerpt(sentence, start=match.start(), end=match.end()),
                )
            )

        # 1. Monetary market size figures (prefix & suffix forms)
        for pattern in (_MARKET_SIZE_PREFIX_RE, _MARKET_SIZE_SUFFIX_RE):
            for match in pattern.finditer(sentence):
                value = _parse_number(match.group("value"))
                currency = _normalize_currency(match.group("currency"))
                scale_info = _SCALE_MAP.get(match.group("scale").strip().lower())
                if value is None or value <= 0 or currency is None or scale_info is None:
                    continue
                if not _has_market_size_context(sentence, match.start(), match.end()):
                    continue
                unit_name, multiplier = scale_info
                normalized = value * multiplier
                if not math.isfinite(normalized):
                    continue
                nearby_years = _year_matches(sentence)
                fact_year = min(nearby_years, key=lambda year_match: min(
                    abs(year_match.start() - match.end()), abs(match.start() - year_match.end())
                )).group(0) if nearby_years else None
                fact_forecast = (
                    forecast_period
                    if fact_year and forecast_period and fact_year in forecast_period
                    else None
                )
                fact_geo, geo_origin, geo_evidence = _resolve_fact_geography(
                    sentence, match.start(), match.end()
                )
                add_fact(
                    ExtractedNumericFact(
                        metric_type=NumericMetricType.MARKET_SIZE,
                        value=value,
                        raw_value_text=match.group(0).strip(),
                        normalized_value=normalized,
                        unit=unit_name,
                        currency=currency,
                        geography=fact_geo,
                        geography_origin=geo_origin,
                        geography_evidence=geo_evidence,
                        geography_level=classify_geography_level(fact_geo),
                        year=int(fact_year) if fact_year else None,
                        forecast_period=fact_forecast,
                        raw_excerpt=_short_excerpt(sentence, start=match.start(), end=match.end()),
                    )
                )

        # 2. CAGR figures
        cagr_found_in_sentence = False
        for match in _CAGR_RE.finditer(sentence):
            raw_val = match.group("val1") or match.group("val2")
            if raw_val is None:
                continue
            value = _parse_number(raw_val)
            if value is None or value < -100.0 or value > 500.0:
                continue
            cagr_found_in_sentence = True
            add_fact(
                ExtractedNumericFact(
                    metric_type=NumericMetricType.CAGR,
                    value=value,
                    normalized_value=value,
                    unit="percent",
                    currency=None,
                    geography=_detect_geography(
                        sentence, target_geography, match.start(), match.end()
                    ),
                    year=year,
                    forecast_period=forecast_period,
                    raw_excerpt=_short_excerpt(sentence, start=match.start(), end=match.end()),
                )
            )

        # 3. Historical growth rates (only when sentence is not reporting CAGR)
        if not cagr_found_in_sentence:
            for match in _HISTORICAL_GROWTH_RE.finditer(sentence):
                raw_val = match.group("val1") or match.group("val2")
                if raw_val is None:
                    continue
                value = _parse_number(raw_val)
                if value is None or value < -100.0 or value > 500.0:
                    continue
                add_fact(
                    ExtractedNumericFact(
                        metric_type=NumericMetricType.HISTORICAL_GROWTH,
                        value=value,
                        normalized_value=value,
                        unit="percent",
                        currency=None,
                        geography=_detect_geography(
                        sentence, target_geography, match.start(), match.end()
                    ),
                        year=year,
                        forecast_period=forecast_period,
                        raw_excerpt=_short_excerpt(sentence, start=match.start(), end=match.end()),
                    )
                )

        # 4. Customer / business population counts
        for match in _CUSTOMER_COUNT_RE.finditer(sentence):
            # Skip monetary prefixes immediately before the number (e.g., "$50 million companies")
            prefix = sentence[max(0, match.start() - 4) : match.start()]
            if any(sym in prefix for sym in ("$", "₹", "€", "£")):
                continue
            value = _parse_number(match.group("value"))
            if value is None or value <= 0:
                continue
            raw_scale = (match.group("scale") or "").strip().lower()
            if raw_scale and raw_scale in _SCALE_MAP:
                unit_name, multiplier = _SCALE_MAP[raw_scale]
                normalized = value * multiplier
            else:
                # Ignore tiny standalone counts like "2 businesses" unless scaled or >= 100
                if value < 100:
                    continue
                unit_name = "customers"
                normalized = value
            add_fact(
                ExtractedNumericFact(
                    metric_type=NumericMetricType.CUSTOMER_COUNT,
                    value=value,
                    normalized_value=normalized,
                    unit=unit_name,
                    currency=None,
                    geography=_detect_geography(
                        sentence, target_geography, match.start(), match.end()
                    ),
                    year=year,
                    forecast_period=None,
                    raw_excerpt=_short_excerpt(sentence, start=match.start(), end=match.end()),
                )
            )

        # 5. Annual spending / ARPU
        for match in _ARPU_RE.finditer(sentence):
            value = _parse_number(match.group("value"))
            currency = _normalize_currency(match.group("currency"))
            period = (match.group("period") or match.group("period2") or "").strip().lower()
            if value is None or value <= 0 or currency is None or not period:
                continue
            if "month" in period:
                annualized = value * 12.0
                unit_name = "currency_per_month"
            else:
                annualized = value
                unit_name = "currency_per_year"
            measure_clause = _clause_for_match(sentence, match.start(), match.end())
            if _WILLINGNESS_TO_PAY_RE.search(measure_clause):
                metric_type = NumericMetricType.WILLINGNESS_TO_PAY
                normalized_value = value
            elif _SUBSCRIPTION_PRICE_RE.search(measure_clause):
                metric_type = NumericMetricType.SUBSCRIPTION_PRICE
                normalized_value = value
            else:
                metric_type = NumericMetricType.SPENDING_OR_ARPU
                normalized_value = annualized
            add_fact(
                ExtractedNumericFact(
                    metric_type=metric_type,
                    value=value,
                    normalized_value=normalized_value,
                    unit=unit_name,
                    currency=currency,
                    geography=_detect_geography(
                        sentence, target_geography, match.start(), match.end()
                    ),
                    year=year,
                    forecast_period=None,
                    raw_excerpt=_short_excerpt(sentence, start=match.start(), end=match.end()),
                )
            )

        # 6. Market share / adoption rate percentages
        for match in _MARKET_SHARE_RE.finditer(sentence):
            raw_val = match.group("val1") or match.group("val2")
            if raw_val is None:
                continue
            value = _parse_number(raw_val)
            if value is None or value <= 0 or value > 100:
                continue
            add_fact(
                ExtractedNumericFact(
                    metric_type=NumericMetricType.MARKET_SHARE,
                    value=value,
                    normalized_value=value / 100.0,
                    unit="percent",
                    currency=None,
                    geography=_detect_geography(
                        sentence, target_geography, match.start(), match.end()
                    ),
                    year=year,
                    forecast_period=None,
                    raw_excerpt=_short_excerpt(sentence, start=match.start(), end=match.end()),
                )
            )

    return facts


def _select_evidence_type(
    reliability: EvidenceReliability,
    numeric_facts: list[ExtractedNumericFact],
    categories: list[MarketQueryCategory],
) -> EvidenceType:
    if numeric_facts:
        if reliability == EvidenceReliability.OFFICIAL_STATISTICS:
            return EvidenceType.PUBLISHED_STATISTIC
        has_size_or_cagr = any(
            fact.metric_type in {NumericMetricType.MARKET_SIZE, NumericMetricType.CAGR}
            for fact in numeric_facts
        )
        if has_size_or_cagr:
            return EvidenceType.INDUSTRY_ESTIMATE
        return EvidenceType.PUBLISHED_STATISTIC
    if (
        reliability == EvidenceReliability.CUSTOMER_SIGNAL
        or MarketQueryCategory.CUSTOMER_PAIN_POINTS in categories
    ):
        return EvidenceType.CUSTOMER_FEEDBACK
    return EvidenceType.QUALITATIVE_FINDING


def _build_claim(hit: MarketSearchHit) -> str:
    content = re.sub(r"\s+", " ", (hit.content or "").strip())
    if content:
        return content[:360].rstrip() + ("..." if len(content) > 360 else "")
    title = (hit.title or "").strip()
    if title:
        return title
    return "Retrieved source snippet contained no extractable body text."


class MarketEvidenceExtractor:
    """Converts deduplicated Tavily search results into structured MarketEvidenceItem records."""

    def extract(
        self,
        search_report: MarketSearchReport,
        *,
        target_geography: str,
    ) -> list[MarketEvidenceItem]:
        """Convert search hits into validated, source-ID-indexed MarketEvidenceItem records."""
        items: list[MarketEvidenceItem] = []
        retrieved_at_iso = datetime.now(UTC).isoformat()

        for index, hit in enumerate(search_report.hits, start=1):
            source_id = f"SRC{index:03d}"
            publisher, reliability = _classify_domain(hit.domain)
            content_snippets: list[str] = []
            for snippet in (*hit.content_snippets, hit.content):
                cleaned_snippet = snippet.strip()
                if cleaned_snippet and cleaned_snippet not in content_snippets:
                    content_snippets.append(cleaned_snippet)
            combined_text = ". ".join(
                part for part in (hit.title, "\n".join(content_snippets)) if part
            ).strip()
            numeric_facts = extract_numeric_facts(
                combined_text,
                target_geography=target_geography,
                page_title=hit.title,
            )
            publisher_tier = classify_publisher_tier(hit.domain, reliability)

            primary_currency = next(
                (fact.currency for fact in numeric_facts if fact.currency),
                None,
            )
            primary_unit = next(
                (fact.unit for fact in numeric_facts if fact.unit),
                None,
            )
            fact_geo = next((fact.geography for fact in numeric_facts if fact.geography), None)
            item_geo = _detect_geography(combined_text, target_geography)
            geography = fact_geo or item_geo
            geo_match = classify_geography_match(
                fact_geography=fact_geo,
                item_geography=item_geo,
                target_geography=target_geography,
            )
            year, forecast_period = _extract_forecast_and_year(combined_text)
            reporting_period = forecast_period or (str(year) if year is not None else None)

            evidence_type = _select_evidence_type(
                reliability,
                numeric_facts,
                hit.matched_categories,
            )

            items.append(
                MarketEvidenceItem(
                    source_id=source_id,
                    title=hit.title,
                    url=hit.url,
                    publisher=publisher,
                    published_date=hit.published_date,
                    retrieved_at=retrieved_at_iso,
                    claim=_build_claim(hit),
                    numeric_facts=numeric_facts,
                    currency=primary_currency,
                    unit=primary_unit,
                    geography=geography,
                    geography_match_status=geo_match,
                    reporting_period=reporting_period,
                    evidence_type=evidence_type,
                    reliability=reliability,
                    publisher_tier=publisher_tier,
                    reliability_note=_RELIABILITY_NOTES[reliability],
                    matched_queries=list(hit.matched_queries),
                    matched_categories=list(hit.matched_categories),
                    relevance_score=hit.relevance_score,
                )
            )

        return items
