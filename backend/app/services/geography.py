"""Canonical, stdlib-only geography registry and normalization helpers.

Shared by both pre-flight input validation (`app.services.input_validator`) and
Agent 02 market evidence extraction (`app.agents.market_analysis.evidence_extractor`)
so both layers recognize identical countries, macro-regions, and aliases without
cross-package coupling or circular imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

GeographyLevel = Literal["city", "state", "country", "region", "global"]

# Compact set of well-known sub-national cities and states so city/state scope is
# never conflated with country-level scope (e.g. India != Mysuru or Bengaluru).
_KNOWN_CITIES: frozenset[str] = frozenset(
    {
        "bengaluru",
        "bangalore",
        "mysuru",
        "mysore",
        "mumbai",
        "delhi",
        "new delhi",
        "hyderabad",
        "chennai",
        "kolkata",
        "pune",
        "ahmedabad",
        "jaipur",
        "surat",
        "kochi",
        "cochin",
        "noida",
        "gurugram",
        "gurgaon",
        "chandigarh",
        "indore",
        "lucknow",
        "london",
        "manchester",
        "new york",
        "new york city",
        "san francisco",
        "los angeles",
        "chicago",
        "austin",
        "seattle",
        "boston",
        "toronto",
        "sydney",
        "melbourne",
        "dubai",
        "abu dhabi",
        "tokyo",
        "paris",
        "berlin",
        "amsterdam",
    }
)

_KNOWN_STATES: frozenset[str] = frozenset(
    {
        "karnataka",
        "maharashtra",
        "tamil nadu",
        "telangana",
        "andhra pradesh",
        "kerala",
        "gujarat",
        "rajasthan",
        "uttar pradesh",
        "madhya pradesh",
        "west bengal",
        "punjab",
        "haryana",
        "bihar",
        "odisha",
        "california",
        "texas",
        "florida",
        "illinois",
        "massachusetts",
        "washington",
        "ontario",
        "quebec",
        "bavaria",
        "new south wales",
        "victoria",
    }
)

_WHITESPACE_RE = re.compile(r"\s+")
_DOTTED_ABBREV_RE = re.compile(r"(?:[a-z]\.\s*){2,5}")


def normalize_geography_key(raw: str) -> str:
    """Normalize whitespace, casing, and dotted abbreviations (e.g. 'u.s.a.' -> 'usa')."""
    cleaned = _WHITESPACE_RE.sub(" ", raw.strip()).casefold()
    if _DOTTED_ABBREV_RE.fullmatch(cleaned):
        return cleaned.replace(".", "").replace(" ", "")
    return cleaned.strip(".,;:")


# Tuple format: (canonical_name, regex_pattern_body, aliases, is_broader_region)
GEOGRAPHY_REGISTRY: tuple[tuple[str, str, tuple[str, ...], bool], ...] = (
    # --- Broader global & multi-country macro-regions ---
    (
        "Global",
        r"(?:global|worldwide|international)",
        ("global", "worldwide", "international"),
        True,
    ),
    (
        "Europe",
        r"(?:Europe|European\s+Union|EU)",
        ("europe", "european union", "eu"),
        True,
    ),
    (
        "North America",
        r"North\s+America",
        ("north america",),
        True,
    ),
    (
        "Asia-Pacific",
        r"(?:Asia[- ]Pacific|APAC)",
        ("asia-pacific", "asia pacific", "apac"),
        True,
    ),
    (
        "Latin America",
        r"(?:Latin\s+America|LATAM)",
        ("latin america", "latam"),
        True,
    ),
    (
        "Middle East and Africa",
        r"(?:Middle\s+East(?:\s+and\s+Africa)?|MENA|MEA)",
        ("middle east and africa", "middle east", "mena", "mea"),
        True,
    ),
    (
        "Africa",
        r"(?:Sub[- ]Saharan\s+Africa|Africa)",
        ("africa", "sub-saharan africa", "sub saharan africa"),
        True,
    ),
    (
        "Southeast Asia",
        r"(?:South[- ]?East\s+Asia|ASEAN)",
        ("southeast asia", "south east asia", "sea", "asean"),
        True,
    ),
    (
        "South Asia",
        r"South\s+Asia",
        ("south asia",),
        True,
    ),
    (
        "Asia",
        r"Asia",
        ("asia",),
        True,
    ),
    (
        "South America",
        r"South\s+America",
        ("south america",),
        True,
    ),
    (
        "Central America",
        r"Central\s+America",
        ("central america",),
        True,
    ),
    (
        "Oceania",
        r"Oceania",
        ("oceania",),
        True,
    ),
    (
        "EMEA",
        r"EMEA",
        ("emea",),
        True,
    ),
    (
        "DACH",
        r"DACH",
        ("dach",),
        True,
    ),
    (
        "Nordics",
        r"(?:Nordics|Nordic\s+countries|Scandinavia)",
        ("nordics", "nordic countries", "scandinavia"),
        True,
    ),
    # --- Countries (original Agent 02 registry + additional UN countries) ---
    (
        "United States",
        r"(?:US|U\.\s*S\.?(?:\s*A\.?)?|USA|United\s+States(?:\s+of\s+America)?)",
        (
            "us",
            "u.s.",
            "u.s",
            "usa",
            "u.s.a.",
            "u.s.a",
            "united states",
            "united states of america",
            "america",
        ),
        False,
    ),
    (
        "United Kingdom",
        r"(?:UK|U\.\s*K\.?|United\s+Kingdom|Great\s+Britain|Britain|England)",
        (
            "uk",
            "u.k.",
            "u.k",
            "united kingdom",
            "britain",
            "great britain",
            "england",
        ),
        False,
    ),
    ("India", r"(?:India|Indian)", ("india", "indian"), False),
    ("China", r"(?:China|Chinese)", ("china", "chinese"), False),
    ("Japan", r"(?:Japan|Japanese)", ("japan", "japanese"), False),
    ("France", r"(?:France|French)", ("france", "french"), False),
    ("Germany", r"(?:Germany|German)", ("germany", "german"), False),
    ("Italy", r"(?:Italy|Italian)", ("italy", "italian"), False),
    ("Spain", r"(?:Spain|Spanish)", ("spain", "spanish"), False),
    ("Brazil", r"(?:Brazil|Brazilian)", ("brazil", "brazilian"), False),
    ("Canada", r"(?:Canada|Canadian)", ("canada", "canadian"), False),
    ("Australia", r"(?:Australia|Australian)", ("australia", "australian"), False),
    ("Singapore", r"(?:Singapore|Singaporean)", ("singapore", "singaporean"), False),
    (
        "South Korea",
        r"(?:South\s+Korea|South\s+Korean)",
        ("south korea", "south korean"),
        False,
    ),
    ("Mexico", r"(?:Mexico|Mexican)", ("mexico", "mexican"), False),
    ("Indonesia", r"(?:Indonesia|Indonesian)", ("indonesia", "indonesian"), False),
    ("Malaysia", r"(?:Malaysia|Malaysian)", ("malaysia", "malaysian"), False),
    (
        "New Zealand",
        r"(?:New\s+Zealand|New\s+Zealander)",
        ("new zealand", "new zealander", "nz"),
        False,
    ),
    (
        "United Arab Emirates",
        r"(?:United\s+Arab\s+Emirates|UAE|U\.\s*A\.\s*E\.?)",
        ("united arab emirates", "uae", "u.a.e.", "u.a.e"),
        False,
    ),
    ("Saudi Arabia", r"(?:Saudi\s+Arabia|KSA)", ("saudi arabia", "ksa"), False),
    ("Israel", r"Israel", ("israel",), False),
    ("Qatar", r"Qatar", ("qatar",), False),
    ("Kuwait", r"Kuwait", ("kuwait",), False),
    ("Oman", r"Oman", ("oman",), False),
    ("Bahrain", r"Bahrain", ("bahrain",), False),
    ("Jordan", r"Jordan", ("jordan",), False),
    ("Egypt", r"Egypt", ("egypt",), False),
    ("Turkey", r"(?:Turkey|Turkiye|T\u00fcrkiye)", ("turkey", "turkiye"), False),
    ("South Africa", r"South\s+Africa", ("south africa",), False),
    ("Nigeria", r"Nigeria", ("nigeria",), False),
    ("Kenya", r"Kenya", ("kenya",), False),
    ("Ghana", r"Ghana", ("ghana",), False),
    ("Ethiopia", r"Ethiopia", ("ethiopia",), False),
    ("Morocco", r"Morocco", ("morocco",), False),
    ("Tanzania", r"Tanzania", ("tanzania",), False),
    ("Uganda", r"Uganda", ("uganda",), False),
    ("Rwanda", r"Rwanda", ("rwanda",), False),
    (
        "Netherlands",
        r"(?:(?:the\s+)?Netherlands|Holland)",
        ("netherlands", "the netherlands", "holland"),
        False,
    ),
    ("Switzerland", r"Switzerland", ("switzerland",), False),
    ("Sweden", r"Sweden", ("sweden",), False),
    ("Norway", r"Norway", ("norway",), False),
    ("Denmark", r"Denmark", ("denmark",), False),
    ("Finland", r"Finland", ("finland",), False),
    ("Ireland", r"Ireland", ("ireland",), False),
    ("Belgium", r"Belgium", ("belgium",), False),
    ("Austria", r"Austria", ("austria",), False),
    ("Portugal", r"Portugal", ("portugal",), False),
    ("Poland", r"Poland", ("poland",), False),
    ("Czech Republic", r"(?:Czech\s+Republic|Czechia)", ("czech republic", "czechia"), False),
    ("Greece", r"Greece", ("greece",), False),
    ("Hungary", r"Hungary", ("hungary",), False),
    ("Romania", r"Romania", ("romania",), False),
    ("Ukraine", r"Ukraine", ("ukraine",), False),
    ("Vietnam", r"(?:Vietnam|Viet\s+Nam)", ("vietnam", "viet nam"), False),
    ("Thailand", r"Thailand", ("thailand",), False),
    ("Philippines", r"(?:(?:the\s+)?Philippines)", ("philippines", "the philippines"), False),
    ("Taiwan", r"Taiwan", ("taiwan",), False),
    ("Hong Kong", r"Hong\s+Kong", ("hong kong",), False),
    ("Bangladesh", r"Bangladesh", ("bangladesh",), False),
    ("Pakistan", r"Pakistan", ("pakistan",), False),
    ("Sri Lanka", r"Sri\s+Lanka", ("sri lanka",), False),
    ("Nepal", r"Nepal", ("nepal",), False),
    ("Argentina", r"Argentina", ("argentina",), False),
    ("Chile", r"Chile", ("chile",), False),
    ("Colombia", r"Colombia", ("colombia",), False),
    ("Peru", r"Peru", ("peru",), False),
)


def compile_geography_regex(canonical: str, pattern_body: str) -> re.Pattern[str]:
    """Compile a word-bounded regex for detecting `canonical` in retrieved text."""
    # Avoid matching "US" inside "US$" currency prefix.
    end_boundary = r"(?![\w$])" if canonical == "United States" else r"(?![\w])"
    return re.compile(rf"(?<![\w])(?:{pattern_body}){end_boundary}", re.IGNORECASE)


GEOGRAPHY_ALIAS_LOOKUP: dict[str, tuple[str, str, bool]] = {}
for _canonical, _pattern, _aliases, _is_broader in GEOGRAPHY_REGISTRY:
    GEOGRAPHY_ALIAS_LOOKUP[normalize_geography_key(_canonical)] = (
        _canonical,
        _pattern,
        _is_broader,
    )
    for _alias in _aliases:
        GEOGRAPHY_ALIAS_LOOKUP[normalize_geography_key(_alias)] = (
            _canonical,
            _pattern,
            _is_broader,
        )

COMPILED_GEOGRAPHY_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = tuple(
    (canonical, compile_geography_regex(canonical, pattern), is_broader)
    for canonical, pattern, _aliases, is_broader in GEOGRAPHY_REGISTRY
)

GEOGRAPHY_MATCH_KEYS: list[str] = [
    key for key in GEOGRAPHY_ALIAS_LOOKUP if len(key) >= 4
]


def lookup_canonical_geography(value: str | None) -> str | None:
    """Return canonical geography name iff `value` is recognized in the registry, else None."""
    if not value or not value.strip():
        return None
    entry = GEOGRAPHY_ALIAS_LOOKUP.get(normalize_geography_key(value))
    return entry[0] if entry is not None else None


def normalize_geography_name(value: str | None) -> str | None:
    """Normalize a recognized geography string to its canonical label, preserving unknowns trimmed."""
    if not value or not value.strip():
        return None
    cleaned = _WHITESPACE_RE.sub(" ", value.strip())
    entry = GEOGRAPHY_ALIAS_LOOKUP.get(normalize_geography_key(cleaned))
    return entry[0] if entry is not None else cleaned


def is_broader_geography(value: str | None) -> bool:
    """Return True when value corresponds to a broader global or multi-country macro-region."""
    if not value or not value.strip():
        return False
    entry = GEOGRAPHY_ALIAS_LOOKUP.get(normalize_geography_key(value))
    return bool(entry[2]) if entry is not None else False


def classify_geography_level(value: str | None) -> GeographyLevel | None:
    """Classify a geography label into global / region / country / state / city hierarchy."""
    if not value or not value.strip():
        return None
    key = normalize_geography_key(value)
    if key in _KNOWN_CITIES:
        return "city"
    if key in _KNOWN_STATES:
        return "state"
    entry = GEOGRAPHY_ALIAS_LOOKUP.get(key)
    if entry is not None:
        canonical, _, is_broader = entry
        if canonical == "Global":
            return "global"
        return "region" if is_broader else "country"
    return None


@dataclass(frozen=True)
class ParsedGeography:
    """Structured canonical geography parsed from a natural-language user scope."""

    raw: str
    canonical_country: str | None = None
    target_regions: tuple[str, ...] = ()
    target_cities: tuple[str, ...] = ()
    match_scope: str = ""


_CITY_LIST_INTRO_RE = re.compile(
    r"\b(?:such\s+as|including|starting\s+with|focusing\s+on|cities\s+like|hubs\s+like)\s+([^()]+)",
    re.IGNORECASE,
)


def parse_target_geography(raw: str | None) -> ParsedGeography:
    """Extract canonical country, regions, and cities from any natural-language geography.

    Preserves the original user-provided string verbatim in `raw`.
    """
    cleaned = _WHITESPACE_RE.sub(" ", (raw or "").strip())
    if not cleaned:
        return ParsedGeography(raw="")

    exact = lookup_canonical_geography(cleaned)
    if exact is not None:
        is_broader = is_broader_geography(exact)
        return ParsedGeography(
            raw=cleaned,
            canonical_country=None if is_broader else exact,
            target_regions=(exact,) if is_broader else (),
            target_cities=(),
            match_scope=exact,
        )

    found_countries: list[str] = []
    found_regions: list[str] = []
    for canonical, pattern, is_broader in COMPILED_GEOGRAPHY_PATTERNS:
        if pattern.search(cleaned):
            if is_broader:
                if canonical not in found_regions:
                    found_regions.append(canonical)
            else:
                if canonical not in found_countries:
                    found_countries.append(canonical)

    lowered = cleaned.casefold()
    found_states: list[str] = []
    for state in sorted(_KNOWN_STATES):
        if re.search(rf"(?<![\w]){re.escape(state)}(?![\w])", lowered):
            label = state.title()
            if label not in found_states and label not in found_regions:
                found_states.append(label)

    found_cities: list[str] = []
    for city in sorted(_KNOWN_CITIES):
        if re.search(rf"(?<![\w]){re.escape(city)}(?![\w])", lowered):
            label = city.title()
            if label not in found_cities:
                found_cities.append(label)

    # Also capture explicit capitalized city/hub names listed after "such as" / "starting with"
    # so previously unseen cities (e.g., Coimbatore, Denver) are preserved generically.
    for match in _CITY_LIST_INTRO_RE.finditer(cleaned):
        segment = match.group(1)
        for token in re.split(r",|\band\b|\bor\b", segment):
            cand = token.strip(" .;:()")
            if (
                2 <= len(cand) <= 40
                and re.fullmatch(r"[A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){0,2}", cand)
                and cand not in found_cities
                and cand not in found_countries
                and cand not in found_regions
                and cand not in found_states
            ):
                found_cities.append(cand)

    canonical_country = found_countries[0] if found_countries else None
    all_regions = tuple(dict.fromkeys([*found_states, *found_regions]))
    match_scope = (
        canonical_country
        or (all_regions[0] if all_regions else None)
        or (found_cities[0] if found_cities else cleaned)
    )
    return ParsedGeography(
        raw=cleaned,
        canonical_country=canonical_country,
        target_regions=all_regions,
        target_cities=tuple(found_cities),
        match_scope=match_scope,
    )


def geographies_match(fact_geography: str | None, target_geography: str | None) -> bool:
    """Return True iff `fact_geography` aligns with the target country, region, or city.

    Country-wide evidence matches descriptive sub-national target scopes (e.g.
    'India' matches 'India (primary launch focus: Surat, Coimbatore, Indore)').
    Unrelated countries (e.g. 'Germany' vs 'India') return False.
    'Global' only matches when the target itself is Global.
    """
    if not fact_geography or not fact_geography.strip():
        return False
    if not target_geography or not target_geography.strip():
        return False

    norm_fact = normalize_geography_name(fact_geography) or fact_geography.strip()
    fact_lower = norm_fact.casefold()
    parsed = parse_target_geography(target_geography)

    if fact_lower == parsed.raw.casefold():
        return True
    if parsed.match_scope and fact_lower == parsed.match_scope.casefold():
        return True
    if parsed.canonical_country and fact_lower == parsed.canonical_country.casefold():
        return True
    if any(fact_lower == city.casefold() for city in parsed.target_cities):
        return True
    if any(fact_lower == reg.casefold() for reg in parsed.target_regions):
        # Never let "Global" match a specific country target via region fallback.
        if fact_lower != "global" or parsed.match_scope.casefold() == "global":
            return True
    return False


def is_subnational_geography(value: str | None) -> bool:
    """Return True when value is a recognized city or state rather than a country/region."""
    return classify_geography_level(value) in {"city", "state"}


__all__ = [
    "COMPILED_GEOGRAPHY_PATTERNS",
    "GEOGRAPHY_ALIAS_LOOKUP",
    "GEOGRAPHY_MATCH_KEYS",
    "GEOGRAPHY_REGISTRY",
    "GeographyLevel",
    "ParsedGeography",
    "classify_geography_level",
    "compile_geography_regex",
    "geographies_match",
    "is_broader_geography",
    "is_subnational_geography",
    "lookup_canonical_geography",
    "normalize_geography_key",
    "normalize_geography_name",
    "parse_target_geography",
]
