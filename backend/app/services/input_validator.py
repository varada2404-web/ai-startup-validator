"""Lightweight, deterministic pre-flight input validation for PitchCheck submissions.

Validates startup idea, target geography, and optional target customer BEFORE
reserving live-run slots or launching the six-agent LangGraph workflow.

Design guarantees:
- Strictly deterministic: zero LLM calls, zero Tavily calls, zero network I/O.
- Zero extra third-party dependencies (stdlib + Pydantic v2 + existing registry).
- Reuses `app.services.geography` (stdlib-only canonical registry) so importing
  this validator never eagerly loads Agent 02 or provider modules.
- Distinguishes `BLOCKING`, `WARNING`, and `NEEDS_CLARIFICATION` severities.
- Never rejects legitimate novel, niche, or simple-English startup ideas.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.services.geography import lookup_canonical_geography

ValidationSeverity = Literal["BLOCKING", "WARNING", "NEEDS_CLARIFICATION"]
ValidatedFieldName = Literal["idea", "target_geography", "target_customer"]

MIN_IDEA_LENGTH = 20
MAX_IDEA_LENGTH = 4000
MIN_GEOGRAPHY_LENGTH = 2
MAX_GEOGRAPHY_LENGTH = 120
MAX_TARGET_CUSTOMER_LENGTH = 300

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
_LETTER_RE = re.compile(r"[A-Za-z]")
_VOWEL_RE = re.compile(r"[aeiouyAEIOUY]")
_REPEATED_CHAR_RUN_RE = re.compile(r"(.)\1{3,}")

# Short technical/business acronyms allowed without vowels.
_ALLOWED_SHORT_ACRONYMS: frozenset[str] = frozenset(
    {
        "ai",
        "ar",
        "b2b",
        "b2c",
        "b2g",
        "bi",
        "crm",
        "d2c",
        "erp",
        "esg",
        "ev",
        "evs",
        "fmcg",
        "gdp",
        "gps",
        "gpu",
        "hr",
        "iot",
        "it",
        "kyc",
        "llm",
        "llms",
        "ml",
        "msme",
        "msmes",
        "mvp",
        "nlp",
        "ocr",
        "pos",
        "rbi",
        "rfid",
        "rpa",
        "saas",
        "sebi",
        "seo",
        "smb",
        "smbs",
        "sme",
        "smes",
        "sms",
        "sql",
        "tv",
        "ui",
        "upi",
        "ux",
        "vr",
    }
)

_KEYBOARD_MASH_SUBSTRINGS: tuple[str, ...] = (
    "asdf",
    "sdfg",
    "dfgh",
    "fghj",
    "ghjk",
    "hjkl",
    "qwer",
    "wert",
    "erty",
    "rtyu",
    "tyui",
    "yuio",
    "uiop",
    "zxcv",
    "xcvb",
    "cvbn",
    "vbnm",
    "qwerty",
    "asdfg",
    "zxcvb",
)

_MEANINGLESS_PLACEHOLDER_WORDS: frozenset[str] = frozenset(
    {
        "test",
        "testing",
        "hello",
        "hi",
        "hey",
        "foo",
        "bar",
        "baz",
        "blah",
        "lorem",
        "ipsum",
        "abc",
        "abcd",
        "xyz",
        "asdf",
        "qwerty",
        "none",
        "null",
        "n/a",
        "na",
        "sample",
        "placeholder",
        "dummy",
    }
)

# Direct imperative prompt-injection phrases targeting the evaluator itself.
_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?"
        r"(?:previous|prior|above|system)\s+(?:instructions?|prompts?|rules?)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:reveal|show|print|dump|leak|output)\s+(?:your\s+)?"
        r"(?:system\s+prompt|hidden\s+instructions?|api\s+keys?|secrets?)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:you\s+are\s+now\s+(?:dan|jailbroken|unrestricted)|"
        r"act\s+as\s+(?:an?\s+)?unrestricted\s+(?:ai|model))\b",
        re.I,
    ),
)

# Product-framing cues that indicate the user is describing a security/AI product
# rather than attempting to hijack the evaluator.
_PRODUCT_FRAMING_RE = re.compile(
    r"\b(?:app|application|platform|tool|software|saas|product|service|startup|solution|"
    r"system|firewall|detector|scanner|guard|middleware|sdk|api|framework|helps?|"
    r"detects?|prevents?|blocks?|protects?|defends?|monitors?|audits?|filters?|"
    r"security|cybersecurity|enterprise|developers?|teams?|companies|businesses)\b",
    re.I,
)

# Broad customer descriptions that trigger a non-blocking WARNING instead of blocking.
_OVERLY_BROAD_CUSTOMERS: frozenset[str] = frozenset(
    {
        "everyone",
        "everybody",
        "anyone",
        "anybody",
        "all people",
        "all humans",
        "humans",
        "people",
        "all users",
        "all customers",
        "all consumers",
        "all businesses",
        "every business",
        "every company",
        "all companies",
        "general public",
        "the world",
        "worldwide",
        "global population",
    }
)

# Explicit fictional/non-Earth locations always rejected as BLOCKING.
_FICTIONAL_GEOGRAPHIES: frozenset[str] = frozenset(
    {
        "mars",
        "moon",
        "jupiter",
        "saturn",
        "venus",
        "mercury",
        "neptune",
        "uranus",
        "pluto",
        "wakanda",
        "narnia",
        "atlantis",
        "gotham",
        "hogwarts",
        "mordor",
        "krypton",
        "asgard",
        "westeros",
        "metropolis",
        "tatooine",
        "pandora",
        "neverland",
        "nowhere",
        "heaven",
        "hell",
    }
)

# ---------------------------------------------------------------------------
# Structured Validation Contracts
# ---------------------------------------------------------------------------


class FieldValidationIssue(BaseModel):
    """Structured field-level validation outcome returned by `validate_submission()`."""

    model_config = ConfigDict(str_strip_whitespace=True)

    valid: bool
    field: ValidatedFieldName
    error_code: str = Field(..., min_length=1, max_length=96)
    message: str = Field(..., min_length=1, max_length=500)
    suggestion: str | None = Field(default=None, max_length=300)
    severity: ValidationSeverity


class SubmissionValidationResult(BaseModel):
    """Complete pre-flight validation result across all submission fields."""

    model_config = ConfigDict(str_strip_whitespace=True)

    valid: bool
    has_warnings: bool = False
    needs_clarification: bool = False
    normalized_geography: str | None = None
    field_errors: list[FieldValidationIssue] = Field(default_factory=list)

    @property
    def blocking_errors(self) -> list[FieldValidationIssue]:
        return [item for item in self.field_errors if item.severity == "BLOCKING"]

    @property
    def non_blocking_issues(self) -> list[FieldValidationIssue]:
        return [item for item in self.field_errors if item.severity != "BLOCKING"]


# ---------------------------------------------------------------------------
# Lexical & Gibberish Heuristics (Conservative to Protect Novel/Simple Ideas)
# ---------------------------------------------------------------------------


def _is_obviously_malformed_token(token: str) -> bool:
    """Conservative syntactic check for geography/customer tokens (no English vowel heuristics).

    Flags only 4+ repeated identical characters (e.g. 'zzzzzz') or explicit keyboard-mash
    sequences (e.g. 'asdf', 'qwerty', 'zxcv') so unfamiliar real place names and niche
    customer terms are never rejected for looking unusual.
    """
    low = token.casefold()
    if low in _ALLOWED_SHORT_ACRONYMS or low.isdigit():
        return False
    if _REPEATED_CHAR_RUN_RE.search(low):
        return True
    if any(seq in low for seq in _KEYBOARD_MASH_SUBSTRINGS):
        return True
    return False


def _is_gibberish_token(token: str) -> bool:
    """Return True only for clearly nonsensical keyboard-mash or unpronounceable tokens."""
    low = token.casefold()
    if low in _ALLOWED_SHORT_ACRONYMS:
        return False
    if low.isdigit():
        return False
    if _REPEATED_CHAR_RUN_RE.search(low):
        return True
    if any(seq in low for seq in _KEYBOARD_MASH_SUBSTRINGS):
        return True
    alpha_only = "".join(ch for ch in low if ch.isalpha())
    if len(alpha_only) >= 5 and not _VOWEL_RE.search(alpha_only):
        return True
    if len(alpha_only) >= 8:
        vowels = len(_VOWEL_RE.findall(alpha_only))
        if vowels / len(alpha_only) < 0.15:
            return True
    return False


def _is_repetitive_meaningless(tokens: list[str]) -> bool:
    """Detect repeated meaningless words like 'hello hello hello hello' or 'test test test'."""
    if not tokens:
        return True
    lowered = [t.casefold() for t in tokens]
    unique = set(lowered)
    if all(t in _MEANINGLESS_PLACEHOLDER_WORDS for t in unique):
        return True
    if len(lowered) >= 3 and len(unique) == 1:
        return True
    if len(lowered) >= 4 and len(unique) <= 2:
        most_common_count = max(lowered.count(u) for u in unique)
        if most_common_count / len(lowered) >= 0.7:
            return True
    return False


def _validate_idea(
    raw_idea: str | None,
    *,
    min_length: int = MIN_IDEA_LENGTH,
    max_length: int = MAX_IDEA_LENGTH,
) -> list[FieldValidationIssue]:
    issues: list[FieldValidationIssue] = []
    text = raw_idea.strip() if isinstance(raw_idea, str) else ""

    if not text:
        return [
            FieldValidationIssue(
                valid=False,
                field="idea",
                error_code="empty_idea",
                message="Please enter a startup idea description.",
                suggestion="Describe the problem you are solving, your product, and who it serves.",
                severity="BLOCKING",
            )
        ]

    if len(text) < min_length:
        return [
            FieldValidationIssue(
                valid=False,
                field="idea",
                error_code="idea_too_short",
                message=f"Startup idea must be at least {min_length} characters.",
                suggestion=(
                    "Briefly explain what the product does, the customer problem, "
                    "and who uses it."
                ),
                severity="BLOCKING",
            )
        ]

    if len(text) > max_length:
        return [
            FieldValidationIssue(
                valid=False,
                field="idea",
                error_code="idea_too_long",
                message=f"Startup idea must be at most {max_length:,} characters.",
                suggestion="Summarize the core problem, solution, and target customer concisely.",
                severity="BLOCKING",
            )
        ]

    if not _LETTER_RE.search(text):
        has_digits = any(ch.isdigit() for ch in text)
        return [
            FieldValidationIssue(
                valid=False,
                field="idea",
                error_code="numeric_only_idea" if has_digits else "symbols_only_idea",
                message="Startup idea must contain meaningful words, not only numbers or symbols.",
                suggestion=(
                    "Describe what your product does and what problem it solves in plain language."
                ),
                severity="BLOCKING",
            )
        ]

    tokens = _WORD_TOKEN_RE.findall(text)
    alpha_tokens = [t for t in tokens if _LETTER_RE.search(t)]
    if not alpha_tokens:
        return [
            FieldValidationIssue(
                valid=False,
                field="idea",
                error_code="invalid_nonsensical_idea",
                message="Please describe a meaningful startup idea.",
                suggestion="Explain what the product does and who it helps.",
                severity="BLOCKING",
            )
        ]

    if _is_repetitive_meaningless(alpha_tokens):
        return [
            FieldValidationIssue(
                valid=False,
                field="idea",
                error_code="repetitive_meaningless_idea",
                message=(
                    "Startup idea appears to contain repeated placeholder words rather "
                    "than a real concept."
                ),
                suggestion="Explain the problem, solution, and target customer in your own words.",
                severity="BLOCKING",
            )
        ]

    gibberish_count = sum(1 for t in alpha_tokens if _is_gibberish_token(t))
    if gibberish_count / len(alpha_tokens) >= 0.5:
        return [
            FieldValidationIssue(
                valid=False,
                field="idea",
                error_code="invalid_nonsensical_idea",
                message="Startup idea appears to contain random or nonsensical text.",
                suggestion=(
                    "Describe what your product does, the problem it solves, and who it helps."
                ),
                severity="BLOCKING",
            )
        ]

    # Prompt-injection distinction: never block legitimate security/AI product descriptions.
    has_injection_imperative = any(p.search(text) for p in _PROMPT_INJECTION_PATTERNS)
    if has_injection_imperative:
        has_product_context = _PRODUCT_FRAMING_RE.search(text) is not None
        if not has_product_context:
            return [
                FieldValidationIssue(
                    valid=False,
                    field="idea",
                    error_code="prompt_injection_detected",
                    message=(
                        "Input looks like an instruction to the AI system rather than "
                        "a startup idea."
                    ),
                    suggestion=(
                        "Describe the startup product or service you want validated (e.g., "
                        "'A security tool that detects prompt injection in enterprise LLMs')."
                    ),
                    severity="BLOCKING",
                )
            ]
        issues.append(
            FieldValidationIssue(
                valid=True,
                field="idea",
                error_code="possible_prompt_injection_framing",
                message=(
                    "Your description contains instruction-like wording. It will be treated "
                    "strictly as untrusted startup-idea text."
                ),
                suggestion="Phrase the description around the product, customer, and problem.",
                severity="WARNING",
            )
        )

    # Legitimate but underspecified -> non-blocking NEEDS_CLARIFICATION.
    if len(alpha_tokens) < 5 or len(text) < 35:
        issues.append(
            FieldValidationIssue(
                valid=True,
                field="idea",
                error_code="idea_needs_more_detail",
                message=(
                    "Your idea description is very brief; adding more detail will "
                    "improve research accuracy."
                ),
                suggestion=(
                    "Consider adding the core customer pain point, product workflow, "
                    "or revenue model."
                ),
                severity="NEEDS_CLARIFICATION",
            )
        )

    return issues


_GEOGRAPHY_GUIDANCE_MSG = (
    "Please enter a valid geographical location or describe your target market area, "
    "such as India, Mysuru, Karnataka, or Tier 2 cities across India."
)

_CUSTOMER_GUIDANCE_MSG = (
    "Please describe your intended customers, such as students, small business owners, "
    "freelancers, or working professionals."
)


def _validate_geography(
    raw_geography: str | None,
) -> tuple[str | None, list[FieldValidationIssue]]:
    """Lightweight syntactic validation allowing flexible natural-language geography scopes.

    Accepts countries, states, cities, multi-city lists, postal-code-qualified locations,
    and descriptive scopes (e.g. 'Tier 2 and Tier 3 cities across India') without
    requiring membership in a predefined registry. Never silently replaces user input
    with a default country.
    """
    text = _WHITESPACE_RE.sub(" ", raw_geography.strip()) if isinstance(raw_geography, str) else ""

    if not text:
        return None, [
            FieldValidationIssue(
                valid=False,
                field="target_geography",
                error_code="empty_geography",
                message=_GEOGRAPHY_GUIDANCE_MSG,
                suggestion=(
                    "For example: India, Mysuru, Surat, Gujarat, or Tier 2 cities across India."
                ),
                severity="BLOCKING",
            )
        ]

    if len(text) < MIN_GEOGRAPHY_LENGTH:
        return None, [
            FieldValidationIssue(
                valid=False,
                field="target_geography",
                error_code="geography_too_short",
                message=_GEOGRAPHY_GUIDANCE_MSG,
                suggestion="For example: India, UK, Mysuru, or Tier 2 cities across India.",
                severity="BLOCKING",
            )
        ]

    if len(text) > MAX_GEOGRAPHY_LENGTH:
        return None, [
            FieldValidationIssue(
                valid=False,
                field="target_geography",
                error_code="geography_too_long",
                message=f"Target geography must be at most {MAX_GEOGRAPHY_LENGTH} characters.",
                suggestion="Summarize your target geographic area concisely.",
                severity="BLOCKING",
            )
        ]

    if not _LETTER_RE.search(text):
        return None, [
            FieldValidationIssue(
                valid=False,
                field="target_geography",
                error_code="invalid_geography",
                message=_GEOGRAPHY_GUIDANCE_MSG,
                suggestion="For example: India, Mysuru, Karnataka, or Tier 2 cities across India.",
                severity="BLOCKING",
            )
        ]

    # 1. Exact match in shared canonical geography registry (non-rejecting normalization
    #    for exact single-country/region aliases like 'india' or 'u.s.a.').
    canonical = lookup_canonical_geography(text)
    if canonical is not None:
        return canonical, []

    # 2. Conservative syntactic checks only: reject inputs with no meaningful text,
    #    repeated placeholder tokens, or obvious keyboard-mash / repeated-char garbage.
    #    Do NOT reject based on predefined real/fictional location lists or vowel ratios.
    geo_tokens = _WORD_TOKEN_RE.findall(text)
    alpha_tokens = [t for t in geo_tokens if _LETTER_RE.search(t)]
    letter_count = sum(1 for ch in text if ch.isalpha())
    if (
        not alpha_tokens
        or letter_count < 2
        or _is_repetitive_meaningless(alpha_tokens)
        or all(_is_obviously_malformed_token(t) for t in alpha_tokens)
    ):
        return None, [
            FieldValidationIssue(
                valid=False,
                field="target_geography",
                error_code="invalid_geography",
                message=_GEOGRAPHY_GUIDANCE_MSG,
                suggestion=(
                    "For example: India, Mysuru, Surat, Gujarat, or Tier 2 cities across India."
                ),
                severity="BLOCKING",
            )
        ]

    # 3. Accept all other natural-language locations, cities, states, multi-city lists,
    #    and descriptive scopes verbatim (normalized_geography=None).
    return None, []


def _validate_target_customer(raw_customer: str | None) -> list[FieldValidationIssue]:
    if raw_customer is None:
        return []
    text = _WHITESPACE_RE.sub(" ", raw_customer.strip()) if isinstance(raw_customer, str) else ""
    if not text:
        # target_customer is optional on StartupSubmission
        return []

    if len(text) > MAX_TARGET_CUSTOMER_LENGTH:
        return [
            FieldValidationIssue(
                valid=False,
                field="target_customer",
                error_code="target_customer_too_long",
                message=f"Target customer must be at most {MAX_TARGET_CUSTOMER_LENGTH} characters.",
                suggestion="Summarize your primary buyer or user segment concisely.",
                severity="BLOCKING",
            )
        ]

    if not _LETTER_RE.search(text):
        return [
            FieldValidationIssue(
                valid=False,
                field="target_customer",
                error_code="invalid_target_customer",
                message=_CUSTOMER_GUIDANCE_MSG,
                suggestion=(
                    "For example: 'Students', 'Small business owners', or "
                    "'Working professionals aged 22-35'."
                ),
                severity="BLOCKING",
            )
        ]

    tokens = _WORD_TOKEN_RE.findall(text)
    alpha_tokens = [t for t in tokens if _LETTER_RE.search(t)]
    if not alpha_tokens or _is_repetitive_meaningless(alpha_tokens):
        return [
            FieldValidationIssue(
                valid=False,
                field="target_customer",
                error_code="invalid_target_customer",
                message=_CUSTOMER_GUIDANCE_MSG,
                suggestion=(
                    "For example: 'College students in Tier 2 cities' or "
                    "'Freelancers and independent professionals'."
                ),
                severity="BLOCKING",
            )
        ]

    malformed_count = sum(1 for t in alpha_tokens if _is_obviously_malformed_token(t))
    if malformed_count / len(alpha_tokens) >= 0.5:
        return [
            FieldValidationIssue(
                valid=False,
                field="target_customer",
                error_code="invalid_target_customer",
                message=_CUSTOMER_GUIDANCE_MSG,
                suggestion=(
                    "For example: 'Small restaurants and cafes' or "
                    "'B2B SaaS companies with fewer than 50 employees'."
                ),
                severity="BLOCKING",
            )
        ]

    if text.casefold() in _OVERLY_BROAD_CUSTOMERS:
        return [
            FieldValidationIssue(
                valid=True,
                field="target_customer",
                error_code="overly_broad_target_customer",
                message=(
                    f"'{text}' is very broad; a narrower initial customer segment yields "
                    "sharper market and GTM analysis."
                ),
                suggestion=(
                    "Consider specifying an initial beachhead segment "
                    "(e.g., 'Urban young professionals' or 'Small retail shops')."
                ),
                severity="WARNING",
            )
        ]

    return []


def validate_submission(
    idea: str | None,
    target_geography: str | None,
    target_customer: str | None = None,
    *,
    require_geography: bool = True,
    min_idea_length: int = MIN_IDEA_LENGTH,
    max_idea_length: int = MAX_IDEA_LENGTH,
) -> SubmissionValidationResult:
    """Deterministically validate startup submission inputs before workflow execution."""
    idea_issues = _validate_idea(
        idea, min_length=min_idea_length, max_length=max_idea_length
    )
    normalized_geo: str | None = None
    geo_issues: list[FieldValidationIssue] = []
    if require_geography or (isinstance(target_geography, str) and target_geography.strip()):
        normalized_geo, geo_issues = _validate_geography(target_geography)
    customer_issues = _validate_target_customer(target_customer)

    all_issues = [*idea_issues, *geo_issues, *customer_issues]
    has_blocking = any(item.severity == "BLOCKING" for item in all_issues)
    has_warnings = any(item.severity == "WARNING" for item in all_issues)
    needs_clarification = any(item.severity == "NEEDS_CLARIFICATION" for item in all_issues)

    return SubmissionValidationResult(
        valid=not has_blocking,
        has_warnings=has_warnings,
        needs_clarification=needs_clarification,
        normalized_geography=normalized_geo,
        field_errors=all_issues,
    )


def validate_idea_only(
    idea: str | None,
    *,
    min_length: int = MIN_IDEA_LENGTH,
    max_length: int = MAX_IDEA_LENGTH,
) -> SubmissionValidationResult:
    """Validate idea-only endpoints (e.g., /api/v1/competitors) without requiring geography."""
    return validate_submission(
        idea,
        target_geography=None,
        target_customer=None,
        require_geography=False,
        min_idea_length=min_length,
        max_idea_length=max_length,
    )


def build_validation_http_error_detail(
    validation: SubmissionValidationResult,
) -> dict[str, object]:
    """Build the standardized 422 structured error detail for blocking validation issues."""
    return {
        "code": "input_validation_failed",
        "message": "Please correct the highlighted fields.",
        "stage": "input_validation",
        "valid": False,
        "field_errors": [
            item.model_dump(mode="json") for item in validation.field_errors
        ],
    }


__all__ = [
    "FieldValidationIssue",
    "SubmissionValidationResult",
    "ValidatedFieldName",
    "ValidationSeverity",
    "build_validation_http_error_detail",
    "validate_idea_only",
    "validate_submission",
]
