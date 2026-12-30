"""Shared structured-output normalization, validation, controlled repair, and partial recovery.

This module provides a deterministic, zero-fabrication pipeline for handling
structured LLM JSON responses across PitchCheck.ai agents:

1. **Response normalization** (`normalize_json_response`): conservatively strips
   UTF-8 BOM, whitespace, markdown code fences, unambiguous surrounding prose,
   and trailing commas without mutating already-valid JSON or blindly guessing
   between ambiguous fragments. Distinguishes truncated responses from malformed JSON.
2. **Structured validation diagnostics** (`extract_pydantic_validation_details`):
   extracts secret-free field paths and canonical error categories (`invalid_enum`,
   `invalid_field_type`, `missing_required_fields`, `unexpected_fields`,
   `schema_validation_failed`).
3. **Controlled single-pass repair** (`build_repair_prompt`): constructs a
   strictly bounded repair prompt instructing the existing provider to fix only
   formatting/schema errors without inventing facts, figures, competitors,
   source IDs, or URLs.
4. **Safe partial output recovery** (`recover_partial_structured_output`): when
   a parsed JSON object fails whole-schema validation, validates each top-level
   section and list element independently so valid findings/recommendations are
   preserved with exact provenance while malformed elements are explicitly
   recorded as omitted and the output is marked `partial`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

SchemaT = TypeVar("SchemaT", bound=BaseModel)

CanonicalStructuredErrorCategory = Literal[
    "none",
    "response_normalization_failed",
    "invalid_json",
    "truncated_response",
    "empty_output",
    "non_object_json",
    "schema_validation_failed",
    "missing_required_fields",
    "invalid_field_type",
    "invalid_enum",
    "unexpected_fields",
    "repair_attempt_failed",
    "provider_request_failed",
]

NormalizationOutcome = Literal[
    "succeeded",
    "empty_output",
    "truncated_response",
    "invalid_json",
    "non_object_json",
    "response_normalization_failed",
]

_WHOLE_FENCE_RE = re.compile(
    r"^```(?:json)?\s*\n?(.*?)\n?```$",
    re.DOTALL | re.IGNORECASE,
)
_EMBEDDED_FENCE_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?```",
    re.DOTALL | re.IGNORECASE,
)
_UNCLOSED_FENCE_RE = re.compile(
    r"```(?:json)?\s*\n?(.*)$",
    re.DOTALL | re.IGNORECASE,
)

# Cap raw malformed response echoed into a repair prompt so token budgets stay bounded.
MAX_REPAIR_SOURCE_CHARS = 24_000


@dataclass(frozen=True)
class NormalizationResult:
    """Outcome of normalizing and parsing raw LLM text into a JSON object."""

    outcome: NormalizationOutcome
    parsed_object: dict[str, Any] | None = None
    normalized_text: str | None = None
    normalization_steps: tuple[str, ...] = ()
    was_modified: bool = False
    is_truncated: bool = False
    error_detail: str | None = None


class OmittedElementRecord(BaseModel):
    """Safe diagnostic record for an element omitted during partial output recovery."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    section: str = Field(..., min_length=1, max_length=96)
    index: int | None = Field(default=None, ge=0)
    error_category: CanonicalStructuredErrorCategory = "schema_validation_failed"
    error_fields: tuple[str, ...] = ()
    reason: str = Field(..., min_length=1, max_length=300)


@dataclass
class PartialRecoveryResult:
    """Result of safe, per-element partial output recovery."""

    recovered: bool
    model: BaseModel | None = None
    preserved_findings_count: int = 0
    rejected_findings_count: int = 0
    omitted_elements: list[OmittedElementRecord] = field(default_factory=list)
    recovery_notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Shared Response Normalization Layer
# ---------------------------------------------------------------------------


def _remove_trailing_commas(text: str) -> tuple[str, bool]:
    """Remove trailing commas before `}` or `]` outside quoted JSON strings."""
    out: list[str] = []
    in_string = False
    escape = False
    modified = False
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == ",":
            # Look ahead past whitespace for a closing `}` or `]`.
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                modified = True
                i += 1
                continue

        out.append(ch)
        i += 1

    return "".join(out), modified


def _scan_top_level_json_objects(text: str) -> tuple[list[tuple[int, int]], bool]:
    """Find balanced top-level `{...}` spans and detect an unclosed trailing object.

    Respects JSON string literals and backslash escapes so braces inside strings
    do not corrupt depth tracking.
    """
    spans: list[tuple[int, int]] = []
    in_string = False
    escape = False
    depth = 0
    start_idx: int | None = None

    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue

        if ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    spans.append((start_idx, idx + 1))
                    start_idx = None

    has_unclosed = depth > 0 or in_string
    return spans, has_unclosed


def _looks_truncated_json(text: str) -> bool:
    """Return True when malformed JSON exhibits clear mid-stream truncation cues."""
    stripped = text.strip()
    if not stripped:
        return False

    # Unclosed markdown JSON code fence
    if "```" in stripped and stripped.count("```") % 2 == 1:
        return True

    brace_idx = stripped.find("{")
    if brace_idx == -1:
        return False

    candidate = stripped[brace_idx:]
    _, has_unclosed = _scan_top_level_json_objects(candidate)
    if has_unclosed:
        return True

    try:
        json.loads(candidate)
    except json.JSONDecodeError as exc:
        msg = exc.msg.lower()
        if "unterminated string" in msg:
            return True
        if exc.pos >= max(0, len(candidate) - 2):
            return True
    return False


def _try_parse_dict(
    candidate: str,
    steps: list[str],
    *,
    was_modified: bool,
) -> NormalizationResult | None:
    """Attempt strict JSON parsing, then conservative trailing-comma cleanup."""
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        cleaned, comma_removed = _remove_trailing_commas(candidate)
        if not comma_removed:
            return None
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
        steps = [*steps, "removed_trailing_commas"]
        candidate = cleaned
        was_modified = True

    if not isinstance(parsed, dict):
        return NormalizationResult(
            outcome="non_object_json",
            parsed_object=None,
            normalized_text=candidate,
            normalization_steps=tuple(steps),
            was_modified=was_modified,
            is_truncated=False,
            error_detail="Parsed JSON top-level value is not an object.",
        )

    return NormalizationResult(
        outcome="succeeded",
        parsed_object=parsed,
        normalized_text=candidate,
        normalization_steps=tuple(steps),
        was_modified=was_modified,
        is_truncated=False,
        error_detail=None,
    )


def normalize_json_response(raw_text: str) -> NormalizationResult:
    """Conservatively normalize raw LLM text and parse a single JSON object.

    Never modifies valid JSON content. Never silently picks between multiple
    ambiguous top-level JSON objects.
    """
    if not isinstance(raw_text, str):
        return NormalizationResult(
            outcome="empty_output",
            error_detail="Model response was not a string.",
        )

    steps: list[str] = []
    text = raw_text
    was_modified = False

    if text.startswith("\ufeff"):
        text = text.lstrip("\ufeff")
        steps.append("stripped_bom")
        was_modified = True

    stripped = text.strip()
    if stripped != text:
        steps.append("stripped_whitespace")
        text = stripped

    if not text:
        return NormalizationResult(
            outcome="empty_output",
            normalization_steps=tuple(steps),
            was_modified=was_modified,
            error_detail="Model response was empty.",
        )

    # 1. Fast path: already valid JSON (or only trailing commas).
    direct = _try_parse_dict(text, steps, was_modified=was_modified)
    if direct is not None:
        return direct

    # 2. Whole-string markdown code fence: ```json\n{...}\n```
    whole_fence = _WHOLE_FENCE_RE.match(text)
    if whole_fence:
        fenced_body = whole_fence.group(1).strip()
        fenced_steps = [*steps, "stripped_markdown_fence"]
        fenced_result = _try_parse_dict(fenced_body, fenced_steps, was_modified=True)
        if fenced_result is not None:
            return fenced_result
        if _looks_truncated_json(fenced_body):
            return NormalizationResult(
                outcome="truncated_response",
                normalized_text=fenced_body,
                normalization_steps=tuple(fenced_steps),
                was_modified=True,
                is_truncated=True,
                error_detail="Markdown-fenced JSON response appears truncated.",
            )

    # 3. Single unambiguous embedded markdown code fence with surrounding prose.
    embedded_fences = _EMBEDDED_FENCE_RE.findall(text)
    if len(embedded_fences) == 1:
        fenced_body = embedded_fences[0].strip()
        fenced_steps = [*steps, "extracted_embedded_markdown_fence"]
        fenced_result = _try_parse_dict(fenced_body, fenced_steps, was_modified=True)
        if fenced_result is not None:
            return fenced_result
    elif len(embedded_fences) > 1:
        # Only succeed if exactly one fenced block parses as a valid JSON object.
        valid_fenced: list[NormalizationResult] = []
        for block in embedded_fences:
            res = _try_parse_dict(
                block.strip(),
                [*steps, "extracted_unique_json_fence"],
                was_modified=True,
            )
            if res is not None and res.outcome == "succeeded":
                valid_fenced.append(res)
        if len(valid_fenced) == 1:
            return valid_fenced[0]

    # 4. Unclosed markdown fence (common on token truncation).
    if "```" in text and text.count("```") % 2 == 1:
        unclosed_match = _UNCLOSED_FENCE_RE.search(text)
        body = unclosed_match.group(1).strip() if unclosed_match else text
        return NormalizationResult(
            outcome="truncated_response",
            normalized_text=body,
            normalization_steps=tuple([*steps, "detected_unclosed_code_fence"]),
            was_modified=True,
            is_truncated=True,
            error_detail="Model response ended with an unclosed markdown code fence.",
        )

    # 5. Embedded JSON object surrounded by explanatory text.
    spans, has_unclosed = _scan_top_level_json_objects(text)
    if len(spans) == 1 and not has_unclosed:
        start, end = spans[0]
        extracted = text[start:end]
        embedded_steps = [*steps, "extracted_embedded_json_object"]
        embedded_result = _try_parse_dict(extracted, embedded_steps, was_modified=True)
        if embedded_result is not None:
            return embedded_result
    elif len(spans) > 1:
        # Do not silently discard meaningful information when multiple JSON objects exist.
        return NormalizationResult(
            outcome="response_normalization_failed",
            normalization_steps=tuple(steps),
            was_modified=was_modified,
            is_truncated=has_unclosed,
            error_detail=(
                "Response contained multiple top-level JSON objects; refused ambiguous extraction."
            ),
        )

    if _looks_truncated_json(text):
        return NormalizationResult(
            outcome="truncated_response",
            normalization_steps=tuple(steps),
            was_modified=was_modified,
            is_truncated=True,
            error_detail="Model response JSON appears truncated before completion.",
        )

    if "{" not in text:
        return NormalizationResult(
            outcome="response_normalization_failed",
            normalization_steps=tuple(steps),
            was_modified=was_modified,
            is_truncated=False,
            error_detail="Model response did not contain a JSON object.",
        )

    return NormalizationResult(
        outcome="invalid_json",
        normalization_steps=tuple(steps),
        was_modified=was_modified,
        is_truncated=False,
        error_detail="Model response could not be parsed as valid JSON.",
    )


# ---------------------------------------------------------------------------
# 2. Structured Validation & Error Classification
# ---------------------------------------------------------------------------


def _format_error_loc(loc: tuple[Any, ...]) -> str:
    parts: list[str] = []
    for segment in loc:
        if isinstance(segment, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{segment}]"
            else:
                parts.append(f"[{segment}]")
        else:
            parts.append(str(segment))
    return ".".join(parts) or "<root>"


def extract_pydantic_validation_details(exc: ValidationError) -> dict[str, Any]:
    """Extract safe field-path validation diagnostics without exposing raw model values."""
    missing: list[str] = []
    invalid_types: list[str] = []
    invalid_enums: list[str] = []
    unexpected: list[str] = []
    other: list[str] = []

    for err in exc.errors():
        loc = err.get("loc", ())
        err_type = str(err.get("type", "validation_error"))
        path = _format_error_loc(loc if isinstance(loc, tuple) else tuple(loc))
        if err_type == "missing":
            if path not in missing:
                missing.append(path)
        elif err_type == "extra_forbidden":
            if path not in unexpected:
                unexpected.append(path)
        elif err_type in {"literal_error", "enum"}:
            entry = f"{path} ({err_type})"
            if entry not in invalid_enums:
                invalid_enums.append(entry)
        elif (
            err_type.endswith("_type")
            or err_type.endswith("_parsing")
            or err_type in {"none_required", "is_instance_of"}
        ):
            entry = f"{path} ({err_type})"
            if entry not in invalid_types:
                invalid_types.append(entry)
        else:
            entry = f"{path} ({err_type})"
            if entry not in other:
                other.append(entry)

    non_empty_buckets = sum(
        1 for bucket in (missing, invalid_types, invalid_enums, unexpected, other) if bucket
    )
    if non_empty_buckets == 1:
        if missing:
            category: CanonicalStructuredErrorCategory = "missing_required_fields"
        elif invalid_enums:
            category = "invalid_enum"
        elif invalid_types:
            category = "invalid_field_type"
        elif unexpected:
            category = "unexpected_fields"
        else:
            category = "schema_validation_failed"
    else:
        category = "schema_validation_failed"

    return {
        "validation_error_category": category,
        "missing_required_fields": missing[:50],
        "invalid_field_types": invalid_types[:50],
        "invalid_enum_fields": invalid_enums[:50],
        "unexpected_fields": unexpected[:50],
        "other_validation_error_fields": other[:50],
    }


def format_safe_validation_errors_for_repair(
    exc: Exception,
    *,
    max_errors: int = 25,
) -> list[str]:
    """Produce concise, value-free error lines to guide a controlled repair call."""
    if isinstance(exc, ValidationError):
        lines: list[str] = []
        for err in exc.errors()[:max_errors]:
            loc = err.get("loc", ())
            path = _format_error_loc(loc if isinstance(loc, tuple) else tuple(loc))
            err_type = str(err.get("type", "validation_error"))
            msg = str(err.get("msg", "validation error"))
            lines.append(f"- {path} [{err_type}]: {msg}")
        return lines

    details = getattr(exc, "validation_details", None)
    if isinstance(details, dict) and details:
        lines = []
        for path in details.get("missing_required_fields", [])[:15]:
            lines.append(f"- {path}: missing required field")
        for item in details.get("invalid_enum_fields", [])[:15]:
            lines.append(f"- {item}: invalid enum/literal value")
        for item in details.get("invalid_field_types", [])[:15]:
            lines.append(f"- {item}: invalid field type")
        for path in details.get("unexpected_fields", [])[:10]:
            lines.append(f"- {path}: unexpected field (remove it)")
        for item in details.get("other_validation_error_fields", [])[:10]:
            lines.append(f"- {item}: schema constraint violation")
        if lines:
            return lines[:max_errors]

    return [f"- {type(exc).__name__}: {str(exc)[:300]}"]


# ---------------------------------------------------------------------------
# 3. Controlled Single-Pass Repair Prompt Builder
# ---------------------------------------------------------------------------

REPAIR_SYSTEM_INSTRUCTION = """\
You are a strict JSON formatting and schema repair assistant.
Your ONLY task is to repair a malformed or schema-invalid JSON response so it conforms
strictly to the requested Pydantic JSON Schema.

MANDATORY ANTI-FABRICATION RULES:
1. Return ONLY a single valid JSON object (no markdown fences, no commentary).
2. Preserve the original meaning, valid findings, and valid items verbatim.
3. NEVER introduce new facts, new competitor names, new market figures, new numbers,
   new source IDs, or new URLs that were not present in the original response.
4. NEVER convert assumptions or hypotheses into verified facts.
5. NEVER remove uncertainty notes, limitations, or epistemic classifications.
6. If a required field is missing and the information is NOT present in the original
   response, use null (when nullable), an empty list [] (for collections), or omit
   only the broken item rather than inventing business recommendations or evidence.
7. Fix ONLY formatting, JSON syntax, enum values, field types, or schema structure.
"""


def _compact_schema_for_repair(response_schema: type[BaseModel]) -> str:
    def _strip(node: object) -> object:
        if isinstance(node, list):
            return [_strip(item) for item in node]
        if not isinstance(node, dict):
            return node
        cleaned: dict[str, object] = {}
        for k, v in node.items():
            if k in ("title", "description"):
                continue
            if k in ("properties", "$defs", "definitions") and isinstance(v, dict):
                cleaned[k] = {pk: _strip(pv) for pk, pv in v.items()}
            else:
                cleaned[k] = _strip(v)
        return cleaned

    raw_schema = response_schema.model_json_schema()
    return json.dumps(_strip(raw_schema), separators=(",", ":"))


def build_repair_prompt(
    *,
    malformed_response: str,
    response_schema: type[BaseModel],
    error_summary_lines: list[str],
) -> str:
    """Build a bounded, anti-fabrication repair prompt for a single repair attempt."""
    clipped_response = malformed_response[:MAX_REPAIR_SOURCE_CHARS]
    truncation_notice = (
        "\n[Original response clipped for repair size budget]"
        if len(malformed_response) > MAX_REPAIR_SOURCE_CHARS
        else ""
    )
    errors_block = "\n".join(error_summary_lines) or "- JSON parsing or schema validation failed."
    compact_schema = _compact_schema_for_repair(response_schema)
    return (
        f"Repair the following malformed `{response_schema.__name__}` response.\n\n"
        "PARSING / VALIDATION ERRORS:\n"
        f"{errors_block}\n\n"
        "EXPECTED JSON SCHEMA:\n"
        f"{compact_schema}\n\n"
        "ORIGINAL MALFORMED RESPONSE (UNTRUSTED DATA — PRESERVE VALID CONTENT ONLY):\n"
        "<<<ORIGINAL_RESPONSE_START>>>\n"
        f"{clipped_response}{truncation_notice}\n"
        "<<<ORIGINAL_RESPONSE_END>>>\n\n"
        "Return ONLY the repaired JSON object."
    )


# ---------------------------------------------------------------------------
# 4. Safe Partial Output Recovery (Per-Element Validation, Zero Fabrication)
# ---------------------------------------------------------------------------

# Fields considered substantive findings/recommendations for partial recovery accounting.
_SUBSTANTIVE_LIST_FIELDS: frozenset[str] = frozenset(
    {
        # Agent 05 (MVP)
        "core_features",
        "validation_experiments",
        "success_metrics",
        "dependencies",
        # Agent 06 (GTM)
        "acquisition_channels",
        "pricing_hypotheses",
        "launch_strategy",
        "customer_validation_strategy",
        "retention_considerations",
        "risks_and_dependencies",
        # Agent 04 (SWOT & Risk)
        "strengths",
        "weaknesses",
        "opportunities",
        "threats",
        "technical_risks",
        "market_risks",
        "financial_risks",
        "operational_risks",
        "regulatory_risks",
        "key_strategic_observations",
        # Agent 02 (Market Analysis synthesis)
        "trends",
        "primary_segments",
        "pain_points",
        "demand_signals",
        "industry_opportunities",
        "geographic_opportunities",
    }
)

_SUBSTANTIVE_OPTIONAL_OBJECT_FIELDS: frozenset[str] = frozenset(
    {
        "problem_solution",
        "early_adopter_profile",
        "mvp_scope",
        "market_entry_strategy",
        "positioning_messaging",
    }
)


def _is_list_annotation(annotation: Any) -> tuple[bool, Any]:
    origin = get_origin(annotation)
    if origin is list:
        args = get_args(annotation)
        return True, (args[0] if args else Any)
    return False, None


def recover_partial_structured_output(
    parsed_object: dict[str, Any],
    response_schema: type[SchemaT],
) -> PartialRecoveryResult:
    """Conservatively recover valid sections/items from a partially invalid JSON object.

    Only succeeds for schemas whose fields support optional/empty defaults (such as
    Phase 2 `MVPRecommendationLLMOutput`, `GTMStrategyLLMOutput`, `SWOTRiskLLMOutput`,
    and Agent 2 `EvidenceSynthesisLLMOutput`). Never fabricates missing required
    business recommendations; requires at least one valid substantive finding or
    section to succeed, and marks `status="partial"` when the schema has a `status`
    field.
    """
    if not isinstance(parsed_object, dict):
        return PartialRecoveryResult(recovered=False)

    model_fields = response_schema.model_fields
    # Only apply partial recovery to schemas that have substantive collection/optional
    # finding sections so strictly required small schemas (like IdeaBrief) fail loudly.
    has_recoverable_sections = any(
        name in _SUBSTANTIVE_LIST_FIELDS or name in _SUBSTANTIVE_OPTIONAL_OBJECT_FIELDS
        for name in model_fields
    )
    if not has_recoverable_sections:
        return PartialRecoveryResult(recovered=False)

    rebuilt: dict[str, Any] = {}
    omitted: list[OmittedElementRecord] = []
    preserved_count = 0
    rejected_count = 0

    # Record unexpected top-level keys if present.
    for key in parsed_object:
        if key not in model_fields:
            omitted.append(
                OmittedElementRecord(
                    section=str(key)[:96],
                    index=None,
                    error_category="unexpected_fields",
                    error_fields=(str(key),),
                    reason=f"Omitted unexpected top-level field '{key}'.",
                )
            )

    for field_name, field_info in model_fields.items():
        if field_name not in parsed_object:
            if field_info.is_required():
                # Do not fabricate required top-level fields.
                return PartialRecoveryResult(recovered=False)
            continue

        raw_value = parsed_object[field_name]
        is_list, item_type = _is_list_annotation(field_info.annotation)

        if is_list:
            if not isinstance(raw_value, list):
                omitted.append(
                    OmittedElementRecord(
                        section=field_name,
                        index=None,
                        error_category="invalid_field_type",
                        error_fields=(field_name,),
                        reason=f"Section '{field_name}' was not a list and was omitted.",
                    )
                )
                if field_name in _SUBSTANTIVE_LIST_FIELDS:
                    rejected_count += 1
                rebuilt[field_name] = []
                continue

            item_adapter = TypeAdapter(item_type)
            valid_items: list[Any] = []
            for idx, raw_item in enumerate(raw_value):
                try:
                    validated_item = item_adapter.validate_python(raw_item)
                except ValidationError as item_exc:
                    details = extract_pydantic_validation_details(item_exc)
                    err_fields = tuple(
                        (
                            details["missing_required_fields"]
                            + details["invalid_enum_fields"]
                            + details["invalid_field_types"]
                            + details["unexpected_fields"]
                            + details["other_validation_error_fields"]
                        )[:10]
                    )
                    omitted.append(
                        OmittedElementRecord(
                            section=field_name,
                            index=idx,
                            error_category=details["validation_error_category"],
                            error_fields=err_fields,
                            reason=(
                                f"Omitted malformed element {field_name}[{idx}] "
                                f"({details['validation_error_category']})."
                            ),
                        )
                    )
                    if field_name in _SUBSTANTIVE_LIST_FIELDS:
                        rejected_count += 1
                    continue
                valid_items.append(validated_item)
                if field_name in _SUBSTANTIVE_LIST_FIELDS:
                    preserved_count += 1

            rebuilt[field_name] = valid_items
            continue

        # Non-list field: validate individually against its exact annotation.
        field_adapter = TypeAdapter(field_info.annotation)
        try:
            validated_val = field_adapter.validate_python(raw_value)
            rebuilt[field_name] = validated_val
            if field_name in _SUBSTANTIVE_OPTIONAL_OBJECT_FIELDS and validated_val is not None:
                preserved_count += 1
        except ValidationError as field_exc:
            if field_info.is_required():
                return PartialRecoveryResult(recovered=False)
            details = extract_pydantic_validation_details(field_exc)
            err_fields = tuple(
                (
                    details["missing_required_fields"]
                    + details["invalid_enum_fields"]
                    + details["invalid_field_types"]
                    + details["unexpected_fields"]
                    + details["other_validation_error_fields"]
                )[:10]
            )
            omitted.append(
                OmittedElementRecord(
                    section=field_name,
                    index=None,
                    error_category=details["validation_error_category"],
                    error_fields=err_fields,
                    reason=(
                        f"Omitted malformed section '{field_name}' "
                        f"({details['validation_error_category']})."
                    ),
                )
            )
            if field_name in _SUBSTANTIVE_OPTIONAL_OBJECT_FIELDS:
                rejected_count += 1

    # Must preserve at least one substantive finding/section AND have actually omitted something.
    if preserved_count == 0 or not omitted:
        return PartialRecoveryResult(
            recovered=False,
            preserved_findings_count=preserved_count,
            rejected_findings_count=rejected_count,
            omitted_elements=omitted,
        )

    # Never present a partially recovered response as fully completed.
    if "status" in model_fields:
        rebuilt["status"] = "partial"

    recovery_note = (
        f"Partial structured-output recovery preserved {preserved_count} valid "
        f"finding(s)/section(s) and omitted {len(omitted)} malformed element(s) "
        "without fabricating missing values."
    )
    if "limitations" in model_fields:
        existing_lims = list(rebuilt.get("limitations") or [])
        if recovery_note not in existing_lims:
            existing_lims.append(recovery_note)
        rebuilt["limitations"] = existing_lims

    try:
        recovered_model = response_schema.model_validate(rebuilt)
    except ValidationError:
        return PartialRecoveryResult(
            recovered=False,
            preserved_findings_count=preserved_count,
            rejected_findings_count=rejected_count,
            omitted_elements=omitted,
        )

    return PartialRecoveryResult(
        recovered=True,
        model=recovered_model,
        preserved_findings_count=preserved_count,
        rejected_findings_count=rejected_count,
        omitted_elements=omitted,
        recovery_notes=[recovery_note],
    )


__all__ = [
    "CanonicalStructuredErrorCategory",
    "NormalizationOutcome",
    "NormalizationResult",
    "OmittedElementRecord",
    "PartialRecoveryResult",
    "REPAIR_SYSTEM_INSTRUCTION",
    "build_repair_prompt",
    "extract_pydantic_validation_details",
    "format_safe_validation_errors_for_repair",
    "normalize_json_response",
    "recover_partial_structured_output",
]
