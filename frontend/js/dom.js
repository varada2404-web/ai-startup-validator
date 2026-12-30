/**
 * Safe DOM construction and formatting utilities.
 * Never inserts untrusted strings via innerHTML.
 */

import { EPISTEMIC_LABELS, TWO_PHASE_STATUS_LABELS } from "./config.js";

const SAFE_URL_PROTOCOLS = new Set(["http:", "https:"]);

const SCALE_MULTIPLIERS = Object.freeze({
  unit: 1,
  units: 1,
  usd: 1,
  inr: 1,
  eur: 1,
  gbp: 1,
  thousand: 1_000,
  k: 1_000,
  lakh: 100_000,
  lakhs: 100_000,
  million: 1_000_000,
  crore: 10_000_000,
  crores: 10_000_000,
  billion: 1_000_000_000,
  trillion: 1_000_000_000_000,
});

export function el(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== "" && text !== null && text !== undefined) {
    node.textContent = String(text);
  }
  return node;
}

export function clearChildren(node) {
  if (node) node.replaceChildren();
}

export function createBadge(text, variant = "neutral") {
  return el("span", `pill-tag pill-${variant}`, text);
}

export function safeExternalUrl(rawUrl) {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) return null;
  try {
    const parsed = new URL(rawUrl.trim());
    if (!SAFE_URL_PROTOCOLS.has(parsed.protocol)) return null;
    return parsed.href;
  } catch {
    return null;
  }
}

export function createExternalLink(url, label, className = "source-url") {
  const safeHref = safeExternalUrl(url);
  if (!safeHref) {
    return el("span", className, label || url || "Unavailable URL");
  }
  const anchor = el("a", className, label || safeHref);
  anchor.href = safeHref;
  anchor.target = "_blank";
  anchor.rel = "noopener noreferrer";
  return anchor;
}

export function createSourceRefChip(sourceId, anchorPrefix = "agent2-source-") {
  const safeId = String(sourceId || "").trim();
  if (!safeId) return el("span", "source-ref-chip", "Unknown");
  const link = el("a", "source-ref-chip", safeId);
  link.href = `#${anchorPrefix}${encodeURIComponent(safeId)}`;
  link.title = `Jump to evidence source ${safeId}`;
  return link;
}

export function formatLabel(value) {
  if (!value) return "Unknown";
  return String(value)
    .replaceAll("_", " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

const ERROR_DETAILS_UNAVAILABLE = "Error details unavailable";
const STACK_TRACE_MARKERS = [/^Traceback(?: \(most recent call last\))?:?$/i, /^\s*at\s+\S+/, /^\s*File\s+[\"']/i];

function safeErrorText(value) {
  if (typeof value !== "string") return "";
  const firstLine = value.split(/[\r\n\u2028\u2029]/, 1)[0].trim();
  if (!firstLine || firstLine === "[object Object]" || STACK_TRACE_MARKERS.some((marker) => marker.test(firstLine))) {
    return "";
  }
  return firstLine
    .replace(/\bauthorization\b\s*[:=]\s*bearer\s+[^\s,;]+/gi, "authorization=[redacted]")
    .replace(/\b(bearer)\s+[A-Za-z0-9._~+/-]+=*/gi, "$1 [redacted]")
    .replace(/\b(api[_-]?key|key|authorization|bearer|token|password|secret|credential)\b\s*[:=]\s*[^\s,;]+/gi, "$1=[redacted]")
    .replace(/\b(?:sk-[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9_-]{8,}|tvly-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{20,})\b/g, "[redacted]")
    .slice(0, 240);
}

/** Formats known error shapes as short, safe user-facing text without serializing objects. */
export function formatErrorMessage(error) {
  if (typeof error === "string") return safeErrorText(error) || ERROR_DETAILS_UNAVAILABLE;
  if (!error || typeof error !== "object" || Array.isArray(error)) return ERROR_DETAILS_UNAVAILABLE;

  const message = safeErrorText(error.message);
  const code = safeErrorText(error.code).replace(/[^\w.-]/g, "").slice(0, 64);
  const section = safeErrorText(error.section);
  const detail = message || ERROR_DETAILS_UNAVAILABLE;
  const contextualDetail = section ? `${section}: ${detail}` : detail;
  return code ? `[${code}] ${contextualDetail}` : contextualDetail;
}

export function formatPercent(fraction) {
  if (typeof fraction !== "number" || Number.isNaN(fraction)) return "—";
  return `${Math.round(fraction * 100)}%`;
}

export function formatGrowthRate(rate) {
  if (typeof rate !== "number" || !Number.isFinite(rate)) return null;
  return `${rate.toFixed(1).replace(/\.0$/, "")}%`;
}

export function formatScore(score) {
  if (typeof score !== "number" || Number.isNaN(score)) return null;
  return score.toFixed(2);
}

export function formatMarketSizeValue(estimate, fallbackCurrency = "USD") {
  if (!estimate || estimate.value === null || estimate.value === undefined) {
    return null;
  }
  if (typeof estimate.value !== "number" || !Number.isFinite(estimate.value)) {
    return null;
  }
  const currency = (estimate.currency || fallbackCurrency || "").toUpperCase();
  const unit = estimate.unit ? String(estimate.unit).trim() : "";
  const formattedNumber = estimate.value.toLocaleString(undefined, {
    maximumFractionDigits: 2,
  });
  const unitLabel = unit && unit.toUpperCase() !== currency ? ` ${unit}` : "";
  return `${currency ? `${currency} ` : ""}${formattedNumber}${unitLabel}`.trim();
}

export function toBaseMonetaryValue(estimate) {
  if (!estimate || typeof estimate.value !== "number" || !Number.isFinite(estimate.value)) {
    return null;
  }
  const unitKey = String(estimate.unit || "").trim().toLowerCase();
  const multiplier = SCALE_MULTIPLIERS[unitKey];
  if (!multiplier) return null;
  return estimate.value * multiplier;
}

export function appendDefinition(list, label, value, { isLink = false } = {}) {
  if (value === null || value === undefined || value === "") return;
  list.append(el("dt", "", label));
  const dd = el("dd");
  if (isLink) {
    dd.append(createExternalLink(String(value), String(value), "source-url"));
  } else {
    dd.textContent = String(value);
  }
  list.append(dd);
}

export function safeSetAttr(node, name, value) {
  if (node && typeof node.setAttribute === "function") {
    node.setAttribute(name, String(value));
  }
}

export function safeAddListener(node, eventName, handler) {
  if (node && typeof node.addEventListener === "function") {
    node.addEventListener(eventName, handler);
  }
}

export function statusBadgeVariant(status) {
  if (status === "succeeded" || status === "completed" || status === "available" || status === "consistent") {
    return "ok";
  }
  if (status === "partial" || status === "limited" || status === "insufficient_evidence" || status === "insufficient" || status === "needs_clarification" || status === "undetermined") {
    return "warn";
  }
  if (status === "failed" || status === "unavailable" || status === "malformed" || status === "conflict" || status === "unsupported_claim") {
    return "missing";
  }
  if (status === "running" || status === "active") {
    return "user";
  }
  return "neutral";
}

export function statusDisplayLabel(status) {
  if (!status) return "Unknown";
  return TWO_PHASE_STATUS_LABELS[status] || formatLabel(status);
}

export function createEpistemicBadge(type) {
  const key = typeof type === "string" ? type.trim() : "";
  const label = EPISTEMIC_LABELS[key] || formatLabel(key || "inference");
  let variant = "model";
  if (key === "source_attributed" || key === "extracted_fact" || key === "observed_market_pricing" || key === "evidence_backed_benchmark" || key === "experimentally_validated_pricing") {
    variant = "ok";
  } else if (key === "derived_estimate" || key === "derived_pricing_estimate") {
    variant = "user";
  } else if (key === "assumption_or_hypothesis" || key === "proposed_pricing_hypothesis" || key === "proposed_experimental_threshold" || key === "insufficient_evidence") {
    variant = "warn";
  }
  return createBadge(label, variant);
}

export function appendList(container, values, className = "editorial-list") {
  if (!Array.isArray(values) || values.length === 0) return;
  const list = el("ul", className);
  for (const value of values) {
    if (typeof value === "string" && value.trim()) {
      list.append(el("li", "", value.trim()));
    }
  }
  if (list.childElementCount) container.append(list);
}

export function appendField(container, label, value) {
  if (value === null || value === undefined || value === "") return;
  if (Array.isArray(value) && value.length === 0) return;
  const row = el("div", "orchestration-field");
  row.append(el("span", "orchestration-field-label", label));
  row.append(el("span", "orchestration-field-value", Array.isArray(value) ? value.join(", ") : value));
  container.append(row);
}

export function appendLabeledList(container, label, values, className = "editorial-list") {
  if (!Array.isArray(values) || values.length === 0) return;
  const wrap = el("div", "agent3-labeled-list");
  wrap.append(el("p", "orchestration-field-label", label));
  appendList(wrap, values, className);
  if (wrap.childElementCount > 1) container.append(wrap);
}

function extractDomainLabel(rawUrl) {
  const safeHref = safeExternalUrl(rawUrl);
  if (!safeHref) return null;
  try {
    return new URL(safeHref).hostname.toLowerCase().replace(/^www\./, "") || null;
  } catch {
    return null;
  }
}

function appendReferenceChip(
  row,
  rawId,
  label,
  resolver,
  anchorPrefix,
  onJump,
  kind,
  seenReferences,
  { resolveSourceRecord = null, onOpenEvidence = null } = {},
) {
  const id = typeof rawId === "string" ? rawId.trim() : "";
  if (!id) return;
  const targetId = typeof resolver === "function" ? resolver(id) : id;
  if (typeof targetId !== "string" || !targetId.trim()) {
    const unavailableKey = `unavailable:${kind}:${id}`;
    if (seenReferences.has(unavailableKey)) return;
    seenReferences.add(unavailableKey);
    row.append(el("span", "source-ref-unavailable", `Unavailable evidence reference: ${id}`));
    return;
  }
  const referenceKey = `${kind}:${targetId}`;
  if (seenReferences.has(referenceKey)) return;
  seenReferences.add(referenceKey);

  if (kind === "source" && typeof onOpenEvidence === "function") {
    const record = typeof resolveSourceRecord === "function" ? resolveSourceRecord(targetId) || resolveSourceRecord(id) : null;
    const domain = extractDomainLabel(record?.url);
    const fallbackNum = seenReferences.size;
    const displayLabel = domain || record?.publisher || record?.title || `Source ${fallbackNum} ↗`;
    const btn = el("button", "pc-citation-pill");
    btn.type = "button";
    safeSetAttr(btn, "data-source-id", targetId);
    btn.title = record?.title ? `${displayLabel} — ${record.title}` : `Inspect evidence source ${targetId}`;
    btn.append(el("span", "pc-citation-pill-domain", displayLabel));
    safeAddListener(btn, "click", (evt) => {
      evt.preventDefault();
      onOpenEvidence(record, targetId);
    });
    row.append(btn);
    return;
  }

  const chip = el("a", "source-ref-chip", label || id);
  chip.href = `#${anchorPrefix}${encodeURIComponent(targetId)}`;
  chip.title = kind === "claim" ? `Jump to evidence claim ${id}` : `Jump to evidence source ${id}`;
  if (onJump) safeAddListener(chip, "click", onJump);
  row.append(chip);
}

export function appendEvidenceRefs(container, refs, {
  anchorPrefix = "eval-source-",
  claimAnchorPrefix = "eval-claim-",
  onJump = null,
  resolveSourceId = null,
  resolveClaimId = null,
  resolveSourceRecord = null,
  onOpenEvidence = null,
} = {}) {
  const isStrategicRef = refs && typeof refs === "object" && !Array.isArray(refs);
  if ((!Array.isArray(refs) || refs.length === 0) && !isStrategicRef) return;
  if (isStrategicRef && ![
    refs.canonical_source_ids,
    refs.original_source_ids,
    refs.claim_ids,
  ].some((ids) => Array.isArray(ids) && ids.length > 0)) return;
  const row = el("div", "agent3-citation-chips");
  const seenReferences = new Set();
  const drawerOpts = { resolveSourceRecord, onOpenEvidence };
  if (isStrategicRef) {
    for (const id of Array.isArray(refs.canonical_source_ids) ? refs.canonical_source_ids : []) {
      appendReferenceChip(row, id, `Source ${id}`, resolveSourceId, anchorPrefix, onJump, "source", seenReferences, drawerOpts);
    }
    for (const id of Array.isArray(refs.original_source_ids) ? refs.original_source_ids : []) {
      appendReferenceChip(row, id, `Original ${id}`, resolveSourceId, anchorPrefix, onJump, "source", seenReferences, drawerOpts);
    }
    for (const id of Array.isArray(refs.claim_ids) ? refs.claim_ids : []) {
      appendReferenceChip(row, id, `Claim ${id}`, resolveClaimId, claimAnchorPrefix, onJump, "claim", seenReferences);
    }
  } else {
    for (const ref of refs) {
      if (typeof ref === "string" && ref.trim()) {
        appendReferenceChip(row, ref, ref.trim(), resolveSourceId, anchorPrefix, onJump, "source", seenReferences, drawerOpts);
        continue;
      }
      if (ref && typeof ref === "object") {
        const targetId = ref.canonical_source_id || ref.source_id || "";
        if (targetId) {
          appendReferenceChip(row, targetId, targetId, resolveSourceId, anchorPrefix, onJump, "source", seenReferences, drawerOpts);
        }
        if (ref.url) {
          row.append(createExternalLink(ref.url, ref.title || ref.url, "source-url"));
        }
      }
    }
  }
  if (row.childElementCount) container.append(row);
}

export function formatTimestamp(isoString) {
  if (!isoString) return "Unavailable";
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) return String(isoString);
  return parsed.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

const EVIDENCE_CLASS_META = Object.freeze({
  VERIFIED: { label: "Verified", variant: "verified" },
  PARTIALLY_SUPPORTED: { label: "Partially Supported", variant: "partially_supported" },
  UNVERIFIED: { label: "Unverified", variant: "unverified" },
  CONFLICTING: { label: "Conflicting", variant: "conflicting" },
  INFERRED: { label: "Inferred", variant: "inferred" },
  ASSUMPTION: { label: "Assumption", variant: "assumption" },
});

function closeActiveExplanationModal() {
  if (typeof document === "undefined") return;
  const existing = document.getElementById("pitchcheck-evidence-explanation-modal");
  if (existing && typeof existing.remove === "function") {
    existing.remove();
  }
}

/**
 * Opens a compact, accessible modal displaying dynamic backend evidence
 * classification diagnostics, validation checks, source links, and calculation usage.
 */
export function openEvidenceExplanationModal(
  classification,
  explanation,
  { onJumpToEvidence = null } = {},
) {
  if (typeof document === "undefined" || !document.body) return;
  closeActiveExplanationModal();

  const rawKey = String(explanation?.classification || classification || "UNVERIFIED").toUpperCase();
  const meta = EVIDENCE_CLASS_META[rawKey] || { label: formatLabel(rawKey), variant: "unverified" };

  const backdrop = el("div", "ec-modal-backdrop");
  backdrop.id = "pitchcheck-evidence-explanation-modal";
  safeSetAttr(backdrop, "role", "dialog");
  safeSetAttr(backdrop, "aria-modal", "true");
  safeSetAttr(backdrop, "aria-label", `${meta.label} evidence classification explanation`);

  const dialog = el("div", "ec-modal-dialog");

  const header = el("div", "ec-modal-header");
  const titleWrap = el("div", "ec-modal-title-wrap");
  titleWrap.append(el("span", `ec-badge ec-badge-${meta.variant}`, meta.label));
  titleWrap.append(el("h4", "ec-modal-title", "Evidence Classification Details"));
  header.append(titleWrap);

  const closeBtn = el("button", "ec-modal-close", "Close");
  closeBtn.type = "button";
  safeSetAttr(closeBtn, "aria-label", "Close evidence explanation");
  safeAddListener(closeBtn, "click", closeActiveExplanationModal);
  header.append(closeBtn);
  dialog.append(header);

  const body = el("div", "ec-modal-body");

  if (!explanation || typeof explanation !== "object") {
    body.append(
      el(
        "p",
        "ec-modal-reason",
        "Detailed backend classification diagnostics were not provided for this evidence item.",
      ),
    );
  } else {
    if (explanation.classification_reason) {
      body.append(el("p", "ec-modal-reason", explanation.classification_reason));
    }

    // Calculation Eligibility (Per-Tier) & Actual Usage
    const calcBox = el("div", "ec-modal-section");
    const te = explanation.tier_eligibility && typeof explanation.tier_eligibility === "object"
      ? explanation.tier_eligibility
      : null;

    if (te) {
      calcBox.append(el("h5", "ec-modal-heading", "Per-Tier Calculation Eligibility"));
      const tierRows = [
        ["TAM", Boolean(te.tam_eligible), te.tam_eligibility_reason],
        ["SAM", Boolean(te.sam_eligible), te.sam_eligibility_reason],
        ["SOM", Boolean(te.som_eligible), te.som_eligibility_reason],
      ];
      for (const [tierLabel, isElig, reasonText] of tierRows) {
        const tRow = el("div", "ec-source-item");
        const tHead = el("div", "tp-badge-row");
        tHead.append(el("strong", "", tierLabel));
        tHead.append(createBadge(isElig ? "Eligible" : "Ineligible", isElig ? "ok" : "warn"));
        tRow.append(tHead);
        if (reasonText) tRow.append(el("p", "swot-finding-detail", reasonText));
        calcBox.append(tRow);
      }

      const usageHead = el("div", "tp-badge-row");
      usageHead.append(el("h5", "ec-modal-heading", "Actual Calculation Usage"));
      usageHead.append(
        createBadge(
          te.actually_used
            ? `Used in ${(te.used_in_tiers || []).join(", ")}`
            : "Not Used in Active Calculation",
          te.actually_used ? "ok" : "neutral",
        ),
      );
      calcBox.append(usageHead);
      if (!te.actually_used && te.unused_reason) {
        appendField(calcBox, "Why Not Used", te.unused_reason);
      }
    } else {
      const calcHead = el("div", "tp-badge-row");
      calcHead.append(el("h5", "ec-modal-heading", "TAM / SAM / SOM Calculation Eligibility"));
      calcHead.append(
        createBadge(
          explanation.calculation_eligibility ? "Eligible for Calculation" : "Excluded from Calculation",
          explanation.calculation_eligibility ? "ok" : "warn",
        ),
      );
      calcBox.append(calcHead);
      if (!explanation.calculation_eligibility && explanation.calculation_exclusion_reason) {
        appendField(calcBox, "Exclusion Reason", explanation.calculation_exclusion_reason);
      }
    }

    if (explanation.calculation_usage) {
      const usage = explanation.calculation_usage;
      if (usage.original_value !== null && usage.original_value !== undefined) {
        appendField(
          calcBox,
          "Original Value",
          `${usage.currency ? `${usage.currency} ` : ""}${usage.original_value} ${usage.original_unit || ""}`.trim(),
        );
      }
      if (usage.normalized_value !== null && usage.normalized_value !== undefined) {
        appendField(
          calcBox,
          "Normalized Value",
          `${usage.currency ? `${usage.currency} ` : ""}${Number(usage.normalized_value).toLocaleString()}${usage.normalization_applied ? " (normalized)" : ""}`,
        );
      }
      if (usage.actually_used !== false && Array.isArray(usage.used_in_tiers) && usage.used_in_tiers.length > 0) {
        appendField(calcBox, "Formula", usage.formula);
        appendField(calcBox, "Contribution", usage.contribution_summary);
      } else if (!te && usage.unused_reason) {
        appendField(calcBox, "Why Not Used", usage.unused_reason);
      }
    }
    body.append(calcBox);

    // Assessments
    const assessBox = el("div", "ec-modal-section");
    assessBox.append(el("h5", "ec-modal-heading", "Validation Assessments"));
    appendField(assessBox, "Geography", explanation.geography_assessment);
    appendField(assessBox, "Source Reliability", explanation.source_reliability_assessment);
    appendField(assessBox, "Claim Support", explanation.claim_support_assessment);
    appendField(assessBox, "Uncertainty", explanation.uncertainty_explanation);
    body.append(assessBox);

    // Supporting / Conflicting Sources
    const sources = Array.isArray(explanation.supporting_sources)
      ? explanation.supporting_sources
      : [];
    if (sources.length > 0) {
      const srcBox = el("div", "ec-modal-section");
      srcBox.append(
        el(
          "h5",
          "ec-modal-heading",
          rawKey === "CONFLICTING"
            ? `Conflicting Sources (${sources.length})`
            : `Supporting Sources (${sources.length})`,
        ),
      );
      for (const src of sources) {
        const sCard = el("div", "ec-source-item");
        const sTop = el("div", "tp-badge-row");
        const displayId = src.canonical_source_id || src.source_id;
        if (displayId) {
          const chip = createSourceRefChip(displayId, "eval-source-");
          if (onJumpToEvidence) {
            safeAddListener(chip, "click", (evt) => {
              closeActiveExplanationModal();
              onJumpToEvidence(evt);
            });
          }
          sTop.append(chip);
        }
        if (src.reported_value) sTop.append(createBadge(src.reported_value, "user"));
        if (src.geography) sTop.append(createBadge(src.geography, "neutral"));
        if (src.reporting_period) sTop.append(createBadge(src.reporting_period, "neutral"));
        if (src.reliability) sTop.append(createBadge(formatLabel(src.reliability), "model"));
        sCard.append(sTop);

        if (src.url) {
          sCard.append(createExternalLink(src.url, src.title || src.url, "source-url"));
        } else if (src.title) {
          sCard.append(el("p", "swot-finding-text", src.title));
        }
        if (src.excerpt) {
          sCard.append(el("blockquote", "ec-source-excerpt", src.excerpt));
        }
        srcBox.append(sCard);
      }
      body.append(srcBox);
    }

    // Expandable Validation Checks & Verification Steps
    const passed = Array.isArray(explanation.validation_checks) ? explanation.validation_checks : [];
    const failed = Array.isArray(explanation.failed_or_incomplete_checks)
      ? explanation.failed_or_incomplete_checks
      : [];
    if (passed.length > 0 || failed.length > 0) {
      const details = el("details", "ec-modal-details");
      details.append(
        el(
          "summary",
          "ec-modal-summary",
          `Validation Checks (${passed.length} passed · ${failed.length} incomplete/failed)`,
        ),
      );
      if (passed.length > 0) appendLabeledList(details, "Checks Passed", passed.map(formatLabel));
      if (failed.length > 0) appendLabeledList(details, "Incomplete or Failed Checks", failed.map(formatLabel));
      body.append(details);
    }

    if (Array.isArray(explanation.limitations) && explanation.limitations.length > 0) {
      const limBox = el("div", "ec-modal-section");
      appendLabeledList(limBox, "Limitations", explanation.limitations);
      body.append(limBox);
    }

    if (
      Array.isArray(explanation.recommended_verification_steps) &&
      explanation.recommended_verification_steps.length > 0
    ) {
      const stepBox = el("div", "ec-modal-section");
      appendLabeledList(
        stepBox,
        "Recommended Verification Steps",
        explanation.recommended_verification_steps,
      );
      body.append(stepBox);
    }
  }

  dialog.append(body);
  backdrop.append(dialog);

  safeAddListener(backdrop, "click", (evt) => {
    if (evt.target === backdrop) closeActiveExplanationModal();
  });
  const onKeyDown = (evt) => {
    if (evt.key === "Escape") {
      closeActiveExplanationModal();
      if (typeof document.removeEventListener === "function") {
        document.removeEventListener("keydown", onKeyDown);
      }
    }
  };
  if (typeof document.addEventListener === "function") {
    document.addEventListener("keydown", onKeyDown);
  }
  document.body.append(backdrop);
}

/**
 * Renders a compact, clickable evidence classification badge that reveals
 * structured backend validation diagnostics on click.
 */
export function createInteractiveClassificationBadge(
  classification,
  explanation,
  { onJumpToEvidence = null } = {},
) {
  const rawKey = String(explanation?.classification || classification || "UNVERIFIED").toUpperCase();
  const meta = EVIDENCE_CLASS_META[rawKey] || { label: formatLabel(rawKey), variant: "unverified" };
  const btn = el("button", `ec-badge ec-badge-interactive ec-badge-${meta.variant}`, meta.label);
  btn.type = "button";
  btn.title = `Click to inspect why this evidence is classified as ${meta.label}`;
  safeSetAttr(btn, "aria-haspopup", "dialog");
  safeAddListener(btn, "click", () => {
    openEvidenceExplanationModal(rawKey, explanation, { onJumpToEvidence });
  });
  return btn;
}
