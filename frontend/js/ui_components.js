/**
 * PitchCheck.ai — Reusable Executive SaaS UI Components (Vanilla JS).
 *
 * Strictly safe DOM construction (textContent only, no unsafe innerHTML).
 * Preserves canonical source IDs internally and never fabricates metrics,
 * URLs, verdicts, or risk coordinates.
 */

import { METHOD_LABELS } from "./config.js";
import {
  createBadge,
  createExternalLink,
  el,
  formatLabel,
  formatMarketSizeValue,
  safeAddListener,
  safeExternalUrl,
  safeSetAttr,
  statusDisplayLabel,
  toBaseMonetaryValue,
} from "./dom.js";

// ---------------------------------------------------------------------------
// 1. Publisher Domain Extraction
// ---------------------------------------------------------------------------
export function extractPublisherDomain(rawUrl) {
  const safe = safeExternalUrl(rawUrl);
  if (!safe) return null;
  try {
    const host = new URL(safe).hostname.toLowerCase();
    return host.replace(/^www\./, "") || null;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// 2. Consistent Status, Confidence, and Verdict Badges
// ---------------------------------------------------------------------------
function normalizeStatusTone(status) {
  const key = String(status || "").trim().toLowerCase();
  if (["succeeded", "completed", "available", "consistent", "verified"].includes(key)) {
    return "succeeded";
  }
  if (
    [
      "partial",
      "limited",
      "insufficient_evidence",
      "insufficient",
      "needs_clarification",
      "undetermined",
      "degraded",
    ].includes(key)
  ) {
    return "partial";
  }
  if (["failed", "unavailable", "malformed", "conflict", "error"].includes(key)) {
    return "failed";
  }
  return "pending";
}

export function renderStatusBadge(status, prefix = "") {
  const tone = normalizeStatusTone(status);
  const labelText = status ? statusDisplayLabel(status) : "Pending";
  const pill = el("span", `pc-status-pill pc-status-pill--${tone}`);
  const dot = el("span", "pc-status-dot");
  safeSetAttr(dot, "aria-hidden", "true");
  pill.append(dot, el("span", "", prefix ? `${prefix}: ${labelText}` : labelText));
  return pill;
}

export function renderConfidenceIndicator(confidence) {
  if (!confidence) return null;
  return el("span", "pc-confidence-pill", `Confidence: ${formatLabel(confidence)}`);
}

export function renderVerdictBadge(verdict) {
  const key = String(verdict || "").trim().toUpperCase();
  if (!["GO", "VALIDATE", "PIVOT"].includes(key)) return null;
  const mod = key.toLowerCase();
  const badge = el("span", `pc-verdict-badge pc-verdict-badge--${mod}`, `Verdict: ${key}`);
  safeSetAttr(badge, "data-verdict", key);
  return badge;
}

// ---------------------------------------------------------------------------
// 3. Unified Agent Header & Summary-First Executive Card
// ---------------------------------------------------------------------------
export function renderAgentHeader({
  agentNumber = "",
  title = "",
  phase = "",
  status = null,
  availability = null,
  analysisStatus = null,
  confidence = null,
  subtitle = "",
  icon = "",
  verdict = null,
} = {}) {
  const header = el("div", "pc-agent-header");

  const left = el("div", "pc-agent-header-left");
  if (icon || agentNumber) {
    const iconBox = el("div", "pc-agent-icon", icon || agentNumber);
    safeSetAttr(iconBox, "aria-hidden", "true");
    left.append(iconBox);
  }

  const titleWrap = el("div", "report-section-title-wrap");
  const kickerParts = [agentNumber ? `AGENT ${agentNumber}` : "", phase].filter(Boolean);
  if (kickerParts.length > 0) {
    titleWrap.append(el("span", "pc-agent-meta-kicker", kickerParts.join(" · ")));
  }
  titleWrap.append(el("h3", "report-section-title", title));
  if (subtitle) {
    titleWrap.append(el("p", "tp-section-lead", subtitle));
  }
  left.append(titleWrap);

  const badges = el("div", "pc-agent-header-badges");
  const vBadge = renderVerdictBadge(verdict);
  if (vBadge) badges.append(vBadge);
  if (status) badges.append(renderStatusBadge(status, "Status"));
  if (availability && availability !== status) {
    badges.append(renderStatusBadge(availability, "Coverage"));
  }
  if (analysisStatus && analysisStatus !== availability && analysisStatus !== status) {
    badges.append(renderStatusBadge(analysisStatus, "Analysis"));
  }
  const confBadge = renderConfidenceIndicator(confidence);
  if (confBadge) badges.append(confBadge);

  header.append(left, badges);
  return header;
}

export function renderAgentSummary({
  kicker = "Executive Summary",
  headline = "",
  body = "",
  kpis = [],
  verdict = null,
} = {}) {
  const hasContent = Boolean(headline || body || (Array.isArray(kpis) && kpis.length > 0) || verdict);
  if (!hasContent) return null;

  const box = el("div", "pc-exec-summary-card");
  const top = el("div", "pc-exec-summary-top");
  top.append(el("span", "pc-exec-summary-kicker", kicker));
  const vBadge = renderVerdictBadge(verdict);
  if (vBadge) top.append(vBadge);
  box.append(top);

  if (headline) box.append(el("p", "pc-exec-summary-headline", headline));
  if (body) box.append(el("p", "pc-exec-summary-body", body));

  if (Array.isArray(kpis) && kpis.length > 0) {
    const strip = el("div", "pc-exec-kpi-strip");
    for (const kpi of kpis) {
      if (!kpi || !kpi.label) continue;
      const item = el("div", "pc-exec-kpi");
      item.append(el("span", "pc-exec-kpi-label", kpi.label));
      item.append(el("span", "pc-exec-kpi-value", kpi.value ?? "Unavailable"));
      strip.append(item);
    }
    if (strip.childElementCount > 0) box.append(strip);
  }
  return box;
}

// ---------------------------------------------------------------------------
// 4. Collapsible Progressive Disclosure Accordion (<details> / <summary>)
// ---------------------------------------------------------------------------
export function renderAccordion(
  title,
  { count = null, open = false, badge = null, content = null } = {},
) {
  const details = el("details", "pc-accordion");
  if (open) details.open = true;

  const summary = el("summary", "pc-accordion-summary");
  const left = el("span", "pc-accordion-summary-left");
  left.append(el("span", "", title));
  if (count !== null && count !== undefined) {
    left.append(el("span", "pc-accordion-count", String(count)));
  }
  if (badge) left.append(badge);

  const chevron = el("span", "pc-accordion-chevron", "▾");
  safeSetAttr(chevron, "aria-hidden", "true");
  summary.append(left, chevron);
  details.append(summary);

  const body = el("div", "pc-accordion-body");
  if (content) {
    if (Array.isArray(content)) {
      for (const node of content) {
        if (node) body.append(node);
      }
    } else {
      body.append(content);
    }
  }
  details.append(body);
  return { details, body };
}

// ---------------------------------------------------------------------------
// 5. Canonical Evidence Catalog, Domain Citation Pills & Slide-Over Drawer
// ---------------------------------------------------------------------------
export function createEvidenceCatalog(evidenceSection) {
  const evidence = evidenceSection || {};
  const byCanonicalId = new Map();
  const originalToCanonical = new Map();
  const claimsById = new Map();

  const sources = Array.isArray(evidence.canonical_sources) ? evidence.canonical_sources : [];
  for (const src of sources) {
    if (!src || typeof src !== "object") continue;
    const cid = String(src.canonical_source_id || src.source_id || "").trim();
    if (!cid) continue;
    byCanonicalId.set(cid, src);
  }

  const mappings = evidence.original_source_id_mappings;
  if (mappings && typeof mappings === "object" && !Array.isArray(mappings)) {
    for (const [origId, cid] of Object.entries(mappings)) {
      if (typeof origId === "string" && typeof cid === "string" && byCanonicalId.has(cid)) {
        originalToCanonical.set(origId, cid);
        const colonIdx = origId.indexOf(":");
        if (colonIdx > 0) {
          const shortOrig = origId.slice(colonIdx + 1);
          if (shortOrig && !originalToCanonical.has(shortOrig)) {
            originalToCanonical.set(shortOrig, cid);
          }
        }
      }
    }
  } else if (Array.isArray(mappings)) {
    for (const mapping of mappings) {
      const origId = mapping?.original_source_id;
      const cid = mapping?.canonical_source_id;
      if (typeof origId === "string" && typeof cid === "string" && byCanonicalId.has(cid)) {
        originalToCanonical.set(origId, cid);
      }
    }
  }

  const claims = Array.isArray(evidence.canonical_claims) ? evidence.canonical_claims : [];
  for (const cl of claims) {
    if (cl && typeof cl.claim_id === "string" && cl.claim_id.trim()) {
      claimsById.set(cl.claim_id.trim(), cl);
    }
  }

  function resolveSourceRecord(rawId) {
    const id = String(rawId || "").trim();
    if (!id) return null;
    if (byCanonicalId.has(id)) return byCanonicalId.get(id);
    const mapped = originalToCanonical.get(id);
    if (mapped && byCanonicalId.has(mapped)) return byCanonicalId.get(mapped);
    return null;
  }

  return {
    byCanonicalId,
    originalToCanonical,
    claimsById,
    resolveSourceRecord,
  };
}

let _activeDrawerEscHandler = null;

export function closeEvidenceDrawer() {
  if (typeof document === "undefined") return;
  const existing = document.getElementById("pitchcheck-evidence-drawer-backdrop");
  if (existing && typeof existing.remove === "function") {
    existing.remove();
  }
  if (_activeDrawerEscHandler && typeof window !== "undefined") {
    window.removeEventListener("keydown", _activeDrawerEscHandler);
    _activeDrawerEscHandler = null;
  }
}

export function openEvidenceDrawer(
  sourceRecord,
  { requestedId = null, onJumpToEvidence = null } = {},
) {
  if (typeof document === "undefined" || !document.body) return;
  closeEvidenceDrawer();

  const src = sourceRecord && typeof sourceRecord === "object" ? sourceRecord : null;
  const canonicalId = String(src?.canonical_source_id || src?.source_id || requestedId || "").trim();
  const safeUrl = src?.url ? safeExternalUrl(src.url) : null;
  const domain = extractPublisherDomain(safeUrl) || src?.publisher || "Source Metadata";

  const backdrop = el("div", "pc-drawer-backdrop");
  backdrop.id = "pitchcheck-evidence-drawer-backdrop";
  safeSetAttr(backdrop, "role", "dialog");
  safeSetAttr(backdrop, "aria-modal", "true");
  safeSetAttr(backdrop, "aria-label", `Evidence source details for ${domain}`);

  const drawer = el("aside", "pc-drawer");

  // Header
  const header = el("div", "pc-drawer-header");
  const headText = el("div");
  headText.append(el("span", "pc-drawer-domain-kicker", domain));
  headText.append(
    el("h3", "pc-drawer-title", src?.title || "Source title unavailable in saved evidence"),
  );
  const closeBtn = el("button", "pc-drawer-close", "×");
  closeBtn.type = "button";
  safeSetAttr(closeBtn, "aria-label", "Close evidence drawer");
  safeAddListener(closeBtn, "click", closeEvidenceDrawer);
  header.append(headText, closeBtn);
  drawer.append(header);

  // Body
  const body = el("div", "pc-drawer-body");

  // Badges: reliability & verification status (only when genuinely provided)
  const badges = el("div", "tp-badge-row");
  if (src?.reliability) {
    badges.append(createBadge(`Reliability: ${formatLabel(src.reliability)}`, "model"));
  }
  if (src?.verification_status) {
    badges.append(renderStatusBadge(src.verification_status, "Verification"));
  }
  if (src?.evidence_classification) {
    badges.append(createBadge(formatLabel(src.evidence_classification), "neutral"));
  }
  if (badges.childElementCount > 0) body.append(badges);

  // Extracted snippet
  const snippet =
    src?.snippet ||
    src?.excerpt ||
    src?.text ||
    src?.content_snippet ||
    (Array.isArray(src?.origins) && src.origins[0]?.excerpt) ||
    "";
  const snipSection = el("div");
  snipSection.append(el("p", "orchestration-field-label", "Extracted Evidence Snippet"));
  if (snippet) {
    snipSection.append(el("blockquote", "pc-drawer-snippet", snippet));
  } else {
    snipSection.append(
      el("p", "empty-note", "No extracted snippet was stored for this source record."),
    );
  }
  body.append(snipSection);

  // Canonical URL (strictly validated)
  const urlSection = el("div");
  urlSection.append(el("p", "orchestration-field-label", "Canonical Source URL"));
  if (safeUrl) {
    urlSection.append(createExternalLink(safeUrl, safeUrl, "source-url"));
  } else {
    urlSection.append(
      el("p", "empty-note", "Verified external URL is unavailable for this source."),
    );
  }
  body.append(urlSection);

  // Secondary metadata (canonical ID, publisher, contributing agents)
  const metaBox = el("div", "pc-drawer-meta-box");
  if (canonicalId) {
    metaBox.append(el("span", "", `Canonical Source ID: ${canonicalId}`));
  }
  if (src?.publisher) {
    metaBox.append(el("span", "", `Publisher: ${src.publisher}`));
  }
  if (Array.isArray(src?.contributing_agents) && src.contributing_agents.length > 0) {
    metaBox.append(
      el(
        "span",
        "",
        `Contributing Agents: ${src.contributing_agents.map(formatLabel).join(", ")}`,
      ),
    );
  }
  if (!src) {
    metaBox.append(
      el(
        "span",
        "",
        "Full canonical source metadata was unavailable in this evaluation response.",
      ),
    );
  }
  body.append(metaBox);
  drawer.append(body);

  // Footer
  const footer = el("div", "pc-drawer-footer");
  if (safeUrl) {
    footer.append(createExternalLink(safeUrl, "Open Original Source ↗", "ghost-button"));
  }
  if (canonicalId && typeof onJumpToEvidence === "function") {
    const jumpBtn = el("button", "ghost-button", "View in Evidence Library");
    jumpBtn.type = "button";
    safeAddListener(jumpBtn, "click", () => {
      closeEvidenceDrawer();
      onJumpToEvidence();
      const target = document.getElementById(`eval-source-${encodeURIComponent(canonicalId)}`);
      if (target && typeof target.scrollIntoView === "function") {
        target.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    });
    footer.append(jumpBtn);
  }
  drawer.append(footer);
  backdrop.append(drawer);

  safeAddListener(backdrop, "click", (evt) => {
    if (evt.target === backdrop) closeEvidenceDrawer();
  });

  if (typeof window !== "undefined") {
    _activeDrawerEscHandler = (evt) => {
      if (evt.key === "Escape") closeEvidenceDrawer();
    };
    window.addEventListener("keydown", _activeDrawerEscHandler);
  }

  document.body.append(backdrop);
  if (typeof closeBtn.focus === "function") closeBtn.focus();
}

export function renderEvidencePill(
  rawId,
  { sourceRecord = null, label = null, onJumpToEvidence = null } = {},
) {
  const id = String(rawId || "").trim();
  const domain = extractPublisherDomain(sourceRecord?.url);
  const display = label || domain || sourceRecord?.publisher || id || "Source";

  const btn = el("button", "pc-citation-pill");
  btn.type = "button";
  btn.title = sourceRecord?.title
    ? `${display} — ${sourceRecord.title}`
    : `Inspect evidence source ${id}`;
  safeSetAttr(btn, "data-source-id", id);
  btn.append(el("span", "pc-citation-pill-domain", display));
  safeAddListener(btn, "click", (evt) => {
    evt.preventDefault();
    openEvidenceDrawer(sourceRecord, { requestedId: id, onJumpToEvidence });
  });
  return btn;
}

// ---------------------------------------------------------------------------
// 6. TAM / SAM / SOM Market Sizing Chart (Zero-Fabrication Data Integrity)
// ---------------------------------------------------------------------------
export function renderMarketChart({ tam, sam, som, currency = "USD" } = {}) {
  const tiers = [
    { key: "tam", label: "TAM", estimate: tam },
    { key: "sam", label: "SAM", estimate: sam },
    { key: "som", label: "SOM", estimate: som },
  ];

  const resolved = tiers.map((t) => {
    const formatted = formatMarketSizeValue(t.estimate, currency);
    const baseVal = toBaseMonetaryValue(t.estimate);
    const hasValue = Boolean(formatted && baseVal !== null && baseVal > 0);
    return { ...t, formatted, baseVal: hasValue ? baseVal : null, hasValue };
  });

  const maxBase = Math.max(0, ...resolved.map((r) => r.baseVal || 0));
  const box = el("div", "pc-market-viz");

  const header = el("div", "pc-market-viz-header");
  header.append(el("h4", "pc-market-viz-title", "TAM / SAM / SOM Market Sizing Overview"));
  const metaRow = el("div", "tp-badge-row");
  if (currency) metaRow.append(createBadge(`Currency: ${currency}`, "neutral"));
  if (tam?.geography) metaRow.append(createBadge(`Scope: ${tam.geography}`, "neutral"));
  if (tam?.year) metaRow.append(createBadge(`Year: ${tam.year}`, "neutral"));
  header.append(metaRow);
  box.append(header);

  if (maxBase <= 0) {
    box.append(
      el(
        "p",
        "empty-note",
        "Insufficient verified quantitative market-sizing data to render a proportional TAM/SAM/SOM chart. Unavailable tiers are never fabricated or shown as zero.",
      ),
    );
    return box;
  }

  const bars = el("div", "pc-market-bars");
  for (const row of resolved) {
    const line = el("div", "pc-market-bar-row");
    line.append(el("span", "pc-market-bar-tier", row.label));

    const track = el("div", "pc-market-bar-track");
    if (row.hasValue) {
      const pct = Math.max(6, Math.min(100, Math.round((row.baseVal / maxBase) * 100)));
      const fill = el("div", `pc-market-bar-fill pc-market-bar-fill--${row.key}`);
      fill.style.width = `${pct}%`;
      const methodNote = row.estimate?.method
        ? METHOD_LABELS[row.estimate.method] || formatLabel(row.estimate.method)
        : "";
      fill.title = `${row.label}: ${row.formatted}${methodNote ? ` (${methodNote})` : ""}`;
      track.append(fill);
    } else {
      track.append(el("span", "pc-market-bar-unavailable", "Unavailable — insufficient verified evidence"));
    }
    line.append(track);
    line.append(
      el("span", "pc-market-bar-val", row.hasValue ? row.formatted : "Unavailable"),
    );
    bars.append(line);
  }
  box.append(bars);
  return box;
}

// ---------------------------------------------------------------------------
// 7. Risk Priority Matrix (3x3 Impact x Likelihood — Actual Coordinates Only)
// ---------------------------------------------------------------------------
function mapAxisBucket(raw) {
  const key = String(raw || "").trim().toLowerCase().replace(/\s+/g, "_");
  if (["critical", "very_high", "high", "very_likely", "likely"].includes(key)) return 2;
  if (["medium", "moderate", "possible"].includes(key)) return 1;
  if (["low", "very_low", "unlikely", "rare"].includes(key)) return 0;
  return null;
}

export function renderRiskMatrix(allRisks = []) {
  const risks = Array.isArray(allRisks) ? allRisks.filter((r) => r && typeof r === "object") : [];
  const plotted = [];
  const unplotted = [];

  for (const r of risks) {
    const imp = mapAxisBucket(r.impact || r.severity);
    const lik = mapAxisBucket(r.likelihood);
    if (imp !== null && lik !== null) {
      plotted.push({ risk: r, imp, lik });
    } else {
      unplotted.push(r);
    }
  }

  if (plotted.length === 0) return null;

  const wrap = el("div", "pc-risk-matrix-wrap");
  const head = el("div", "pc-market-viz-header");
  head.append(el("h4", "pc-market-viz-title", "Risk Priority Matrix (Impact vs. Likelihood)"));
  head.append(
    createBadge(
      `${plotted.length} plotted${unplotted.length ? ` · ${unplotted.length} without full coordinates` : ""}`,
      "neutral",
    ),
  );
  wrap.append(head);

  const layout = el("div", "pc-risk-matrix-layout");
  layout.append(el("div", "pc-risk-axis-y", "Impact"));

  const grid = el("div", "pc-risk-matrix-grid");
  const yLabels = [
    { label: "High", val: 2 },
    { label: "Medium", val: 1 },
    { label: "Low", val: 0 },
  ];
  const xLabels = [
    { label: "Unlikely", val: 0 },
    { label: "Possible", val: 1 },
    { label: "Likely", val: 2 },
  ];

  for (const y of yLabels) {
    grid.append(el("div", "pc-risk-axis-label", y.label));
    for (const x of xLabels) {
      const score = y.val + x.val;
      const tone = score >= 3 ? "high" : score >= 2 ? "med" : "low";
      const cell = el("div", `pc-risk-cell pc-risk-cell--${tone}`);
      const matches = plotted.filter((item) => item.imp === y.val && item.lik === x.val);
      for (const m of matches) {
        const title = m.risk.title || m.risk.risk_id || "Risk";
        const chip = el("span", "pc-risk-chip", title);
        chip.title = `${title} (Impact: ${formatLabel(m.risk.impact || m.risk.severity)}, Likelihood: ${formatLabel(m.risk.likelihood)})`;
        cell.append(chip);
      }
      grid.append(cell);
    }
  }

  // Bottom X-axis labels
  grid.append(el("div", "pc-risk-axis-label", ""));
  for (const x of xLabels) {
    grid.append(el("div", "pc-risk-axis-label", x.label));
  }

  layout.append(grid);
  wrap.append(layout);
  return wrap;
}
