/**
 * PitchCheck.ai — Executive Report Preview & PDF Export Experience (Frontend Only).
 *
 * Renders strictly the structured JSON returned by
 * `POST /api/v1/evaluations/{evaluation_id}/report/generate`, with founder-facing
 * product copy, publisher-domain citation pills, full-width preview sheet,
 * explicit error/retry states, and clean A4/Letter browser PDF export.
 */

import { API_BASE, API_CONFIGURATION_ERROR } from "./config.js";
import { ApiError, NetworkError, RequestTimeoutError, extractApiError } from "./api.js";
import {
  clearChildren,
  createExternalLink,
  el,
  formatTimestamp,
  safeAddListener,
  safeExternalUrl,
  safeSetAttr,
} from "./dom.js";
import {
  extractPublisherDomain,
  openEvidenceDrawer,
  renderStatusBadge,
  renderVerdictBadge,
} from "./ui_components.js";

const PRINT_ROOT_ID = "pitchcheck-print-root";
const MODAL_BACKDROP_ID = "pitchcheck-executive-report-modal";
const REPORT_GEN_TIMEOUT_MS = 45_000;

let _activeModalEscHandler = null;

function cleanDisplayText(raw, maxLen = 0) {
  if (raw === null || raw === undefined) return "";
  let text = String(raw).replace(/\s+/g, " ").trim();
  if (maxLen > 0 && text.length > maxLen) {
    text = `${text.slice(0, maxLen - 1).trimEnd()}…`;
  }
  return text;
}

/**
 * Request the structured Executive Report JSON on demand.
 */
export async function requestExecutiveReport(
  evaluationId,
  { advisorSession = null, signal = null } = {},
) {
  if (!API_BASE) {
    throw new ApiError(
      API_CONFIGURATION_ERROR || "Backend URL is not configured.",
      { status: 0, code: "api_not_configured" },
    );
  }
  const encoded = encodeURIComponent(String(evaluationId || "").trim());
  if (!encoded) {
    throw new ApiError("Missing evaluation ID for Executive Report generation.", {
      status: 400,
      code: "missing_evaluation_id",
    });
  }

  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort("timeout"), REPORT_GEN_TIMEOUT_MS);
  const onAbort = () => controller.abort("cancelled");
  if (signal) {
    if (signal.aborted) {
      window.clearTimeout(timeoutId);
      throw new DOMException("Report request cancelled.", "AbortError");
    }
    signal.addEventListener("abort", onAbort, { once: true });
  }

  try {
    const body = advisorSession ? { advisor_session: advisorSession } : {};
    const res = await fetch(`${API_BASE}/api/v1/evaluations/${encoded}/report/generate`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    const parsed = await res.json().catch(() => null);
    if (!res.ok) throw extractApiError(parsed, res.status);
    if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.sections)) {
      throw new ApiError("Received an incomplete executive report response.", {
        status: res.status,
        code: "invalid_report_response",
      });
    }
    return parsed;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err?.name === "AbortError" || controller.signal.aborted) {
      if (controller.signal.reason === "timeout") {
        throw new RequestTimeoutError("Executive report generation timed out. Please retry.");
      }
      throw new DOMException("Report request cancelled.", "AbortError");
    }
    throw new NetworkError("Unable to reach the Executive Report service. Please retry.");
  } finally {
    window.clearTimeout(timeoutId);
    if (signal) signal.removeEventListener("abort", onAbort);
  }
}

function pdfSection(numberLabel, title) {
  const sec = el("section", "pc-pdf-section");
  const head = el("div", "pc-pdf-sec-head");
  head.append(el("span", "pc-pdf-sec-num", numberLabel), el("h2", "pc-pdf-sec-title", title));
  sec.append(head);
  return sec;
}

function pdfKV(label, value) {
  const box = el("div", "pc-pdf-kv");
  box.append(el("span", "pc-pdf-kv-label", label));
  box.append(el("span", "pc-pdf-kv-val", cleanDisplayText(value) || "Not specified"));
  return box;
}

function pdfBulletList(items) {
  const cleaned = (Array.isArray(items) ? items : [])
    .map((item) => cleanDisplayText(item))
    .filter(Boolean);
  if (cleaned.length === 0) return null;
  const ul = el("ul", "pc-pdf-list");
  for (const text of cleaned) ul.append(el("li", "", text));
  return ul;
}

function buildSourceMap(evidenceSources) {
  const map = new Map();
  for (const src of Array.isArray(evidenceSources) ? evidenceSources : []) {
    if (src && typeof src === "object" && typeof src.source_id === "string" && src.source_id.trim()) {
      map.set(src.source_id.trim(), src);
    }
  }
  return map;
}

function resolveSectionSources(section, sourceMap) {
  const ids = Array.isArray(section?.supporting_source_ids) ? section.supporting_source_ids : [];
  const seen = new Set();
  const out = [];
  for (const rawId of ids) {
    const id = typeof rawId === "string" ? rawId.trim() : "";
    if (!id || seen.has(id)) continue;
    const rec = sourceMap.get(id);
    if (!rec) continue;
    seen.add(id);
    out.push(rec);
  }
  return out;
}

function formatSectionOrdinal(sec, idx) {
  const parsed = Number.parseInt(String(sec?.number || ""), 10);
  return Number.isFinite(parsed) && parsed > 0 ? String(parsed) : String(idx + 1);
}

/**
 * Build the print-ready DOM tree strictly from the Executive Report JSON.
 */
export function buildPrintableExecutiveReportNode(reportResponse, advisorSnapshot = null) {
  const root = el("div", "pc-pdf-doc");
  root.id = PRINT_ROOT_ID;

  const sourceMap = buildSourceMap(reportResponse.evidence_sources);

  // Cover Header
  const cover = el("header", "pc-pdf-cover");
  const brandRow = el("div", "pc-pdf-brand-row");
  brandRow.append(el("span", "pc-pdf-brand", "PitchCheck.ai · Executive Report"));
  if (reportResponse.verdict) {
    const vb = renderVerdictBadge(reportResponse.verdict);
    if (vb) brandRow.append(vb);
  } else {
    brandRow.append(
      renderStatusBadge(
        reportResponse.report_status === "fallback" ? "partial" : "succeeded",
        reportResponse.report_status === "fallback"
          ? "Generated from saved evaluation"
          : "Ready",
      ),
    );
  }
  cover.append(brandRow);
  cover.append(
    el("h1", "pc-pdf-title", cleanDisplayText(reportResponse.title, 200) || "Executive Report"),
  );
  if (reportResponse.subtitle) {
    cover.append(el("p", "pc-pdf-body", cleanDisplayText(reportResponse.subtitle, 300)));
  }

  const coverMeta = el("div", "pc-pdf-cover-meta");
  coverMeta.append(
    pdfKV("Generated", formatTimestamp(reportResponse.generated_at)),
    pdfKV(
      "Report Status",
      reportResponse.report_status === "fallback"
        ? "Generated using deterministic summary from saved evaluation"
        : "Ready",
    ),
  );
  cover.append(coverMeta);
  root.append(cover);

  // Executive Summary
  const execSec = pdfSection("Summary", "Executive Summary");
  const execCard = el("div", "pc-pdf-card");
  execCard.append(el("p", "pc-pdf-body", cleanDisplayText(reportResponse.executive_summary)));
  execSec.append(execCard);
  root.append(execSec);

  // 9 Ordered Sections
  const sections = Array.isArray(reportResponse.sections) ? reportResponse.sections : [];
  sections.forEach((sec, idx) => {
    if (!sec || typeof sec !== "object") return;
    const node = pdfSection(formatSectionOrdinal(sec, idx), sec.title || "Section");

    if (Array.isArray(sec.metrics) && sec.metrics.length > 0) {
      const mGrid = el("div", sec.metrics.length >= 3 ? "pc-pdf-grid-3" : "pc-pdf-grid-2");
      for (const m of sec.metrics) {
        if (m && m.label) mGrid.append(pdfKV(m.label, m.value));
      }
      node.append(mGrid);
    }

    const bodyCard = el("div", "pc-pdf-card");
    if (sec.summary) bodyCard.append(el("p", "pc-pdf-body", cleanDisplayText(sec.summary)));
    const bulletsNode = pdfBulletList(sec.bullets);
    if (bulletsNode) bodyCard.append(bulletsNode);

    const secSources = resolveSectionSources(sec, sourceMap);
    if (secSources.length > 0) {
      const citeLine = el(
        "p",
        "pc-pdf-muted",
        `Sources: ${secSources.map((s) => s.domain || extractPublisherDomain(s.url) || s.title).join(" · ")}`,
      );
      bodyCard.append(citeLine);
    }
    node.append(bodyCard);

    if (
      sec.key === "advisor_verdict_plan" &&
      Array.isArray(advisorSnapshot?.history) &&
      advisorSnapshot.history.length > 0
    ) {
      const qaCard = el("div", "pc-pdf-card");
      qaCard.append(el("h3", "pc-pdf-card-title", "Advisor Q&A Transcript"));
      for (const turn of advisorSnapshot.history) {
        const line = el("div", "pc-pdf-qa-turn");
        line.append(
          el("strong", "", turn.role === "user" ? "Founder: " : "AI Advisor: "),
          el("span", "", cleanDisplayText(turn.text)),
        );
        qaCard.append(line);
      }
      node.append(qaCard);
    }

    root.append(node);
  });

  // Appendix — Verified Source Links Only
  const appSec = pdfSection("Sources", "Appendix — Verified Source Links");
  const seenUrls = new Set();
  const links = [];
  for (const src of Array.isArray(reportResponse.evidence_sources) ? reportResponse.evidence_sources : []) {
    const safeUrl = safeExternalUrl(src?.url);
    if (!safeUrl) continue;
    const key = safeUrl.replace(/\/+$/, "").toLowerCase();
    if (seenUrls.has(key)) continue;
    seenUrls.add(key);
    links.push({ title: cleanDisplayText(src.title || src.domain, 140) || safeUrl, url: safeUrl });
  }
  if (links.length === 0) {
    appSec.append(el("p", "pc-pdf-muted", "No external source links were recorded for this evaluation."));
  } else {
    const ol = el("ol", "pc-pdf-links-list");
    for (const item of links) {
      const li = el("li", "pc-pdf-link-item");
      li.append(el("span", "pc-pdf-link-title", `${item.title} — `));
      li.append(createExternalLink(item.url, item.url, "pc-pdf-link-url"));
      ol.append(li);
    }
    appSec.append(ol);
  }
  root.append(appSec);

  return root;
}

function mountAndPrintNode(printNode) {
  if (typeof document === "undefined" || !document.body || !printNode) return;
  const existing = document.getElementById(PRINT_ROOT_ID);
  if (existing && typeof existing.remove === "function") existing.remove();
  document.body.append(printNode);

  const cleanup = () => {
    const node = document.getElementById(PRINT_ROOT_ID);
    if (node && typeof node.remove === "function") node.remove();
    if (typeof window !== "undefined") {
      window.removeEventListener("afterprint", cleanup);
    }
  };

  if (typeof window !== "undefined") {
    window.addEventListener("afterprint", cleanup, { once: true });
    window.setTimeout(() => {
      if (typeof window.print === "function") {
        window.print();
      }
    }, 60);
  }
}

/**
 * Render the structured Executive Report cards into any container (preview modal or tab).
 */
function renderExecutiveReportBody(container, reportResponse, { onJumpToEvidence = null } = {}) {
  clearChildren(container);
  if (!reportResponse) return;

  const sourceMap = buildSourceMap(reportResponse.evidence_sources);

  // Header Card
  const headerCard = el("div", "pc-exec-summary-card pc-report-header-card");
  const topRow = el("div", "pc-exec-summary-top");
  topRow.append(
    el("span", "pc-exec-summary-kicker", `Generated ${formatTimestamp(reportResponse.generated_at)}`),
  );

  const badgeRow = el("div", "tp-badge-row");
  if (reportResponse.verdict) {
    const vb = renderVerdictBadge(reportResponse.verdict);
    if (vb) badgeRow.append(vb);
  }
  if (reportResponse.report_status === "fallback") {
    badgeRow.append(
      renderStatusBadge("partial", "Generated using deterministic summary from saved evaluation"),
    );
  } else {
    badgeRow.append(renderStatusBadge("succeeded", "Ready"));
  }
  topRow.append(badgeRow);
  headerCard.append(topRow);
  headerCard.append(el("h3", "pc-report-doc-title", reportResponse.title || "Executive Report"));
  if (reportResponse.subtitle) {
    headerCard.append(el("p", "pc-exec-summary-body", reportResponse.subtitle));
  }
  container.append(headerCard);

  // Executive Summary Block
  const summaryBlock = el("div", "pc-report-summary-block");
  summaryBlock.append(el("span", "pc-meta-tile-label", "Executive Summary"));
  summaryBlock.append(el("p", "pc-report-summary-text", reportResponse.executive_summary || ""));
  container.append(summaryBlock);

  // 9 Clean Section Cards (numbered 1–9)
  const grid = el("div", "pc-report-sections-grid");
  const sections = Array.isArray(reportResponse.sections) ? reportResponse.sections : [];
  sections.forEach((sec, idx) => {
    if (!sec || typeof sec !== "object") return;
    const sCard = el("article", "tp-subcard pc-report-sec-card");

    const sHead = el("div", "pc-report-sec-head");
    sHead.append(el("span", "pc-report-sec-badge", formatSectionOrdinal(sec, idx)));
    sHead.append(el("h4", "pc-report-sec-title", sec.title || "Section"));
    sCard.append(sHead);

    if (Array.isArray(sec.metrics) && sec.metrics.length > 0) {
      const mStrip = el("div", "pc-exec-kpi-strip");
      for (const m of sec.metrics) {
        if (!m || !m.label) continue;
        const item = el("div", "pc-exec-kpi");
        item.append(el("span", "pc-exec-kpi-label", m.label), el("span", "pc-exec-kpi-value", m.value));
        mStrip.append(item);
      }
      sCard.append(mStrip);
    }

    if (sec.summary) {
      sCard.append(el("p", "swot-finding-detail", sec.summary));
    }

    const bullets = pdfBulletList(sec.bullets);
    if (bullets) {
      bullets.className = "pc-soft-list";
      sCard.append(bullets);
    }

    const secSources = resolveSectionSources(sec, sourceMap);
    if (secSources.length > 0) {
      const row = el("div", "agent3-citation-chips");
      for (const src of secSources) {
        const domain = src.domain || extractPublisherDomain(src.url) || src.title;
        const pill = el("button", "pc-citation-pill");
        pill.type = "button";
        safeSetAttr(pill, "data-source-id", src.source_id);
        pill.title = src.title ? `${domain} — ${src.title}` : domain;
        pill.append(el("span", "pc-citation-pill-domain", domain));
        safeAddListener(pill, "click", () => {
          openEvidenceDrawer(src, { requestedId: src.source_id, onJumpToEvidence });
        });
        row.append(pill);
      }
      sCard.append(row);
    }

    grid.append(sCard);
  });
  container.append(grid);
}

export function closeExecutiveReportModal() {
  if (typeof document === "undefined") return;
  const existing = document.getElementById(MODAL_BACKDROP_ID);
  if (existing && typeof existing.remove === "function") existing.remove();
  if (_activeModalEscHandler && typeof window !== "undefined") {
    window.removeEventListener("keydown", _activeModalEscHandler);
    _activeModalEscHandler = null;
  }
}

/**
 * Open the Executive Report Preview Sheet/Modal, request the report JSON on demand,
 * and provide Download / Print PDF, Regenerate, Retry, and Close actions.
 */
export async function openExecutiveReportModal(
  response,
  {
    getAdvisorSnapshot = null,
    onJumpToEvidence = null,
    onLoadingChange = null,
    cachedReport = null,
    onReportGenerated = null,
  } = {},
) {
  if (typeof document === "undefined" || !document.body || !response) return null;
  closeExecutiveReportModal();

  const backdrop = el("div", "pc-report-modal-backdrop");
  backdrop.id = MODAL_BACKDROP_ID;
  safeSetAttr(backdrop, "role", "dialog");
  safeSetAttr(backdrop, "aria-modal", "true");
  safeSetAttr(backdrop, "aria-label", "Executive Report");

  const sheet = el("div", "pc-report-modal-sheet");

  // Sticky Modal Actions Header
  const bar = el("div", "pc-report-modal-bar");
  const titleGroup = el("div", "pc-report-modal-title-group");
  titleGroup.append(el("h2", "pc-report-modal-title", "Executive Report"));

  const actions = el("div", "pc-report-modal-actions");
  const downloadBtn = el("button", "primary-button pc-report-action-btn", "Download / Print PDF");
  downloadBtn.type = "button";
  downloadBtn.disabled = true;

  const regenBtn = el("button", "ghost-button pc-report-action-btn", "Regenerate");
  regenBtn.type = "button";
  regenBtn.disabled = true;

  const closeBtn = el("button", "pc-drawer-close", "×");
  closeBtn.type = "button";
  safeSetAttr(closeBtn, "aria-label", "Close Executive Report");
  safeAddListener(closeBtn, "click", closeExecutiveReportModal);

  actions.append(downloadBtn, regenBtn, closeBtn);
  bar.append(titleGroup, actions);
  sheet.append(bar);

  const body = el("div", "pc-report-modal-body");
  sheet.append(body);
  backdrop.append(sheet);
  document.body.append(backdrop);

  safeAddListener(backdrop, "click", (evt) => {
    if (evt.target === backdrop) closeExecutiveReportModal();
  });

  if (typeof window !== "undefined") {
    _activeModalEscHandler = (evt) => {
      if (evt.key === "Escape") closeExecutiveReportModal();
    };
    window.addEventListener("keydown", _activeModalEscHandler);
  }

  let currentReport = cachedReport || null;

  function renderLoading() {
    clearChildren(body);
    const wrap = el("div", "pc-report-loading-state");
    const spinner = el("span", "pc-spinner");
    safeSetAttr(spinner, "aria-hidden", "true");
    wrap.append(spinner, el("p", "pc-report-loading-text", "Preparing your executive report…"));
    body.append(wrap);
  }

  function renderError(message) {
    clearChildren(body);
    const errBox = el("div", "tp-callout tp-callout-danger pc-report-error-box");
    safeSetAttr(errBox, "role", "alert");
    errBox.append(el("strong", "", "Could not generate the executive report."));
    if (message) errBox.append(el("p", "", message));
    const retryBtn = el("button", "ghost-button ghost-button-accent", "Retry");
    retryBtn.type = "button";
    safeAddListener(retryBtn, "click", () => fetchAndRender());
    errBox.append(retryBtn);
    body.append(errBox);
  }

  async function fetchAndRender() {
    const evaluationId = response?.metadata?.evaluation_id || response?.metadata?.run_id || "";
    const snap = typeof getAdvisorSnapshot === "function" ? getAdvisorSnapshot() : null;
    downloadBtn.disabled = true;
    regenBtn.disabled = true;
    renderLoading();
    if (typeof onLoadingChange === "function") onLoadingChange(true);

    try {
      const report = await requestExecutiveReport(evaluationId, {
        advisorSession: snap?.sessionData || null,
      });
      currentReport = report;
      if (typeof onReportGenerated === "function") onReportGenerated(report);
      renderExecutiveReportBody(body, report, {
        onJumpToEvidence: () => {
          closeExecutiveReportModal();
          if (typeof onJumpToEvidence === "function") onJumpToEvidence();
        },
      });
      downloadBtn.disabled = false;
      regenBtn.disabled = false;
      return report;
    } catch (err) {
      renderError(err?.message || "Please try again in a moment.");
      regenBtn.disabled = false;
      return null;
    } finally {
      if (typeof onLoadingChange === "function") onLoadingChange(false);
    }
  }

  safeAddListener(downloadBtn, "click", () => {
    if (!currentReport) return;
    const snap = typeof getAdvisorSnapshot === "function" ? getAdvisorSnapshot() : null;
    mountAndPrintNode(buildPrintableExecutiveReportNode(currentReport, snap));
  });
  safeAddListener(regenBtn, "click", () => fetchAndRender());

  if (currentReport) {
    renderExecutiveReportBody(body, currentReport, {
      onJumpToEvidence: () => {
        closeExecutiveReportModal();
        if (typeof onJumpToEvidence === "function") onJumpToEvidence();
      },
    });
    downloadBtn.disabled = false;
    regenBtn.disabled = false;
    return currentReport;
  }

  return fetchAndRender();
}

/**
 * Render the "Executive Report" tab with clean founder-facing copy.
 */
export function renderExportReportSection(
  response,
  { getAdvisorSnapshot = null, onJumpToEvidence = null } = {},
) {
  const card = el("section", "report-section-card");
  card.id = "export-report";

  const header = el("div", "pc-agent-header");
  const left = el("div", "pc-agent-header-left");
  const titleWrap = el("div", "report-section-title-wrap");
  titleWrap.append(el("span", "pc-agent-meta-kicker", "EXECUTIVE REPORT & EXPORT"));
  titleWrap.append(el("h3", "report-section-title", "Executive Report"));
  titleWrap.append(
    el(
      "p",
      "tp-section-lead",
      "Compile your saved evaluation and Advisor recommendations into a clean, investor-ready executive brief with verified source links.",
    ),
  );
  left.append(titleWrap);
  header.append(left);
  card.append(header);

  const errorBox = el("div", "tp-callout tp-callout-danger");
  safeSetAttr(errorBox, "role", "alert");
  errorBox.hidden = true;
  const errorTitle = el("strong", "", "Could not generate the executive report.");
  const errorDetail = el("p", "", "");
  const retryBtn = el("button", "ghost-button ghost-button-accent", "Retry");
  retryBtn.type = "button";
  errorBox.append(errorTitle, errorDetail, retryBtn);
  card.append(errorBox);

  const actionRow = el("div", "pc-export-cta-box");
  const copy = el("div");
  copy.append(el("h4", "pc-export-cta-title", "Prepare your Executive Report"));
  copy.append(
    el(
      "p",
      "pc-export-cta-desc",
      "Synthesizes your saved evaluation into a clean 9-section brief ready to preview or download as a formatted PDF.",
    ),
  );
  const btnGroup = el("div", "tp-badge-row");
  const generateBtn = el("button", "primary-button", "Executive Report");
  generateBtn.type = "button";
  safeSetAttr(generateBtn, "data-action", "export-pdf-report");

  const printBtn = el("button", "ghost-button", "Download / Print PDF");
  printBtn.type = "button";
  printBtn.hidden = true;

  btnGroup.append(generateBtn, printBtn);
  actionRow.append(copy, btnGroup);
  card.append(actionRow);

  const previewHost = el("div", "tp-subsection");
  card.append(previewHost);

  let latestReport = null;

  function showError(msg) {
    errorDetail.textContent = msg || "";
    errorBox.hidden = !msg;
  }

  async function generateInline() {
    const evaluationId = response?.metadata?.evaluation_id || response?.metadata?.run_id || "";
    const snap = typeof getAdvisorSnapshot === "function" ? getAdvisorSnapshot() : null;
    showError("");
    generateBtn.disabled = true;
    retryBtn.disabled = true;
    generateBtn.textContent = "Preparing your executive report…";

    try {
      const report = await requestExecutiveReport(evaluationId, {
        advisorSession: snap?.sessionData || null,
      });
      latestReport = report;
      renderExecutiveReportBody(previewHost, report, { onJumpToEvidence });
      printBtn.hidden = false;
      generateBtn.textContent = "Regenerate";
    } catch (err) {
      showError(err?.message || "Please try again in a moment.");
      generateBtn.textContent = latestReport ? "Regenerate" : "Executive Report";
    } finally {
      generateBtn.disabled = false;
      retryBtn.disabled = false;
    }
  }

  safeAddListener(generateBtn, "click", () => generateInline());
  safeAddListener(retryBtn, "click", () => generateInline());
  safeAddListener(printBtn, "click", () => {
    if (!latestReport) return;
    const snap = typeof getAdvisorSnapshot === "function" ? getAdvisorSnapshot() : null;
    mountAndPrintNode(buildPrintableExecutiveReportNode(latestReport, snap));
  });

  return {
    card,
    refresh: () => {},
    getLatestReport: () => latestReport,
    setLatestReport: (report) => {
      latestReport = report;
      if (report) {
        showError("");
        renderExecutiveReportBody(previewHost, report, { onJumpToEvidence });
        printBtn.hidden = false;
        generateBtn.textContent = "Regenerate";
      }
    },
  };
}
