/**
 * PitchCheck.ai — Print-Ready PDF Report Generator (Frontend Only).
 *
 * Builds a clean, A4/Letter portrait print layout containing all 9 sections
 * directly from the in-memory evaluation response and active AI Advisor state.
 * Uses 100% safe DOM construction (no innerHTML, no popup blockers, no backend calls).
 */

import { METHOD_LABELS } from "./config.js";
import {
  clearChildren,
  createExternalLink,
  el,
  formatLabel,
  formatMarketSizeValue,
  formatTimestamp,
  safeAddListener,
  safeExternalUrl,
  safeSetAttr,
  statusDisplayLabel,
} from "./dom.js";
import {
  extractPublisherDomain,
  renderAgentHeader,
  renderStatusBadge,
  renderVerdictBadge,
} from "./ui_components.js";

const PRINT_ROOT_ID = "pitchcheck-print-root";

function cleanText(raw, maxLen = 0) {
  if (raw === null || raw === undefined) return "";
  let text = String(raw)
    .replace(/^\s*\[[a-z0-9_ -]+\]\s*/i, "")
    .replace(/\s*\((?:ev|src|csrc|esrc|clm)_[a-zA-Z0-9_-]+\)\s*/gi, " ")
    .replace(/^\s*#{1,6}\s+/gm, "")
    .replace(/\|?[-:]{3,}\|?/g, " ")
    .replace(/\|+/g, " · ")
    .replace(/[*_`~]+/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (maxLen > 0 && text.length > maxLen) {
    text = `${text.slice(0, maxLen - 1).trimEnd()}…`;
  }
  return text;
}

/**
 * Collect strictly clean, deduplicated HTTP(S) source links across the
 * evaluation Evidence Library and active AI Advisor session (no raw hashes).
 */
export function collectDeduplicatedSourceLinks(response, advisorSnapshot = null) {
  const seenUrls = new Set();
  const links = [];

  function pushSource(rawUrl, rawTitle = "") {
    const safeUrl = safeExternalUrl(rawUrl);
    if (!safeUrl) return;
    const normKey = safeUrl.replace(/\/+$/, "").toLowerCase();
    if (seenUrls.has(normKey)) return;
    seenUrls.add(normKey);
    const domain = extractPublisherDomain(safeUrl) || safeUrl;
    const title = cleanText(rawTitle, 140) || domain;
    links.push({ title, url: safeUrl, domain });
  }

  const canonical = response?.evidence_and_confidence?.canonical_sources;
  if (Array.isArray(canonical)) {
    for (const src of canonical) {
      if (src && typeof src === "object") pushSource(src.url, src.title || src.publisher);
    }
  }

  const sessionSources = advisorSnapshot?.sessionData?.evidence_sources;
  if (Array.isArray(sessionSources)) {
    for (const src of sessionSources) {
      if (src && typeof src === "object") pushSource(src.url, src.title || src.publisher);
    }
  }

  const history = advisorSnapshot?.history;
  if (Array.isArray(history)) {
    for (const msg of history) {
      if (Array.isArray(msg?.evidence_sources)) {
        for (const src of msg.evidence_sources) {
          if (src && typeof src === "object") pushSource(src.url, src.title || src.publisher);
        }
      }
    }
  }

  return links;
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
  box.append(el("span", "pc-pdf-kv-val", cleanText(value) || "Not specified"));
  return box;
}

function pdfBulletList(items, emptyText = "None recorded.") {
  const cleaned = (Array.isArray(items) ? items : [])
    .map((item) => cleanText(typeof item === "string" ? item : item?.statement || item?.title || ""))
    .filter(Boolean);
  if (cleaned.length === 0) return el("p", "pc-pdf-muted", emptyText);
  const ul = el("ul", "pc-pdf-list");
  for (const text of cleaned) ul.append(el("li", "", text));
  return ul;
}

/**
 * Build the complete 9-section print DOM tree inside `#pitchcheck-print-root`.
 */
export function buildPrintableReportNode(response, advisorSnapshot = null) {
  const root = el("div", "pc-pdf-doc");
  root.id = PRINT_ROOT_ID;

  const meta = response?.metadata || {};
  const exec = response?.executive_summary || {};
  const idea = response?.idea_research || {};
  const brief = idea.interpreted_idea || {};
  const market = response?.market_assessment || {};
  const comp = response?.competitive_assessment || {};
  const swot = response?.swot_risk_assessment || {};
  const mvp = response?.mvp_recommendation || {};
  const gtm = response?.gtm_strategy || {};
  const advisorData = advisorSnapshot?.sessionData || null;
  const advisorHistory = Array.isArray(advisorSnapshot?.history) ? advisorSnapshot.history : [];
  const verdict = advisorData?.initial_assessment?.verdict || null;

  // =========================================================================
  // Cover / Title Header
  // =========================================================================
  const cover = el("header", "pc-pdf-cover");
  const brandRow = el("div", "pc-pdf-brand-row");
  brandRow.append(el("span", "pc-pdf-brand", "PitchCheck.ai · Startup Validation Report"));
  if (verdict) {
    const vBadge = renderVerdictBadge(verdict);
    if (vBadge) brandRow.append(vBadge);
  } else if (meta.overall_workflow_status) {
    brandRow.append(renderStatusBadge(meta.overall_workflow_status, "Evaluation"));
  }
  cover.append(brandRow);

  cover.append(
    el(
      "h1",
      "pc-pdf-title",
      cleanText(brief.solution || exec.startup_proposal || "Startup Opportunity Evaluation", 180),
    ),
  );

  const coverMeta = el("div", "pc-pdf-cover-meta");
  const geo = brief.target_geography || market.market_definition?.target_geography || "Not specified";
  const cust =
    (Array.isArray(brief.target_customers) && brief.target_customers.slice(0, 2).join(", ")) ||
    gtm.market_entry_strategy?.initial_customer_segment ||
    "Not specified";
  coverMeta.append(
    pdfKV("Target Geography", geo),
    pdfKV("Target Customer", cust),
    pdfKV("Generated", formatTimestamp(meta.generated_at)),
    pdfKV("Completeness", meta.completeness ? formatLabel(meta.completeness) : statusDisplayLabel(meta.overall_workflow_status)),
  );
  cover.append(coverMeta);
  root.append(cover);

  // =========================================================================
  // 1. Executive Overview
  // =========================================================================
  const s1 = pdfSection("01", "Executive Overview");
  const s1Grid = el("div", "pc-pdf-grid-2");
  for (const [label, val] of [
    ["Startup Proposal", exec.startup_proposal],
    ["Core Customer Problem", exec.main_customer_problem || brief.problem],
    ["Proposed Solution", brief.solution],
    ["Strategic Direction", exec.strategic_direction],
  ]) {
    const card = el("div", "pc-pdf-card");
    card.append(el("h3", "pc-pdf-card-title", label));
    card.append(el("p", "pc-pdf-body", cleanText(val) || "Insufficient data returned for this section."));
    s1Grid.append(card);
  }
  s1.append(s1Grid);
  if (exec.market_opportunity || exec.competitive_context) {
    const ctxGrid = el("div", "pc-pdf-grid-2");
    if (exec.market_opportunity) {
      const c = el("div", "pc-pdf-card");
      c.append(el("h3", "pc-pdf-card-title", "Market Opportunity Summary"));
      c.append(el("p", "pc-pdf-body", cleanText(exec.market_opportunity)));
      ctxGrid.append(c);
    }
    if (exec.competitive_context) {
      const c = el("div", "pc-pdf-card");
      c.append(el("h3", "pc-pdf-card-title", "Competitive Context"));
      c.append(el("p", "pc-pdf-body", cleanText(exec.competitive_context)));
      ctxGrid.append(c);
    }
    s1.append(ctxGrid);
  }
  root.append(s1);

  // =========================================================================
  // 2. Concept Brief
  // =========================================================================
  const s2 = pdfSection("02", "Concept Brief");
  const s2Meta = el("div", "pc-pdf-grid-3");
  s2Meta.append(
    pdfKV("Industry", brief.industry || market.market_definition?.industry),
    pdfKV("Geography", brief.target_geography || market.market_definition?.target_geography),
    pdfKV("Business Model", brief.business_model || market.market_definition?.business_model),
  );
  s2.append(s2Meta);

  if (Array.isArray(brief.target_customers) && brief.target_customers.length > 0) {
    const segCard = el("div", "pc-pdf-card");
    segCard.append(el("h3", "pc-pdf-card-title", "Target Customer Segments"));
    segCard.append(el("p", "pc-pdf-body", brief.target_customers.map((c) => cleanText(c)).filter(Boolean).join(" · ")));
    s2.append(segCard);
  }

  const gapGrid = el("div", "pc-pdf-grid-2");
  const assumBox = el("div", "pc-pdf-card");
  assumBox.append(el("h3", "pc-pdf-card-title", "Key Unverified Assumptions"));
  assumBox.append(pdfBulletList(brief.assumptions, "No unverified assumptions recorded."));
  const missBox = el("div", "pc-pdf-card");
  missBox.append(el("h3", "pc-pdf-card-title", "Missing Information"));
  missBox.append(pdfBulletList(brief.missing_information, "No critical information gaps flagged."));
  gapGrid.append(assumBox, missBox);
  s2.append(gapGrid);
  root.append(s2);

  // =========================================================================
  // 3. Market Opportunity (Market Analysis)
  // =========================================================================
  const s3 = pdfSection("03", "Market Opportunity");
  const currency = market.market_size_currency || "USD";
  const mGrid = el("div", "pc-pdf-grid-3");
  for (const [tier, est] of [
    ["TAM", market.tam],
    ["SAM", market.sam],
    ["SOM", market.som],
  ]) {
    const mCard = el("div", "pc-pdf-card");
    mCard.append(el("span", "pc-pdf-kv-label", tier));
    const formatted = formatMarketSizeValue(est, currency);
    mCard.append(el("p", "pc-pdf-metric", formatted || "Unavailable"));
    const note = formatted
      ? [
          est?.method ? METHOD_LABELS[est.method] || formatLabel(est.method) : null,
          est?.geography || null,
          est?.year ? `Year ${est.year}` : null,
        ]
          .filter(Boolean)
          .join(" · ")
      : cleanText(est?.unavailable_reason) || "Insufficient verified evidence to calculate.";
    mCard.append(el("p", "pc-pdf-muted", note));
    mGrid.append(mCard);
  }
  s3.append(mGrid);

  if (Array.isArray(market.assumptions_and_limitations) && market.assumptions_and_limitations.length > 0) {
    const cav = el("div", "pc-pdf-card");
    cav.append(el("h3", "pc-pdf-card-title", "Methodology & Caveats"));
    cav.append(pdfBulletList(market.assumptions_and_limitations.slice(0, 4)));
    s3.append(cav);
  }
  root.append(s3);

  // =========================================================================
  // 4. Competitive Landscape
  // =========================================================================
  const s4 = pdfSection("04", "Competitive Landscape");
  if (comp.competitive_positioning_summary) {
    s4.append(el("p", "pc-pdf-body", cleanText(comp.competitive_positioning_summary)));
  }
  const verifiedComps = Array.isArray(comp.competitors) ? comp.competitors : [];
  const altComps = Array.isArray(comp.candidate_alternatives) ? comp.candidate_alternatives : [];
  if (verifiedComps.length > 0 || altComps.length > 0) {
    const table = el("table", "pc-pdf-table");
    const thead = el("thead");
    const hRow = el("tr");
    for (const h of ["Player", "Category", "Verification", "Key Details"]) {
      hRow.append(el("th", "", h));
    }
    thead.append(hRow);
    table.append(thead);
    const tbody = el("tbody");
    for (const c of verifiedComps) {
      const tr = el("tr");
      tr.append(
        el("td", "", cleanText(c.name) || "Unnamed"),
        el("td", "", formatLabel(c.classification || c.competitor_type || "competitor")),
        el("td", "", "Verified"),
        el("td", "", cleanText(c.description || (Array.isArray(c.offerings) ? c.offerings[0] : ""), 180) || "—"),
      );
      tbody.append(tr);
    }
    for (const alt of altComps) {
      const tr = el("tr");
      tr.append(
        el("td", "", cleanText(alt.name) || "Unnamed"),
        el("td", "", formatLabel(alt.candidate_category || alt.competitor_type || "alternative")),
        el("td", "", "Unverified Lead"),
        el("td", "", cleanText(alt.classification_basis || alt.supporting_excerpt, 180) || "—"),
      );
      tbody.append(tr);
    }
    table.append(tbody);
    s4.append(table);
  } else {
    s4.append(el("p", "pc-pdf-muted", "No verified competitors or alternatives were recorded for this evaluation."));
  }
  root.append(s4);

  // =========================================================================
  // 5. Risks & SWOT Analysis
  // =========================================================================
  const s5 = pdfSection("05", "Risks & SWOT Analysis");
  const swotGrid = el("div", "pc-pdf-grid-2");
  for (const [label, items] of [
    ["Strengths", swot.strengths],
    ["Weaknesses", swot.weaknesses],
    ["Opportunities", swot.opportunities],
    ["Threats", swot.threats],
  ]) {
    const q = el("div", "pc-pdf-card");
    q.append(el("h3", "pc-pdf-card-title", label));
    const texts = (Array.isArray(items) ? items : []).map((f) => f?.title || f?.statement).filter(Boolean);
    q.append(pdfBulletList(texts, `No grounded ${label.toLowerCase()} recorded.`));
    swotGrid.append(q);
  }
  s5.append(swotGrid);

  const allRisks = [
    ...(Array.isArray(swot.prioritized_risks) ? swot.prioritized_risks : []),
  ];
  if (allRisks.length === 0) {
    for (const key of ["technical_risks", "market_risks", "financial_risks", "operational_risks", "regulatory_risks"]) {
      if (Array.isArray(swot[key])) allRisks.push(...swot[key]);
    }
  }
  if (allRisks.length > 0) {
    const rTable = el("table", "pc-pdf-table");
    const thead = el("thead");
    const hr = el("tr");
    for (const h of ["Key Risk", "Severity", "Likelihood", "Impact / Mitigation"]) {
      hr.append(el("th", "", h));
    }
    thead.append(hr);
    rTable.append(thead);
    const tbody = el("tbody");
    for (const r of allRisks.slice(0, 10)) {
      const tr = el("tr");
      const mitigation =
        (Array.isArray(r.mitigation_recommendations) && r.mitigation_recommendations[0]?.action) ||
        r.prioritization_basis ||
        r.potential_impact ||
        r.description ||
        "—";
      tr.append(
        el("td", "", cleanText(r.title || r.risk_id, 120) || "Risk"),
        el("td", "", r.severity ? formatLabel(r.severity) : "—"),
        el("td", "", r.likelihood ? formatLabel(r.likelihood) : "—"),
        el("td", "", cleanText(mitigation, 160)),
      );
      tbody.append(tr);
    }
    rTable.append(tbody);
    s5.append(rTable);
  }
  root.append(s5);

  // =========================================================================
  // 6. MVP Roadmap
  // =========================================================================
  const s6 = pdfSection("06", "MVP Roadmap");
  if (mvp.mvp_scope?.mvp_objective || mvp.summary) {
    const obj = el("div", "pc-pdf-card");
    obj.append(el("h3", "pc-pdf-card-title", "Recommended MVP Scope & Objective"));
    obj.append(el("p", "pc-pdf-body", cleanText(mvp.mvp_scope?.mvp_objective || mvp.summary)));
    s6.append(obj);
  }
  const features = Array.isArray(mvp.core_features) ? mvp.core_features : [];
  if (features.length > 0) {
    const fTable = el("table", "pc-pdf-table");
    const thead = el("thead");
    const hr = el("tr");
    for (const h of ["Feature", "Priority", "Rationale"]) hr.append(el("th", "", h));
    thead.append(hr);
    fTable.append(thead);
    const tbody = el("tbody");
    for (const f of features) {
      const tr = el("tr");
      tr.append(
        el("td", "", cleanText(f.name, 100) || "Feature"),
        el("td", "", formatLabel(f.priority || "unspecified")),
        el("td", "", cleanText(f.rationale || f.description, 180) || "—"),
      );
      tbody.append(tr);
    }
    fTable.append(tbody);
    s6.append(fTable);
  } else {
    s6.append(el("p", "pc-pdf-muted", "No structured MVP feature list was recorded for this evaluation."));
  }
  root.append(s6);

  // =========================================================================
  // 7. Go-to-Market Strategy
  // =========================================================================
  const s7 = pdfSection("07", "Go-to-Market Strategy");
  const me = gtm.market_entry_strategy || {};
  const pm = gtm.positioning_messaging || {};
  const gtmMeta = el("div", "pc-pdf-grid-2");
  gtmMeta.append(
    pdfKV("Initial Market & Geography", [me.recommended_initial_market, me.launch_geography].filter(Boolean).join(" · ")),
    pdfKV("Core Value Proposition", pm.core_value_proposition || gtm.summary),
  );
  s7.append(gtmMeta);

  const channels = Array.isArray(gtm.acquisition_channels) ? gtm.acquisition_channels : [];
  const pricing = Array.isArray(gtm.pricing_monetization) ? gtm.pricing_monetization : [];
  const gtmGrid = el("div", "pc-pdf-grid-2");
  const chCard = el("div", "pc-pdf-card");
  chCard.append(el("h3", "pc-pdf-card-title", "Target Acquisition Channels"));
  chCard.append(
    pdfBulletList(
      channels.map((c) => `${c.channel || "Channel"}${c.rationale ? ` — ${cleanText(c.rationale, 120)}` : ""}`),
      "No acquisition channels recorded.",
    ),
  );
  const prCard = el("div", "pc-pdf-card");
  prCard.append(el("h3", "pc-pdf-card-title", "Pricing & Monetization Highlights"));
  prCard.append(
    pdfBulletList(
      pricing.map((p) =>
        [p.revenue_model, p.pricing_model, p.price_point_hypothesis].filter(Boolean).join(" · "),
      ),
      "No pricing hypotheses recorded.",
    ),
  );
  gtmGrid.append(chCard, prCard);
  s7.append(gtmGrid);

  const phases = Array.isArray(gtm.launch_strategy) ? gtm.launch_strategy : [];
  if (phases.length > 0) {
    const pCard = el("div", "pc-pdf-card");
    pCard.append(el("h3", "pc-pdf-card-title", "Rollout Plan"));
    pCard.append(
      pdfBulletList(
        phases.map((ph) => `${ph.phase || formatLabel(ph.stage)}: ${cleanText(ph.objective, 160)}`),
      ),
    );
    s7.append(pCard);
  }
  root.append(s7);

  // =========================================================================
  // 8. AI Advisor Analysis
  // =========================================================================
  const s8 = pdfSection("08", "AI Advisor Analysis");
  const hasAdvisor = Boolean(advisorData?.initial_assessment || advisorHistory.length > 0);
  if (!hasAdvisor) {
    s8.append(el("p", "pc-pdf-muted", "No AI Advisor session recorded for this run."));
  } else {
    const init = advisorData?.initial_assessment;
    if (init) {
      const aCard = el("div", "pc-pdf-card");
      const top = el("div", "pc-pdf-brand-row");
      top.append(el("h3", "pc-pdf-card-title", "Advisor Strategic Brief"));
      const vb = renderVerdictBadge(init.verdict);
      if (vb) top.append(vb);
      aCard.append(top);
      if (init.summary) aCard.append(el("p", "pc-pdf-body", cleanText(init.summary)));
      if (init.recommended_mvp_focus) {
        aCard.append(el("p", "pc-pdf-body", `Recommended MVP Focus: ${cleanText(init.recommended_mvp_focus)}`));
      }
      if (Array.isArray(init.top_risks) && init.top_risks.length > 0) {
        aCard.append(el("h4", "pc-pdf-subhead", "Top Risks Flagged by Advisor"));
        aCard.append(pdfBulletList(init.top_risks));
      }
      if (Array.isArray(init.action_plan) && init.action_plan.length > 0) {
        aCard.append(el("h4", "pc-pdf-subhead", "30-Day Action Plan"));
        aCard.append(
          pdfBulletList(
            init.action_plan.map(
              (wk) => `${wk.week || "Week"} (${wk.focus || ""}): ${(wk.actions || []).join("; ")}`,
            ),
          ),
        );
      }
      s8.append(aCard);
    }

    if (advisorHistory.length > 0) {
      const qaCard = el("div", "pc-pdf-card");
      qaCard.append(el("h3", "pc-pdf-card-title", "Advisor Q&A Transcript"));
      for (const turn of advisorHistory) {
        const line = el("div", "pc-pdf-qa-turn");
        line.append(
          el("strong", "", turn.role === "user" ? "Founder: " : "AI Advisor: "),
          el("span", "", cleanText(turn.text)),
        );
        qaCard.append(line);
      }
      s8.append(qaCard);
    }
  }
  root.append(s8);

  // =========================================================================
  // 9. Appendix — Source Links Only (Deduplicated, Clean Clickable URLs)
  // =========================================================================
  const s9 = pdfSection("09", "Appendix — Source Links");
  const links = collectDeduplicatedSourceLinks(response, advisorSnapshot);
  if (links.length === 0) {
    s9.append(el("p", "pc-pdf-muted", "No external source links were recorded for this evaluation."));
  } else {
    const ol = el("ol", "pc-pdf-links-list");
    for (const item of links) {
      const li = el("li", "pc-pdf-link-item");
      li.append(el("span", "pc-pdf-link-title", `${item.title} — `));
      li.append(createExternalLink(item.url, item.url, "pc-pdf-link-url"));
      ol.append(li);
    }
    s9.append(ol);
  }
  root.append(s9);

  return root;
}

/**
 * Mount the print-only report DOM, invoke window.print() (Save as PDF),
 * and clean up immediately after printing completes.
 */
export function exportEvaluationPdfReport(response, advisorSnapshot = null) {
  if (typeof document === "undefined" || !document.body || !response) return;

  const existing = document.getElementById(PRINT_ROOT_ID);
  if (existing && typeof existing.remove === "function") existing.remove();

  const printNode = buildPrintableReportNode(response, advisorSnapshot);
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
 * Render the "Export Report" tab with a live 9-section checklist preview
 * and a primary "Download / Print PDF Report" button.
 */
export function renderExportReportSection(response, { getAdvisorSnapshot = null } = {}) {
  const card = el("section", "report-section-card");
  card.id = "export-report";

  card.append(
    renderAgentHeader({
      phase: "REPORT GENERATOR",
      title: "Export Executive PDF Report",
      subtitle:
        "Generate a clean, print-ready A4/Letter PDF containing all evaluation insights, AI Advisor takeaways, and deduplicated source links.",
      icon: "PDF",
    }),
  );

  const actionRow = el("div", "pc-export-cta-box");
  const copy = el("div");
  copy.append(el("h4", "pc-export-cta-title", "Ready to export your startup evaluation"));
  copy.append(
    el(
      "p",
      "pc-export-cta-desc",
      "Opens your browser's Print / Save as PDF dialog with a dedicated white-background executive layout—no web chrome, scrollbars, or raw system IDs.",
    ),
  );
  const printBtn = el("button", "primary-button", "Download / Print PDF Report");
  printBtn.type = "button";
  safeSetAttr(printBtn, "data-action", "export-pdf-report");
  safeAddListener(printBtn, "click", () => {
    const snap = typeof getAdvisorSnapshot === "function" ? getAdvisorSnapshot() : null;
    exportEvaluationPdfReport(response, snap);
  });
  actionRow.append(copy, printBtn);
  card.append(actionRow);

  const checklistHost = el("div", "tp-subsection");

  function refreshChecklist() {
    clearChildren(checklistHost);
    checklistHost.append(el("h4", "tp-subsection-title", "Included Report Sections (9)"));
    const snap = typeof getAdvisorSnapshot === "function" ? getAdvisorSnapshot() : null;
    const links = collectDeduplicatedSourceLinks(response, snap);
    const hasAdvisor = Boolean(snap?.sessionData?.initial_assessment || (snap?.history?.length || 0) > 0);

    const rows = [
      ["01. Executive Overview", Boolean(response?.executive_summary), "Proposal, problem, solution & strategic direction"],
      ["02. Concept Brief", Boolean(response?.idea_research?.interpreted_idea), "Industry, geography, segments, assumptions & gaps"],
      ["03. Market Opportunity", Boolean(response?.market_assessment), "TAM / SAM / SOM metrics & methodology caveats"],
      ["04. Competitive Landscape", Boolean(response?.competitive_assessment), "Verified competitors & candidate alternatives"],
      ["05. Risks & SWOT Analysis", Boolean(response?.swot_risk_assessment), "2×2 SWOT grid & prioritized key risks"],
      ["06. MVP Roadmap", Boolean(response?.mvp_recommendation), "Core features, priorities & scope objective"],
      ["07. Go-to-Market Strategy", Boolean(response?.gtm_strategy), "Channels, positioning, pricing & rollout plan"],
      [
        "08. AI Advisor Analysis",
        hasAdvisor,
        hasAdvisor
          ? `Includes Advisor brief${snap?.history?.length ? ` & ${snap.history.length} Q&A message(s)` : ""}`
          : "Open AI Advisor tab first to include Q&A (otherwise shows clean placeholder)",
      ],
      [
        "09. Appendix — Source Links",
        links.length > 0,
        `${links.length} deduplicated clickable reference URL${links.length === 1 ? "" : "s"}`,
      ],
    ];

    const list = el("div", "pc-export-checklist");
    for (const [name, ready, desc] of rows) {
      const item = el("div", "pc-export-check-item");
      const left = el("div");
      left.append(el("strong", "pc-export-check-name", name));
      left.append(el("p", "pc-export-check-desc", desc));
      item.append(left, renderStatusBadge(ready ? "succeeded" : "partial", ready ? "Included" : "Note"));
      list.append(item);
    }
    checklistHost.append(list);
  }

  refreshChecklist();
  card.append(checklistHost);

  return { card, refresh: refreshChecklist };
}
