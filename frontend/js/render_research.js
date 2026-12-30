/**
 * Renders Phase 1 research sections of FinalEvaluationResponse:
 *   - 01 Idea Research (IdeaResearchAssessment)
 *   - 02 Market Assessment (MarketAssessment)
 *   - 03 Competitive Assessment (CompetitiveAssessment)
 *
 * Strictly preserves epistemic boundaries between interpreted/inferred content
 * and source-attributed web research, never inventing numbers or links.
 */

import { CATEGORY_LABELS, METHOD_LABELS } from "./config.js";
import {
  appendEvidenceRefs,
  appendField,
  appendLabeledList,
  appendList,
  createBadge,
  createEpistemicBadge,
  createExternalLink,
  createInteractiveClassificationBadge,
  el,
  formatGrowthRate,
  formatLabel,
  formatMarketSizeValue,
  formatScore,
  statusBadgeVariant,
  statusDisplayLabel,
} from "./dom.js";
import { explainUnavailableMarketSize } from "./render_orchestration.js";
import {
  renderAccordion,
  renderAgentHeader,
  renderAgentSummary,
  renderMarketChart,
} from "./ui_components.js";

function researchRefOptions(onJumpToEvidence, evidenceOptions = {}) {
  return { ...evidenceOptions, onJump: onJumpToEvidence };
}

function createSectionShell(
  id,
  agentNumber,
  phase,
  title,
  status,
  availability,
  subtitle,
  { confidence = null, icon = "" } = {},
) {
  const card = el("section", "report-section-card");
  card.id = id;
  card.append(
    renderAgentHeader({
      agentNumber,
      phase,
      title,
      status,
      availability,
      confidence,
      subtitle,
      icon,
    }),
  );
  return card;
}

function appendUnavailableBanner(card, label, availability, limitations = []) {
  if (availability === "available") return;
  const variant = availability === "failed" || availability === "unavailable" || availability === "malformed"
    ? "tp-callout-danger"
    : "tp-callout-warn";
  const box = el("div", `tp-callout ${variant}`);
  box.append(
    el(
      "strong",
      "",
      `${label}: ${statusDisplayLabel(availability)}`,
    ),
  );
  if (Array.isArray(limitations) && limitations.length > 0) {
    appendList(box, limitations, "editorial-list");
  }
  card.append(box);
}

// ===========================================================================
// 01 — CONCEPT BRIEF (STARTUP IDEA RESEARCH)
// ===========================================================================
const SIGNAL_CATEGORY_LABELS = Object.freeze({
  market_research: "Market",
  competitor_research: "Competitors",
  customer_pain_points: "Pain Points",
  pricing_and_business_models: "Pricing",
  industry_trends: "Industry Trends",
});

function parseAndSanitizeFinding(raw) {
  let text = String(raw || "");
  let categoryKey = "general";

  const catMatch = text.match(/^\s*\[([a-z0-9_ -]+)\]\s*/i);
  if (catMatch) {
    categoryKey = catMatch[1].trim().toLowerCase().replace(/\s+/g, "_");
    text = text.slice(catMatch[0].length);
  }

  // Strip trailing internal IDs such as (ev_123), (csrc_abc), (SRC001)
  text = text.replace(/\s*\((?:ev|src|csrc|clm)_[a-zA-Z0-9_-]+\)\s*/gi, " ");
  // Strip markdown headings, table separator rows, pipes, and emphasis markers
  text = text
    .replace(/^\s*#{1,6}\s+/gm, "")
    .replace(/\|?[-:]{3,}\|?/g, " ")
    .replace(/\|+/g, " · ")
    .replace(/[*_`~]+/g, "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/\s*·\s*(?:·\s*)+/g, " · ")
    .replace(/\s+/g, " ")
    .trim();

  if (text.length > 260) {
    text = `${text.slice(0, 257).trimEnd()}…`;
  }

  const label =
    SIGNAL_CATEGORY_LABELS[categoryKey] ||
    CATEGORY_LABELS[categoryKey] ||
    (categoryKey === "general" ? "Key Signals" : formatLabel(categoryKey));

  return { categoryKey, label, text };
}

export function renderIdeaResearchSection(
  ideaResearch,
  metadata,
  { onJumpToEvidence = null, evidenceOptions = {} } = {},
) {
  const section = ideaResearch || {};
  const refs = researchRefOptions(onJumpToEvidence, evidenceOptions);
  const card = createSectionShell(
    "agent-idea-research",
    "",
    "CONCEPT BRIEF",
    "Concept Brief & Discovery",
    section.execution_status,
    section.availability,
    "Clarifies the problem, solution, target customers, open assumptions, and initial web research signals.",
    { icon: "CB" },
  );

  const rawFindings = Array.isArray(section.research_findings) ? section.research_findings : [];
  const cleanedFindings = rawFindings
    .map(parseAndSanitizeFinding)
    .filter((item) => item.text.length > 0);

  const briefForSummary = section.interpreted_idea;
  const ideaSummary = renderAgentSummary({
    kicker: "Concept Summary",
    headline: briefForSummary?.solution || briefForSummary?.problem || "",
    body: cleanedFindings[0]?.text || briefForSummary?.problem || "",
    kpis: [
      { label: "Industry", value: briefForSummary?.industry || "Unspecified" },
      { label: "Geography", value: briefForSummary?.target_geography || "Unspecified" },
      { label: "Research Signals", value: String(cleanedFindings.length) },
      {
        label: "Verified Sources",
        value: String(Array.isArray(section.canonical_source_ids) ? section.canonical_source_ids.length : 0),
      },
    ],
  });
  if (ideaSummary) card.append(ideaSummary);

  appendUnavailableBanner(
    card,
    "Concept brief coverage",
    section.availability,
    section.coverage_and_limitations,
  );

  // Concept Framing (3-column metadata grid + Problem/Solution callouts + Customer Segment pills)
  const brief = section.interpreted_idea;
  if (brief) {
    const sub = el("div", "tp-subsection");
    const headRow = el("div", "tp-badge-row");
    headRow.append(el("h4", "tp-subsection-title", "Concept Framing"));
    headRow.append(createEpistemicBadge("inference"));
    sub.append(headRow);

    const metaGrid = el("div", "pc-meta-grid-3");
    for (const [label, val] of [
      ["Industry", brief.industry || "Not specified"],
      ["Geography", brief.target_geography || "Not specified"],
      ["Business Model", brief.business_model || "Not specified"],
    ]) {
      const tile = el("div", "pc-meta-tile");
      tile.append(el("span", "pc-meta-tile-label", label));
      tile.append(el("span", "pc-meta-tile-value", val));
      metaGrid.append(tile);
    }
    sub.append(metaGrid);

    if (brief.problem || brief.solution) {
      const pair = el("div", "pc-callout-pair");
      const probBox = el("div", "pc-brief-callout pc-brief-callout--problem");
      probBox.append(el("h5", "pc-brief-callout-title", "The Problem"));
      probBox.append(
        el("p", "pc-brief-callout-body", brief.problem || "No problem statement recorded."),
      );
      const solBox = el("div", "pc-brief-callout pc-brief-callout--solution");
      solBox.append(el("h5", "pc-brief-callout-title", "Proposed Solution"));
      solBox.append(
        el("p", "pc-brief-callout-body", brief.solution || "No solution framing recorded."),
      );
      pair.append(probBox, solBox);
      sub.append(pair);
    }

    if (Array.isArray(brief.target_customers) && brief.target_customers.length > 0) {
      const segWrap = el("div", "pc-segment-wrap");
      segWrap.append(el("span", "pc-meta-tile-label", "Target Customer Segments"));
      const chips = el("div", "pc-segment-chips");
      for (const seg of brief.target_customers) {
        if (typeof seg === "string" && seg.trim()) {
          chips.append(el("span", "pc-segment-chip", seg.trim()));
        }
      }
      if (chips.childElementCount > 0) {
        segWrap.append(chips);
        sub.append(segWrap);
      }
    }

    card.append(sub);

    // Assumptions & Information Gaps (2-column soft cards with subtle status dots)
    const gapSub = el("div", "tp-subsection");
    gapSub.append(el("h4", "tp-subsection-title", "Assumptions & Information Gaps"));
    const gapGrid = el("div", "tp-grid-two");

    const assumCard = el("div", "tp-subcard");
    const assumHead = el("div", "pc-gap-card-head");
    assumHead.append(el("span", "pc-dot-amber"), el("h5", "pc-gap-card-title", "Unverified Assumptions"));
    assumCard.append(assumHead);
    if (Array.isArray(brief.assumptions) && brief.assumptions.length > 0) {
      appendList(assumCard, brief.assumptions, "pc-soft-list");
    } else {
      assumCard.append(el("p", "empty-note", "No unverified assumptions recorded."));
    }

    const missCard = el("div", "tp-subcard");
    const missHead = el("div", "pc-gap-card-head");
    missHead.append(el("span", "pc-dot-slate"), el("h5", "pc-gap-card-title", "Missing Information"));
    missCard.append(missHead);
    if (Array.isArray(brief.missing_information) && brief.missing_information.length > 0) {
      appendList(missCard, brief.missing_information, "pc-soft-list");
    } else {
      missCard.append(el("p", "empty-note", "No critical information gaps flagged."));
    }

    gapGrid.append(assumCard, missCard);
    gapSub.append(gapGrid);
    card.append(gapSub);
  } else {
    card.append(el("p", "empty-note", "Structured startup brief is unavailable for this run."));
  }

  // Cleaned Research Signals in Collapsed Accordion (grouped by category)
  if (cleanedFindings.length > 0) {
    const { details: sigDetails, body: sigBody } = renderAccordion("View Research Signals", {
      count: cleanedFindings.length,
      open: false,
    });
    const grouped = new Map();
    for (const item of cleanedFindings) {
      if (!grouped.has(item.label)) grouped.set(item.label, []);
      grouped.get(item.label).push(item.text);
    }
    for (const [catLabel, items] of grouped.entries()) {
      const grp = el("div", "pc-signal-group");
      grp.append(el("p", "pc-signal-group-label", catLabel));
      appendList(grp, items, "pc-soft-list");
      sigBody.append(grp);
    }
    card.append(sigDetails);
  } else {
    card.append(el("p", "empty-note", "No retrieved web research signals recorded."));
  }

  // Research Plan (collapsed accordion)
  const plan = section.raw_output?.research_plan;
  if (plan && Array.isArray(plan.queries) && plan.queries.length > 0) {
    const { details, body } = renderAccordion("Research Plan & Search Queries", {
      count: plan.queries.length,
      open: false,
    });
    const byCategory = new Map();
    for (const q of plan.queries) {
      const cat = q.category || "market_research";
      if (!byCategory.has(cat)) byCategory.set(cat, []);
      byCategory.get(cat).push(q);
    }
    const grid = el("div", "tp-grid-two");
    for (const [cat, items] of byCategory.entries()) {
      const catCard = el("div", "tp-subcard");
      catCard.append(el("h4", "", CATEGORY_LABELS[cat] || formatLabel(cat)));
      const ul = el("ul", "editorial-list");
      for (const item of items) {
        const text = item.purpose
          ? `${item.query} — Purpose: ${item.purpose}`
          : item.query;
        ul.append(el("li", "", text));
      }
      catCard.append(ul);
      grid.append(catCard);
    }
    body.append(grid);
    if (Array.isArray(plan.research_gaps) && plan.research_gaps.length > 0) {
      appendLabeledList(body, "Planned Research Gaps", plan.research_gaps);
    }
    card.append(details);
  }

  // Coverage notes & Readable Attributed Sources
  if (Array.isArray(section.uncovered_categories) && section.uncovered_categories.length > 0) {
    const uncRow = el("div", "tp-callout tp-callout-warn");
    uncRow.append(
      el(
        "p",
        "",
        `Uncovered research categories: ${section.uncovered_categories
          .map((cat) => CATEGORY_LABELS[cat] || formatLabel(cat))
          .join(", ")}`,
      ),
    );
    card.append(uncRow);
  }

  if (Array.isArray(section.coverage_and_limitations) && section.coverage_and_limitations.length > 0) {
    const { details: limDetails, body: limBody } = renderAccordion("Coverage & Limitations", {
      count: section.coverage_and_limitations.length,
      open: false,
    });
    appendList(limBody, section.coverage_and_limitations, "pc-soft-list");
    card.append(limDetails);
  }

  if (Array.isArray(section.canonical_source_ids) && section.canonical_source_ids.length > 0) {
    const refsWrap = el("div", "tp-subsection");
    refsWrap.append(el("p", "orchestration-field-label", "Attributed Sources"));
    appendEvidenceRefs(refsWrap, section.canonical_source_ids, refs);
    card.append(refsWrap);
  } else if (metadata?.overall_workflow_status) {
    card.append(el("p", "empty-note", "No canonical sources attributed to Concept Brief."));
  }

  return card;
}

// ===========================================================================
// 02 — MARKET ASSESSMENT
// ===========================================================================
function renderSizeEstimateCard(
  label,
  estimate,
  fallbackCurrency,
  marketReport,
  { onJumpToEvidence = null, evidenceOptions = {} } = {},
) {
  const card = el("article", "tp-subcard");
  const top = el("div", "tp-badge-row");
  top.append(el("h4", "", label));

  const formatted = formatMarketSizeValue(estimate, fallbackCurrency);
  if (formatted) {
    top.append(createBadge(METHOD_LABELS[estimate.method] || formatLabel(estimate.method), "ok"));
    if (estimate.tam_basis_type) {
      top.append(createBadge(formatLabel(estimate.tam_basis_type), "model"));
    }
    card.append(top);
    card.append(el("p", "market-size-number", formatted));
    appendField(card, "Geography", estimate.geography);
    appendField(card, "Segment Scope", estimate.serviceable_or_obtainable_segment);
    appendField(card, "Reference Year", estimate.year);
    appendField(card, "Calculation", estimate.calculation);
    if (Array.isArray(estimate.assumptions) && estimate.assumptions.length > 0) {
      appendLabeledList(card, "Declared Assumptions", estimate.assumptions);
    }
  } else {
    top.append(createBadge("Insufficient Evidence", "warn"));
    card.append(top);
    card.append(el("p", "market-size-unavailable", "Insufficient evidence to calculate"));
    const explanation = explainUnavailableMarketSize(
      label.toLowerCase(),
      estimate,
      marketReport ? { currency: fallbackCurrency, discrepancies: marketReport.market_size_discrepancies } : null,
      marketReport?.raw_output || null,
    );
    const reasonText =
      estimate?.unavailable_reason ||
      explanation?.summary ||
      "Insufficient verified quantitative inputs were found to compute this tier responsibly.";
    card.append(el("p", "empty-note", reasonText));
    if (explanation?.missingInputs?.length) {
      appendLabeledList(card, "Missing Inputs", explanation.missingInputs);
    }
  }

  if (Array.isArray(estimate?.source_ids) && estimate.source_ids.length > 0) {
    appendEvidenceRefs(card, estimate.source_ids, researchRefOptions(onJumpToEvidence, evidenceOptions));
  }
  return card;
}

export function renderMarketAssessmentSection(
  market,
  { onJumpToEvidence = null, evidenceOptions = {} } = {},
) {
  const section = market || {};
  const refs = researchRefOptions(onJumpToEvidence, evidenceOptions);
  const currency = section.market_size_currency || "USD";
  const card = createSectionShell(
    "agent-market-analysis",
    "02",
    "PHASE 1 RESEARCH",
    "Market Analysis & Sizing",
    section.execution_status,
    section.availability,
    "Investigates market structure, deterministic TAM/SAM/SOM calculations, growth/CAGR signals, demand, pain points, and discrepancies.",
    { confidence: section.agent_confidence, icon: "02" },
  );

  const tamText = formatMarketSizeValue(section.tam, currency) || "Unavailable";
  const samText = formatMarketSizeValue(section.sam, currency) || "Unavailable";
  const somText = formatMarketSizeValue(section.som, currency) || "Unavailable";
  const marketSummary = renderAgentSummary({
    kicker: "Agent 02 · Market Sizing Snapshot",
    headline:
      tamText !== "Unavailable"
        ? `Estimated TAM: ${tamText}${section.tam?.geography ? ` (${section.tam.geography})` : ""}`
        : "TAM sizing could not be established from verified quantitative sources.",
    body: section.market_definition
      ? `${section.market_definition.industry || ""}${section.market_definition.sub_industry ? ` · ${section.market_definition.sub_industry}` : ""}${section.market_definition.target_geography ? ` — ${section.market_definition.target_geography}` : ""}`.trim()
      : "",
    kpis: [
      { label: "TAM", value: tamText },
      { label: "SAM", value: samText },
      { label: "SOM", value: somText },
      { label: "Currency", value: currency },
    ],
  });
  if (marketSummary) card.append(marketSummary);

  appendUnavailableBanner(
    card,
    "Market assessment status",
    section.availability,
    section.assumptions_and_limitations,
  );

  // Market Definition
  if (section.market_definition) {
    const def = section.market_definition;
    const sub = el("div", "tp-subsection");
    sub.append(el("h4", "tp-subsection-title", "Market Definition"));
    const box = el("div", "tp-subcard");
    appendField(box, "Industry", def.industry);
    appendField(box, "Sub-Industry", def.sub_industry);
    appendField(box, "Business Model", def.business_model);
    appendField(box, "Target Geography", def.target_geography);
    appendLabeledList(box, "Target Customer Segments", def.target_customer_segments);
    sub.append(box);
    card.append(sub);
  }

  // TAM / SAM / SOM Chart + Detailed Cards
  const sizeSub = el("div", "tp-subsection");
  const sizeHead = el("div", "tp-badge-row");
  sizeHead.append(el("h4", "tp-subsection-title", "TAM / SAM / SOM Market Sizing"));
  sizeHead.append(createEpistemicBadge("derived_estimate"));
  sizeSub.append(sizeHead);

  sizeSub.append(
    renderMarketChart({
      tam: section.tam,
      sam: section.sam,
      som: section.som,
      currency,
    }),
  );

  const sizeGrid = el("div", "tp-grid-three");
  sizeGrid.append(
    renderSizeEstimateCard("TAM", section.tam, currency, section, { onJumpToEvidence, evidenceOptions }),
    renderSizeEstimateCard("SAM", section.sam, currency, section, { onJumpToEvidence, evidenceOptions }),
    renderSizeEstimateCard("SOM", section.som, currency, section, { onJumpToEvidence, evidenceOptions }),
  );
  sizeSub.append(sizeGrid);

  if (Array.isArray(section.market_size_discrepancies) && section.market_size_discrepancies.length > 0) {
    const discBox = el("div", "tp-callout tp-callout-warn");
    discBox.append(el("strong", "", "Market Size Discrepancies Across Sources"));
    appendList(discBox, section.market_size_discrepancies);
    sizeSub.append(discBox);
  }
  card.append(sizeSub);

  // Market Evidence Ledger & Interactive Classifications (Stage 3)
  const sizingInputs = Array.isArray(section.market_size_breakdown?.estimation_inputs)
    ? section.market_size_breakdown.estimation_inputs.filter(
        (entry) =>
          entry &&
          (entry.role === "market_size" || entry.origin === "user_assumption") &&
          (entry.evidence_classification || entry.explanation),
      )
    : [];
  const retainedEvidence = Array.isArray(section.retained_market_evidence)
    ? section.retained_market_evidence.filter(
        (item) => item && (item.evidence_classification || item.explanation),
      )
    : [];
  if (sizingInputs.length > 0 || retainedEvidence.length > 0) {
    const { details: evDetails, body: evBody } = renderAccordion(
      "Market Evidence Classifications & Audit Ledger (Click Any Badge for Details)",
      { count: sizingInputs.length + retainedEvidence.length, open: false },
    );
    const evGrid = el("div", "tp-grid-two");

    for (const entry of sizingInputs) {
      const eCard = el("article", "tp-subcard");
      const top = el("div", "tp-badge-row");
      top.append(
        createInteractiveClassificationBadge(entry.evidence_classification, entry.explanation, {
          onJumpToEvidence,
        }),
      );
      const te = entry.tier_eligibility || entry.explanation?.tier_eligibility || null;
      if (te) {
        const eligibleTiers = [
          te.tam_eligible ? "TAM" : null,
          te.sam_eligible ? "SAM" : null,
          te.som_eligible ? "SOM" : null,
        ].filter(Boolean);
        top.append(
          createBadge(
            eligibleTiers.length > 0
              ? `Eligible: ${eligibleTiers.join(" / ")}`
              : "Not Tier-Eligible",
            eligibleTiers.length > 0 ? "ok" : "warn",
          ),
        );
        if (te.actually_used && Array.isArray(te.used_in_tiers) && te.used_in_tiers.length > 0) {
          top.append(createBadge(`Used: ${te.used_in_tiers.join(", ")}`, "user"));
        }
      } else if (entry.eligible_for_tam_sam_som !== null && entry.eligible_for_tam_sam_som !== undefined) {
        top.append(
          createBadge(
            entry.eligible_for_tam_sam_som ? "Sizing Eligible" : "Contextual / Excluded",
            entry.eligible_for_tam_sam_som ? "ok" : "warn",
          ),
        );
      }
      if (entry.geography_match_status) {
        top.append(createBadge(formatLabel(entry.geography_match_status), "neutral"));
      }
      eCard.append(top);
      const valText =
        entry.original_value !== null && entry.original_value !== undefined
          ? `${entry.currency ? `${entry.currency} ` : ""}${entry.original_value} ${entry.original_unit || entry.unit || ""}`.trim()
          : `${entry.currency ? `${entry.currency} ` : ""}${entry.value} ${entry.unit || ""}`.trim();
      eCard.append(el("h4", "", `${formatLabel(entry.role)}: ${valText}`));
      if (entry.excerpt) {
        eCard.append(el("p", "swot-finding-detail", entry.excerpt));
      }
      appendField(eCard, "Geography", entry.fact_geography || entry.geography || "Unspecified");
      appendField(eCard, "Reporting Period", entry.reporting_period);
      if (entry.source_url) {
        eCard.append(createExternalLink(entry.source_url, entry.source_title || entry.source_url, "source-url"));
      }
      if (entry.source_id) {
        appendEvidenceRefs(eCard, [entry.source_id], refs);
      }
      evGrid.append(eCard);
    }

    // Also show retained qualitative/contextual sources not already represented in sizingInputs
    const shownSourceIds = new Set(sizingInputs.map((i) => i.source_id).filter(Boolean));
    for (const item of retainedEvidence) {
      if (shownSourceIds.has(item.source_id)) continue;
      const rCard = el("article", "tp-subcard");
      const top = el("div", "tp-badge-row");
      top.append(
        createInteractiveClassificationBadge(item.evidence_classification, item.explanation, {
          onJumpToEvidence,
        }),
      );
      if (item.reliability) {
        top.append(createBadge(formatLabel(item.reliability), "model"));
      }
      rCard.append(top);
      rCard.append(el("h4", "", item.title || item.source_id || "Market Evidence"));
      if (item.claim) rCard.append(el("p", "swot-finding-detail", item.claim));
      if (item.url) rCard.append(createExternalLink(item.url, item.url, "source-url"));
      if (item.source_id) appendEvidenceRefs(rCard, [item.source_id], refs);
      evGrid.append(rCard);
    }

    evBody.append(evGrid);
    card.append(evDetails);
  }

  // Pricing & Affordability Summary (Stage 3)
  if (section.pricing_and_affordability) {
    const pr = section.pricing_and_affordability;
    const prSub = el("div", "tp-subsection");
    prSub.append(el("h4", "tp-subsection-title", "Pricing & Affordability Benchmarks"));
    const prBox = el("div", "tp-subcard");
    appendLabeledList(prBox, "Pricing Benchmarks", pr.pricing_benchmarks);
    appendLabeledList(prBox, "Monthly Pricing", pr.monthly_prices);
    appendLabeledList(prBox, "Annual Pricing", pr.annual_prices);
    appendLabeledList(prBox, "ARPU / Annual Spending", pr.arpu_estimates);
    appendLabeledList(prBox, "Spending Assumptions", pr.spending_assumptions);
    appendEvidenceRefs(prBox, pr.source_ids, refs);
    prSub.append(prBox);
    card.append(prSub);
  }

  // Autonomous Follow-Up Research Summary (Stage 3)
  if (section.research_recovery?.triggered) {
    const rec = section.research_recovery;
    const recBox = el("div", "tp-callout tp-callout-info");
    recBox.append(el("strong", "", "Autonomous Follow-Up Market Research: "));
    recBox.append(
      el(
        "span",
        "",
        `Executed ${rec.queries_executed || 0} follow-up query(ies) for gap '${formatLabel(rec.trigger_reason)}' (${rec.newly_added_sources_count || 0} new source(s) added).`,
      ),
    );
    card.append(recBox);
  }

  // Growth & CAGR
  if (section.growth_findings) {
    const g = section.growth_findings;
    const growthSub = el("div", "tp-subsection");
    growthSub.append(el("h4", "tp-subsection-title", "Market Growth & Trends"));
    const statsGrid = el("div", "tp-grid-three");

    const cagrCard = el("div", "tp-subcard");
    cagrCard.append(el("span", "tp-meta-label", "Projected CAGR"));
    cagrCard.append(
      el("span", "tp-meta-value", formatGrowthRate(g.cagr) || "Insufficient evidence"),
    );
    statsGrid.append(cagrCard);

    const histCard = el("div", "tp-subcard");
    histCard.append(el("span", "tp-meta-label", "Historical Growth Rate"));
    histCard.append(
      el("span", "tp-meta-value", formatGrowthRate(g.historical_growth_rate) || "Insufficient evidence"),
    );
    statsGrid.append(histCard);

    const periodCard = el("div", "tp-subcard");
    periodCard.append(el("span", "tp-meta-label", "Forecast Period"));
    periodCard.append(el("span", "tp-meta-value", g.forecast_period || "Not specified"));
    statsGrid.append(periodCard);
    growthSub.append(statsGrid);

    if (Array.isArray(g.trends) && g.trends.length > 0) {
      const trendsGrid = el("div", "tp-grid-two");
      trendsGrid.style.marginTop = "12px";
      for (const tr of g.trends) {
        const tCard = el("div", "tp-subcard");
        tCard.append(el("h4", "", tr.trend || "Trend"));
        if (tr.description) tCard.append(el("p", "swot-finding-detail", tr.description));
        appendEvidenceRefs(tCard, tr.source_ids, refs);
        trendsGrid.append(tCard);
      }
      growthSub.append(trendsGrid);
    }

    if (Array.isArray(g.discrepancies) && g.discrepancies.length > 0) {
      const gd = el("div", "tp-callout tp-callout-warn");
      gd.append(el("strong", "", "Growth / CAGR Discrepancies"));
      appendList(gd, g.discrepancies);
      growthSub.append(gd);
    }
    appendEvidenceRefs(growthSub, g.source_ids, refs);
    card.append(growthSub);
  }

  // Customer Segments, Pain Points, Demand Signals
  const custSub = el("div", "tp-subsection");
  custSub.append(el("h4", "tp-subsection-title", "Customer Segments, Pain Points & Demand Signals"));
  const custGrid = el("div", "tp-grid-three");

  const segCard = el("div", "tp-subcard");
  segCard.append(el("h4", "", "Customer Segments"));
  if (Array.isArray(section.customer_segments) && section.customer_segments.length > 0) {
    for (const seg of section.customer_segments) {
      const item = el("div", "swot-finding-item");
      item.append(el("p", "swot-finding-text", seg.name || "Segment"));
      if (seg.description) item.append(el("p", "swot-finding-detail", seg.description));
      appendField(item, "Geography", seg.geography);
      appendField(item, "Scale Note", seg.estimated_size_note);
      appendEvidenceRefs(item, seg.source_ids, refs);
      segCard.append(item);
    }
  } else {
    segCard.append(el("p", "empty-note", "No customer segments extracted."));
  }
  custGrid.append(segCard);

  const painCard = el("div", "tp-subcard");
  painCard.append(el("h4", "", "Customer Pain Points"));
  if (Array.isArray(section.pain_points) && section.pain_points.length > 0) {
    for (const pain of section.pain_points) {
      const item = el("div", "swot-finding-item");
      item.append(el("p", "swot-finding-text", pain.pain_point || "Pain Point"));
      appendField(item, "Affected Segment", pain.affected_segment);
      if (pain.evidence_summary) item.append(el("p", "swot-finding-detail", pain.evidence_summary));
      appendEvidenceRefs(item, pain.source_ids, refs);
      painCard.append(item);
    }
  } else {
    painCard.append(el("p", "empty-note", "No customer pain points extracted."));
  }
  custGrid.append(painCard);

  const demandCard = el("div", "tp-subcard");
  demandCard.append(el("h4", "", "Demand Signals"));
  if (Array.isArray(section.demand_signals) && section.demand_signals.length > 0) {
    for (const sig of section.demand_signals) {
      const item = el("div", "swot-finding-item");
      const top = el("div", "tp-badge-row");
      top.append(el("span", "swot-finding-text", sig.signal || "Signal"));
      if (sig.signal_type) top.append(createBadge(formatLabel(sig.signal_type), "user"));
      item.append(top);
      if (sig.evidence_summary) item.append(el("p", "swot-finding-detail", sig.evidence_summary));
      appendEvidenceRefs(item, sig.source_ids, refs);
      demandCard.append(item);
    }
  } else {
    demandCard.append(el("p", "empty-note", "No demand signals extracted."));
  }
  custGrid.append(demandCard);
  custSub.append(custGrid);
  card.append(custSub);

  // Market & Geographic Opportunities
  const hasMarketOpp = Array.isArray(section.market_opportunities) && section.market_opportunities.length > 0;
  const hasGeoOpp = Array.isArray(section.geographic_opportunities) && section.geographic_opportunities.length > 0;
  if (hasMarketOpp || hasGeoOpp) {
    const oppSub = el("div", "tp-subsection");
    oppSub.append(el("h4", "tp-subsection-title", "Industry & Geographic Opportunities"));
    const oppGrid = el("div", "tp-grid-two");
    for (const opp of section.market_opportunities || []) {
      const oCard = el("div", "tp-subcard");
      const row = el("div", "tp-badge-row");
      row.append(el("h4", "", opp.title || "Opportunity"));
      if (opp.category) row.append(createBadge(formatLabel(opp.category), "accent"));
      oCard.append(row);
      if (opp.description) oCard.append(el("p", "swot-finding-detail", opp.description));
      appendEvidenceRefs(oCard, opp.source_ids, refs);
      oppGrid.append(oCard);
    }
    for (const gOpp of section.geographic_opportunities || []) {
      const gCard = el("div", "tp-subcard");
      const row = el("div", "tp-badge-row");
      row.append(el("h4", "", gOpp.geography || "Geography"));
      if (gOpp.maturity_signal) row.append(createBadge(gOpp.maturity_signal, "user"));
      gCard.append(row);
      if (gOpp.rationale) gCard.append(el("p", "swot-finding-detail", gOpp.rationale));
      appendEvidenceRefs(gCard, gOpp.source_ids, refs);
      oppGrid.append(gCard);
    }
    oppSub.append(oppGrid);
    card.append(oppSub);
  }

  if (Array.isArray(section.assumptions_and_limitations) && section.assumptions_and_limitations.length > 0) {
    const limSub = el("div", "tp-subsection");
    appendLabeledList(limSub, "Market Analysis Assumptions & Limitations", section.assumptions_and_limitations);
    card.append(limSub);
  }

  if (Array.isArray(section.canonical_source_ids) && section.canonical_source_ids.length > 0) {
    const refsSub = el("div", "tp-subsection");
    refsSub.append(el("p", "orchestration-field-label", "Attributed Canonical Sources"));
    appendEvidenceRefs(refsSub, section.canonical_source_ids, refs);
    card.append(refsSub);
  }

  return card;
}

// ===========================================================================
// 03 — COMPETITIVE ASSESSMENT
// ===========================================================================
const COMPETITOR_CLASS_LABELS = Object.freeze({
  direct: ["Direct Competitor", "danger"],
  indirect: ["Indirect Alternative", "warn"],
  substitute: ["Substitute / Workaround", "neutral"],
  potential_entrant: ["Potential Entrant", "model"],
});

export function renderCompetitiveAssessmentSection(
  competitive,
  { onJumpToEvidence = null, evidenceOptions = {} } = {},
) {
  const section = competitive || {};
  const refs = researchRefOptions(onJumpToEvidence, evidenceOptions);
  const card = createSectionShell(
    "agent-competitors",
    "03",
    "PHASE 1 RESEARCH",
    "Competitive Landscape",
    section.execution_status,
    section.availability,
    "Profiles validated competitors, official vs representative links, attributed claims vs model inferences, and uncovered gaps.",
    { icon: "03" },
  );

  const compCount = Array.isArray(section.competitors) ? section.competitors.length : 0;
  const altCount = Array.isArray(section.candidate_alternatives)
    ? section.candidate_alternatives.length
    : 0;
  const gapCount = Array.isArray(section.market_gaps) ? section.market_gaps.length : 0;
  const compSummary = renderAgentSummary({
    kicker: "Agent 03 · Competitive Landscape Takeaway",
    headline:
      compCount > 0
        ? `Identified ${compCount} verified competitor profile(s)${altCount ? ` and ${altCount} unverified alternative(s)` : ""}.`
        : altCount > 0
          ? `No verified profiles met strict offering attribution; ${altCount} unverified alternative(s) retained.`
          : "No verified competitor profiles were established from retrieved sources.",
    body: section.competitive_positioning_summary || "",
    kpis: [
      { label: "Verified Profiles", value: String(compCount) },
      { label: "Unverified Leads", value: String(altCount) },
      { label: "Market Gaps", value: String(gapCount) },
      { label: "Evidence Status", value: formatLabel(section.evidence_status || "unavailable") },
    ],
  });
  if (compSummary) card.append(compSummary);

  const metaBadges = el("div", "tp-badge-row");
  if (section.search_status) {
    metaBadges.append(
      createBadge(`Search: ${formatLabel(section.search_status)}`, statusBadgeVariant(section.search_status)),
    );
  }
  if (section.evidence_status) {
    metaBadges.append(
      createBadge(`Evidence: ${formatLabel(section.evidence_status)}`, statusBadgeVariant(section.evidence_status)),
    );
  }
  if (typeof section.unsupported_claims_count === "number" && section.unsupported_claims_count > 0) {
    metaBadges.append(
      createBadge(`${section.unsupported_claims_count} unsupported claims stripped`, "warn"),
    );
  }
  if (metaBadges.childElementCount) card.append(metaBadges);

  appendUnavailableBanner(
    card,
    "Competitive intelligence coverage",
    section.availability,
    section.search_and_evidence_limitations,
  );

  if (section.competitive_positioning_summary) {
    const posBox = el("div", "tp-callout tp-callout-info");
    posBox.append(el("strong", "", "Competitive Positioning Summary "));
    posBox.append(createEpistemicBadge("inference"));
    posBox.append(el("p", "", section.competitive_positioning_summary));
    card.append(posBox);
  }

  if (section.classification_notes) {
    appendField(card, "Classification Methodology Note", section.classification_notes);
  }

  // Competitor Profiles
  const profilesSub = el("div", "tp-subsection");
  const compList = Array.isArray(section.competitors) ? section.competitors : [];
  profilesSub.append(
    el("h4", "tp-subsection-title", `Competitor Profiles (${compList.length})`),
  );

  if (compList.length === 0) {
    profilesSub.append(
      el(
        "p",
        "empty-note",
        "No verified competitor profiles met evidence grounding thresholds for this run.",
      ),
    );
  } else {
    const grid = el("div", "tp-grid-two");
    for (const comp of compList) {
      const cCard = el("article", "tp-subcard");
      const top = el("div", "tp-badge-row");
      top.append(el("h4", "", comp.name || "Unnamed Competitor"));
      top.append(createBadge("Verified", "succeeded"));
      const [clsLabel, clsVariant] = COMPETITOR_CLASS_LABELS[comp.classification || comp.competitor_type] || [
        formatLabel(comp.classification || comp.competitor_type || "unknown"),
        "neutral",
      ];
      top.append(createBadge(clsLabel, clsVariant === "danger" ? "missing" : clsVariant));
      cCard.append(top);

      if (comp.description) {
        cCard.append(el("p", "swot-finding-detail", comp.description));
      }

      if (comp.official_url) {
        const officialRow = el("div", "orchestration-field");
        officialRow.append(el("span", "orchestration-field-label", "Official Website (Source-Attributed)"));
        officialRow.append(createExternalLink(comp.official_url, comp.official_url, "source-url"));
        cCard.append(officialRow);
      }
      if (comp.url && comp.url !== comp.official_url) {
        const repRow = el("div", "orchestration-field");
        repRow.append(el("span", "orchestration-field-label", "Representative Evidence URL"));
        repRow.append(createExternalLink(comp.url, comp.url, "source-url"));
        cCard.append(repRow);
      }
      appendField(cCard, "Domain", comp.domain);
      appendField(cCard, "Target Segment", comp.target_segment);
      appendField(cCard, "Pricing Summary", comp.pricing_summary);
      appendLabeledList(cCard, "Offerings", comp.offerings);
      appendLabeledList(cCard, "Strengths", comp.strengths);
      appendLabeledList(cCard, "Weaknesses", comp.weaknesses);

      // Attributed Claims
      if (Array.isArray(comp.claims) && comp.claims.length > 0) {
        const claimsWrap = el("div", "agent3-labeled-list");
        const cHead = el("div", "tp-badge-row");
        cHead.append(el("span", "orchestration-field-label", "Source-Attributed Claims"));
        cHead.append(createEpistemicBadge("source_attributed"));
        claimsWrap.append(cHead);
        for (const claim of comp.claims) {
          const item = el("div", "swot-finding-item");
          item.append(el("p", "swot-finding-text", claim.claim || ""));
          if (claim.field) appendField(item, "Attribute", formatLabel(claim.field));
          if (claim.source_snippet) appendField(item, "Source Excerpt", claim.source_snippet);
          appendEvidenceRefs(item, claim.source_ids, refs);
          claimsWrap.append(item);
        }
        cCard.append(claimsWrap);
      }

      // Analytical Inferences
      if (Array.isArray(comp.inferences) && comp.inferences.length > 0) {
        const infWrap = el("div", "agent3-labeled-list");
        const iHead = el("div", "tp-badge-row");
        iHead.append(el("span", "orchestration-field-label", "Analytical Inferences"));
        iHead.append(createEpistemicBadge("inference"));
        infWrap.append(iHead);
        for (const inf of comp.inferences) {
          const item = el("div", "swot-finding-item");
          item.append(el("p", "swot-finding-text", inf.inference || ""));
          if (inf.basis) appendField(item, "Basis", inf.basis);
          appendEvidenceRefs(item, inf.source_ids, refs);
          infWrap.append(item);
        }
        cCard.append(infWrap);
      }

      if (Array.isArray(comp.unavailable_fields) && comp.unavailable_fields.length > 0) {
        appendField(
          cCard,
          "Unavailable Details",
          comp.unavailable_fields.map(formatLabel).join(", "),
        );
      }

      if (Array.isArray(comp.source_ids) && comp.source_ids.length > 0) {
        appendEvidenceRefs(cCard, comp.source_ids, refs);
      }
      grid.append(cCard);
    }
    profilesSub.append(grid);
  }
  card.append(profilesSub);

  // Possible Alternatives / Inferred Competitors (kept strictly separate from confirmed profiles)
  const altList = Array.isArray(section.candidate_alternatives)
    ? section.candidate_alternatives
    : Array.isArray(section.raw_output?.candidate_alternatives)
      ? section.raw_output.candidate_alternatives
      : [];
  if (altList.length > 0) {
    const altSub = el("div", "tp-subsection");
    altSub.append(
      el(
        "h4",
        "tp-subsection-title",
        `Potential Competitors & Adjacent Alternatives (${altList.length})`,
      ),
    );
    altSub.append(
      el(
        "p",
        "tp-section-lead",
        "Relevant candidates discovered in retrieved sources without full verbatim offering verification; displayed separately from verified competitors.",
      ),
    );
    const altGrid = el("div", "tp-grid-two");
    for (const alt of altList) {
      const aCard = el("article", "tp-subcard");
      const aTop = el("div", "tp-badge-row");
      aTop.append(el("h4", "", alt.name || "Unnamed Candidate"));
      const cat =
        alt.candidate_category ||
        (alt.competitor_type === "indirect" || alt.competitor_type === "substitute"
          ? "adjacent"
          : "potential");
      aTop.append(
        createBadge(
          cat === "adjacent" ? "Adjacent Alternative" : "Potential Competitor",
          cat === "adjacent" ? "neutral" : "warn",
        ),
      );
      if (alt.competitor_type && alt.competitor_type !== "unknown") {
        aTop.append(createBadge(formatLabel(alt.competitor_type), "neutral"));
      }
      const clsStr = alt.evidence_classification || "inferred";
      aTop.append(createBadge(formatLabel(clsStr), clsStr === "partially_supported" ? "warn" : "neutral"));
      aCard.append(aTop);
      if (alt.website) {
        const siteRow = el("div", "orchestration-field");
        siteRow.append(el("span", "orchestration-field-label", "Website"));
        siteRow.append(createExternalLink(alt.website, alt.website, "source-url"));
        aCard.append(siteRow);
      }
      if (alt.classification_basis) {
        appendField(aCard, "Product / Market Overlap & Basis", alt.classification_basis);
      }
      if (Array.isArray(alt.verification_limitations) && alt.verification_limitations.length > 0) {
        appendLabeledList(aCard, "Verification Limitations", alt.verification_limitations);
      } else if (alt.retention_reason) {
        appendField(aCard, "Verification Limitation", formatLabel(alt.retention_reason));
      }
      if (alt.supporting_excerpt) {
        appendField(aCard, "Supporting Excerpt", alt.supporting_excerpt);
      }
      if (Array.isArray(alt.source_urls) && alt.source_urls.length > 0) {
        const urlRow = el("div", "orchestration-field");
        urlRow.append(el("span", "orchestration-field-label", "Source Links"));
        for (const srcUrl of alt.source_urls) {
          urlRow.append(createExternalLink(srcUrl, srcUrl, "source-url"));
        }
        aCard.append(urlRow);
      }
      if (Array.isArray(alt.source_ids) && alt.source_ids.length > 0) {
        appendEvidenceRefs(aCard, alt.source_ids, refs);
      }
      altGrid.append(aCard);
    }
    altSub.append(altGrid);
    card.append(altSub);
  }

  // Market Gaps & Attributed Gap Claims
  const hasGaps = Array.isArray(section.market_gaps) && section.market_gaps.length > 0;
  const hasGapClaims = Array.isArray(section.market_gap_claims) && section.market_gap_claims.length > 0;
  if (hasGaps || hasGapClaims) {
    const gapSub = el("div", "tp-subsection");
    gapSub.append(el("h4", "tp-subsection-title", "Observed Market Gaps"));
    if (hasGaps) appendList(gapSub, section.market_gaps);
    for (const gc of section.market_gap_claims || []) {
      const item = el("div", "swot-finding-item");
      item.style.marginTop = "8px";
      item.append(el("p", "swot-finding-text", gc.claim || ""));
      if (gc.source_snippet) appendField(item, "Excerpt", gc.source_snippet);
      appendEvidenceRefs(item, gc.source_ids, refs);
      gapSub.append(item);
    }
    card.append(gapSub);
  }

  if (Array.isArray(section.unavailable_information) && section.unavailable_information.length > 0) {
    const uSub = el("div", "tp-subsection");
    appendLabeledList(uSub, "Unavailable Competitive Information", section.unavailable_information);
    card.append(uSub);
  }

  if (Array.isArray(section.canonical_source_ids) && section.canonical_source_ids.length > 0) {
    const refsSub = el("div", "tp-subsection");
    refsSub.append(el("p", "orchestration-field-label", "Attributed Canonical Sources"));
    appendEvidenceRefs(refsSub, section.canonical_source_ids, refs);
    card.append(refsSub);
  }

  if (typeof section.raw_output?.execution_metadata?.llm_calls === "object") {
    formatScore(null); // Keep dom import lean without unused-lint noise
  }

  return card;
}
