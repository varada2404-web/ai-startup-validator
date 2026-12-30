/**
 * Master orchestrator renderer for FinalEvaluationResponse (POST /api/v2/evaluations).
 * Composes all 11 backend response sections into an editorial decision brief:
 *   1. Evaluation Metadata Strip
 *   2. Executive Overview (qualitative only — no synthetic viability score)
 *   3–5. Phase 1 Research Sections (Idea, Market, Competitors via render_research.js)
 *   6–8. Phase 2 Strategic Sections (SWOT/Risk, MVP, GTM via render_strategy.js)
 *   9. Cross-Agent Consistency
 *   10. Evidence & Confidence Library
 *   11. Execution & Limitations Diagnostics
 */

import {
  appendEvidenceRefs,
  appendField,
  appendLabeledList,
  appendList,
  clearChildren,
  createBadge,
  createEpistemicBadge,
  createExternalLink,
  createInteractiveClassificationBadge,
  el,
  formatErrorMessage,
  formatLabel,
  formatScore,
  formatTimestamp,
  safeAddListener,
  safeSetAttr,
  statusBadgeVariant,
  statusDisplayLabel,
} from "./dom.js";
import {
  renderCompetitiveAssessmentSection,
  renderIdeaResearchSection,
  renderMarketAssessmentSection,
} from "./render_research.js";
import {
  renderGtmSection,
  renderMvpSection,
  renderSwotRiskSection,
} from "./render_strategy.js";
import { renderAdvisorSection } from "./advisor.js";
import {
  closeExecutiveReportModal,
  openExecutiveReportModal,
  renderExportReportSection,
} from "./render_pdf_report.js";
import {
  closeEvidenceDrawer,
  createEvidenceCatalog,
  openEvidenceDrawer,
  renderStatusBadge,
} from "./ui_components.js";

const NAV_TABS = Object.freeze([
  ["all", "Full Evaluation"],
  ["overview", "Overview"],
  ["idea", "Concept Brief"],
  ["market", "Market Opportunity"],
  ["competitors", "Competitive Landscape"],
  ["swot", "Risks & SWOT"],
  ["mvp", "MVP Roadmap"],
  ["gtm", "Go-to-Market"],
  ["advisor", "AI Advisor"],
  ["export", "Executive Report"],
  ["evidence", "Evidence Library"],
  ["consistency", "Consistency"],
  ["diagnostics", "Diagnostics"],
]);

function createEvidenceResolvers(evidenceSection, { onJumpToEvidence = null } = {}) {
  const catalog = createEvidenceCatalog(evidenceSection);
  return {
    resolveSourceId: (id) =>
      catalog.byCanonicalId.has(id) ? id : catalog.originalToCanonical.get(id) || null,
    resolveClaimId: (id) => (catalog.claimsById.has(id) ? id : null),
    resolveSourceRecord: catalog.resolveSourceRecord,
    onOpenEvidence: (record, requestedId) =>
      openEvidenceDrawer(record, { requestedId, onJumpToEvidence }),
  };
}

// ---------------------------------------------------------------------------
// 1. Metadata Strip
// ---------------------------------------------------------------------------
export function renderEvaluationMetadataStrip(container, metadata) {
  if (!container) return;
  clearChildren(container);
  if (!metadata) {
    container.hidden = true;
    return;
  }
  container.hidden = false;
  container.className = "tp-meta-strip pc-meta-subtitle";

  const generatedText = formatTimestamp(metadata.generated_at);
  container.append(el("span", "", `Generated ${generatedText}`));
  container.append(el("span", "pc-meta-subtitle-sep", "·"));
  container.append(renderStatusBadge(metadata.overall_workflow_status, "Status"));
  if (metadata.completeness) {
    container.append(el("span", "pc-meta-subtitle-sep", "·"));
    container.append(el("span", "", `Completeness: ${formatLabel(metadata.completeness)}`));
  }
}

// ---------------------------------------------------------------------------
// 2. Executive Overview
// ---------------------------------------------------------------------------
function renderExecutiveOverviewSection(response) {
  const exec = response.executive_summary || {};
  const meta = response.metadata || {};
  const card = el("section", "report-section-card");
  card.id = "executive-overview";

  const header = el("div", "report-section-header");
  const titleWrap = el("div", "report-section-title-wrap");
  titleWrap.append(el("span", "tp-phase-kicker", "EXECUTIVE OVERVIEW · CONSOLIDATED DECISION BRIEF"));
  titleWrap.append(el("h3", "report-section-title", "Executive Summary & Strategic Snapshot"));
  header.append(titleWrap);

  const badges = el("div", "tp-badge-row");
  badges.append(
    createBadge(
      `Workflow: ${statusDisplayLabel(meta.overall_workflow_status)}`,
      statusBadgeVariant(meta.overall_workflow_status),
    ),
  );
  if (meta.completeness) {
    badges.append(createBadge(`Completeness: ${formatLabel(meta.completeness)}`, statusBadgeVariant(meta.completeness)));
  }
  header.append(badges);
  card.append(header);

  const noScoreBanner = el("div", "tp-callout tp-callout-info");
  noScoreBanner.append(
    el(
      "strong",
      "",
      "Qualitative Decision Brief (No Predictive Viability Score): ",
    ),
  );
  noScoreBanner.append(
    el(
      "span",
      "",
      exec.epistemic_note ||
        "PitchCheck intentionally avoids speculative numeric viability scores. Cited external evidence is separated from derived estimates, analytical syntheses, and unverified assumptions.",
    ),
  );
  card.append(noScoreBanner);

  // Core narrative blocks
  const narrativeGrid = el("div", "tp-grid-two");
  narrativeGrid.style.marginTop = "14px";
  const blocks = [
    ["Startup Proposal", exec.startup_proposal],
    ["Market Opportunity", exec.market_opportunity],
    ["Main Customer Problem", exec.main_customer_problem],
    ["Competitive Context", exec.competitive_context],
    ["Strategic Direction", exec.strategic_direction],
  ];
  for (const [label, text] of blocks) {
    const bCard = el("div", "tp-subcard");
    bCard.append(el("h4", "", label));
    bCard.append(el("p", "swot-finding-detail", text || "Insufficient data returned for this summary field."));
    narrativeGrid.append(bCard);
  }
  card.append(narrativeGrid);

  // Six-Agent Completion Matrix
  const matrixSub = el("div", "tp-subsection");
  matrixSub.append(el("h4", "tp-subsection-title", "Six-Agent Output & Execution Summary"));
  const matrixGrid = el("div", "tp-grid-three");
  const summaries = [
    ["01 Idea Research", response.idea_research],
    ["02 Market Assessment", response.market_assessment],
    ["03 Competitive Landscape", response.competitive_assessment],
    ["04 SWOT & Risk", response.swot_risk_assessment],
    ["05 MVP Plan", response.mvp_recommendation],
    ["06 Go-to-Market", response.gtm_strategy],
  ];
  for (const [title, section] of summaries) {
    const mCard = el("div", "tp-subcard");
    mCard.append(el("h4", "", title));
    const bRow = el("div", "tp-badge-row");
    bRow.append(renderStatusBadge(section?.execution_status || "pending", "Exec"));
    bRow.append(renderStatusBadge(section?.availability || "unavailable", "Output"));
    mCard.append(bRow);
    matrixGrid.append(mCard);
  }
  matrixSub.append(matrixGrid);
  card.append(matrixSub);

  // Supported Findings vs Strategic Interpretations vs Key Uncertainties
  const epSub = el("div", "tp-subsection");
  const epGrid = el("div", "tp-grid-three");

  const supCard = el("div", "tp-subcard");
  const supHead = el("div", "tp-badge-row");
  supHead.append(el("h4", "", "Source-Supported Findings"));
  supHead.append(createEpistemicBadge("source_attributed"));
  supCard.append(supHead);
  if (Array.isArray(exec.supported_findings) && exec.supported_findings.length > 0) {
    appendList(supCard, exec.supported_findings);
  } else {
    supCard.append(el("p", "empty-note", "No cross-section supported findings compiled."));
  }

  const intCard = el("div", "tp-subcard");
  const intHead = el("div", "tp-badge-row");
  intHead.append(el("h4", "", "Strategic Interpretations"));
  intHead.append(createEpistemicBadge("analytical_synthesis"));
  intCard.append(intHead);
  if (Array.isArray(exec.strategic_interpretations) && exec.strategic_interpretations.length > 0) {
    appendList(intCard, exec.strategic_interpretations);
  } else {
    intCard.append(el("p", "empty-note", "No strategic interpretations compiled."));
  }

  const uncCard = el("div", "tp-subcard");
  const uncHead = el("div", "tp-badge-row");
  uncHead.append(el("h4", "", "Key Uncertainties"));
  uncHead.append(createEpistemicBadge("insufficient_evidence"));
  uncCard.append(uncHead);
  if (Array.isArray(exec.key_uncertainties) && exec.key_uncertainties.length > 0) {
    appendList(uncCard, exec.key_uncertainties);
  } else {
    uncCard.append(el("p", "empty-note", "No major uncertainties listed."));
  }

  epGrid.append(supCard, intCard, uncCard);
  epSub.append(epGrid);
  card.append(epSub);

  return card;
}

// ---------------------------------------------------------------------------
// 9. Cross-Agent Consistency
// ---------------------------------------------------------------------------
function renderCrossAgentConsistencySection(
  consistency,
  { onJumpToEvidence = null, evidenceOptions = {} } = {},
) {
  const cc = consistency || {};
  const card = el("section", "report-section-card");
  card.id = "cross-agent-consistency";

  const header = el("div", "report-section-header");
  const titleWrap = el("div", "report-section-title-wrap");
  titleWrap.append(el("span", "tp-phase-kicker", "SECTION 09 · DETERMINISTIC AUDIT"));
  titleWrap.append(el("h3", "report-section-title", "Cross-Agent Consistency & Alignment"));
  titleWrap.append(
    el(
      "p",
      "tp-section-lead",
      "Verifies coherence across customer segments, geographies, pricing assumptions, market sizing, and strategic recommendations.",
    ),
  );
  header.append(titleWrap);
  card.append(header);

  // Classification counts
  const counts = cc.counts_by_classification || {};
  if (Object.keys(counts).length > 0) {
    const countRow = el("div", "tp-badge-row");
    for (const [cls, count] of Object.entries(counts)) {
      countRow.append(createBadge(`${formatLabel(cls)}: ${count}`, statusBadgeVariant(cls)));
    }
    card.append(countRow);
  }

  if (Array.isArray(cc.comparisons_performed) && cc.comparisons_performed.length > 0) {
    const compSub = el("div", "tp-subsection");
    appendLabeledList(compSub, "Comparisons Performed", cc.comparisons_performed);
    card.append(compSub);
  }

  const issues = Array.isArray(cc.issues) ? cc.issues : [];
  const issueSub = el("div", "tp-subsection");
  issueSub.append(el("h4", "tp-subsection-title", `Detected Consistency Issues (${issues.length})`));
  if (issues.length === 0) {
    issueSub.append(el("p", "empty-note", "No cross-agent conflicts or unsupported mismatches detected."));
  } else {
    const grid = el("div", "tp-grid-two");
    for (const issue of issues) {
      const iCard = el("article", "tp-subcard");
      const top = el("div", "tp-badge-row");
      if (issue.issue_id) top.append(createBadge(issue.issue_id, "neutral"));
      if (issue.classification) {
        top.append(createBadge(formatLabel(issue.classification), statusBadgeVariant(issue.classification)));
      }
      if (issue.severity) top.append(createBadge(`Severity: ${formatLabel(issue.severity)}`, statusBadgeVariant(issue.severity)));
      if (issue.resolution_status) top.append(createBadge(formatLabel(issue.resolution_status), "model"));
      iCard.append(top);
      iCard.append(el("h4", "", formatLabel(issue.category || "Consistency Check")));
      iCard.append(el("p", "swot-finding-detail", issue.description || ""));
      if (Array.isArray(issue.agents_involved) && issue.agents_involved.length > 0) {
        appendField(iCard, "Agents Involved", issue.agents_involved.map(formatLabel).join(", "));
      }
      if (Array.isArray(issue.finding_references) && issue.finding_references.length > 0) {
        appendField(iCard, "Finding References", issue.finding_references.join(", "));
      }
      appendField(iCard, "Uncertainty Explanation", issue.uncertainty_explanation);
      appendEvidenceRefs(iCard, issue.evidence_references, {
        ...evidenceOptions,
        onJump: onJumpToEvidence,
      });
      grid.append(iCard);
    }
    issueSub.append(grid);
  }
  card.append(issueSub);

  const undet = Array.isArray(cc.undetermined_comparisons) ? cc.undetermined_comparisons : [];
  if (undet.length > 0) {
    const uSub = el("div", "tp-subsection");
    uSub.append(el("h4", "tp-subsection-title", `Undetermined Comparisons (${undet.length})`));
    const grid = el("div", "tp-grid-two");
    for (const u of undet) {
      const uCard = el("div", "tp-subcard");
      uCard.append(el("h4", "", formatLabel(u.category || "Undetermined Check")));
      if (Array.isArray(u.agents_involved) && u.agents_involved.length > 0) {
        appendField(uCard, "Agents", u.agents_involved.map(formatLabel).join(", "));
      }
      appendField(uCard, "Reason", u.reason);
      grid.append(uCard);
    }
    uSub.append(grid);
    card.append(uSub);
  }

  return card;
}

// ---------------------------------------------------------------------------
// 10. Evidence & Confidence Library
// ---------------------------------------------------------------------------
function renderEvidenceConfidenceSection(
  evidenceSection,
  { marketAssessment = null, onJumpToEvidence = null, evidenceOptions = null } = {},
) {
  const ec = evidenceSection || {};
  const resolvedEvidenceOptions = {
    ...(evidenceOptions || createEvidenceResolvers(ec)),
    onJump: onJumpToEvidence,
  };
  const card = el("section", "report-section-card");
  card.id = "evidence-confidence";

  const header = el("div", "report-section-header");
  const titleWrap = el("div", "report-section-title-wrap");
  titleWrap.append(el("span", "tp-phase-kicker", "SECTION 10 · CANONICAL PROVENANCE & CONFIDENCE"));
  titleWrap.append(el("h3", "report-section-title", "Evidence Library & Confidence Audit"));
  titleWrap.append(
    el(
      "p",
      "tp-section-lead",
      "Deduplicated canonical source registry, extracted claims and numeric facts, rejected ungrounded findings, and per-agent native confidence assessments.",
    ),
  );
  header.append(titleWrap);
  card.append(header);

  // Qualitative & Per-Agent Confidence
  if (ec.qualitative_confidence) {
    const qc = ec.qualitative_confidence;
    const qcBox = el("div", "tp-subcard");
    const qHead = el("div", "tp-badge-row");
    qHead.append(el("h4", "", "Qualitative Evidence Confidence Summary"));
    if (qc.level) {
      const confidenceStatus = {
        high: "succeeded",
        moderate_with_caveats: "partial",
        low: "failed",
        unavailable: "waiting",
      }[qc.level] || "partial";
      qHead.append(createBadge(`Level: ${formatLabel(qc.level)}`, statusBadgeVariant(confidenceStatus)));
    }
    qcBox.append(qHead);
    appendField(qcBox, "Rationale", qc.rationale);
    appendField(qcBox, "Aggregation Note", qc.aggregation_note);
    if (Array.isArray(qc.key_limitations) && qc.key_limitations.length > 0) {
      appendField(qcBox, "Key Limitations", qc.key_limitations);
    }
    card.append(qcBox);
  }

  if (Array.isArray(ec.per_agent_confidence) && ec.per_agent_confidence.length > 0) {
    const paSub = el("div", "tp-subsection");
    paSub.append(el("h4", "tp-subsection-title", "Per-Agent Native Confidence & Epistemic Distribution"));
    const grid = el("div", "tp-grid-three");
    for (const entry of ec.per_agent_confidence) {
      const pCard = el("div", "tp-subcard");
      pCard.append(el("h4", "", formatLabel(entry.agent || "Agent")));
      appendField(pCard, "Native Metric", entry.native_metric_name);
      appendField(pCard, "Native Value", entry.native_value);
      appendField(pCard, "Scale", entry.scale_description);
      appendField(pCard, "Availability", entry.availability);
      grid.append(pCard);
    }
    paSub.append(grid);
    if (ec.epistemic_distribution && Object.keys(ec.epistemic_distribution).length > 0) {
      const distRow = el("div", "tp-badge-row");
      distRow.style.marginTop = "12px";
      for (const [k, v] of Object.entries(ec.epistemic_distribution)) {
        distRow.append(createBadge(`${formatLabel(k)}: ${v}`, "neutral"));
      }
      paSub.append(distRow);
    }
    card.append(paSub);
  }

  // Canonical Sources
  const sources = Array.isArray(ec.canonical_sources) ? ec.canonical_sources : [];
  const srcSub = el("div", "tp-subsection");
  srcSub.append(el("h4", "tp-subsection-title", `Canonical Sources (${sources.length})`));
  if (sources.length === 0) {
    srcSub.append(el("p", "empty-note", "No canonical external sources recorded for this evaluation."));
  } else {
    const grid = el("div", "tp-grid-two");
    for (const src of sources) {
      const srcId = src.canonical_source_id || src.source_id || "SRC";
      const sCard = el("article", "tp-subcard");
      sCard.id = `eval-source-${encodeURIComponent(srcId)}`;
      const top = el("div", "tp-badge-row");
      top.append(createBadge(srcId, "user"));
      if (src.domain) top.append(createBadge(src.domain, "neutral"));
      if (src.published_date) top.append(createBadge(src.published_date, "neutral"));
      if (src.reliability) top.append(createBadge(`Reliability: ${formatLabel(src.reliability)}`, "model"));
      sCard.append(top);
      sCard.append(el("h4", "", src.title || src.url || srcId));
      const sourceUrl = src.canonical_url || src.url;
      if (sourceUrl) {
        sCard.append(createExternalLink(sourceUrl, sourceUrl, "source-url"));
      }
      if (src.publisher) appendField(sCard, "Publisher", src.publisher);
      if (Array.isArray(src.snippets) && src.snippets.length > 0) {
        const snippets = src.snippets.map((snippet) => `${snippet.agent || "Source"}: ${snippet.text || ""}${snippet.is_truncated ? " (excerpt truncated)" : ""}`);
        appendLabeledList(sCard, "Retrieved excerpts", snippets);
      }
      if (Array.isArray(src.origins) && src.origins.length > 0) {
        const originNotes = src.origins.map((origin) => {
          const details = [
            origin.agent,
            origin.original_source_id,
            ...(Array.isArray(origin.categories) && origin.categories.length
              ? [`Categories: ${origin.categories.join(", ")}`]
              : []),
            ...(Array.isArray(origin.queries) && origin.queries.length
              ? [`Queries: ${origin.queries.join("; ")}`]
              : []),
          ].filter(Boolean);
          return details.join(" · ");
        });
        appendLabeledList(sCard, "Provenance", originNotes);
      }
      if (src.duplicate_count > 0) appendField(sCard, "Merged duplicate records", src.duplicate_count);
      if (Array.isArray(src.contributing_agents) && src.contributing_agents.length > 0) {
        appendField(sCard, "Contributing Agents", src.contributing_agents.map(formatLabel).join(", "));
      }
      grid.append(sCard);
    }
    srcSub.append(grid);
  }
  card.append(srcSub);

  // Original ID Mappings
  const sourceMappings = ec.original_source_id_mappings && typeof ec.original_source_id_mappings === "object" && !Array.isArray(ec.original_source_id_mappings)
    ? Object.entries(ec.original_source_id_mappings).filter(([originalId, canonicalId]) => typeof originalId === "string" && originalId.trim() && typeof canonicalId === "string" && canonicalId.trim())
    : [];
  if (sourceMappings.length > 0) {
    const mapSub = el("div", "tp-subsection");
    mapSub.append(el("h4", "tp-subsection-title", "Original Source ID Mappings"));
    const wrap = el("div", "tp-table-wrap");
    const table = el("table", "tp-table");
    const thead = el("thead");
    const hr = el("tr");
    for (const h of ["Origin", "Original ID", "Canonical ID"]) hr.append(el("th", "", h));
    thead.append(hr);
    table.append(thead);
    const tbody = el("tbody");
    for (const [originalId, canonicalId] of sourceMappings) {
      const tr = el("tr");
      tr.append(
        el("td", "", originalId.split(":")[0] || "—"),
        el("td", "", originalId),
        el("td", "", canonicalId),
      );
      tbody.append(tr);
    }
    table.append(tbody);
    wrap.append(table);
    mapSub.append(wrap);
    card.append(mapSub);
  }

  // Canonical Claims & Numeric Facts
  if (Array.isArray(ec.canonical_claims) && ec.canonical_claims.length > 0) {
    const clSub = el("div", "tp-subsection");
    clSub.append(el("h4", "tp-subsection-title", `Canonical Claims (${ec.canonical_claims.length})`));
    const grid = el("div", "tp-grid-two");
    for (const cl of ec.canonical_claims) {
      const cCard = el("div", "tp-subcard");
      if (cl.claim_id) cCard.id = `eval-claim-${encodeURIComponent(cl.claim_id)}`;
      const top = el("div", "tp-badge-row");
      if (cl.claim_id) top.append(createBadge(cl.claim_id, "neutral"));
      if (cl.epistemic_type) top.append(createEpistemicBadge(cl.epistemic_type));
      cCard.append(top);
      cCard.append(el("p", "swot-finding-text", cl.text || cl.claim || cl.statement || ""));
      appendField(cCard, "Subject", cl.subject);
      appendField(cCard, "Geography", cl.geography);
      appendField(cCard, "Reporting period", cl.reporting_period);
      if (cl.inference_basis) appendField(cCard, "Inference basis", cl.inference_basis);
      appendLabeledList(cCard, "Assumptions", cl.assumptions);
      if (Array.isArray(cl.supporting_excerpts) && cl.supporting_excerpts.length > 0) {
        appendLabeledList(cCard, "Supporting excerpts", cl.supporting_excerpts.map((ref) => `${ref.source_title || ref.canonical_source_id}: ${ref.excerpt || ""}`));
      }
      appendEvidenceRefs(cCard, cl.canonical_source_ids || cl.source_ids, resolvedEvidenceOptions);
      grid.append(cCard);
    }
    clSub.append(grid);
    card.append(clSub);
  }

  if (Array.isArray(ec.numeric_facts) && ec.numeric_facts.length > 0) {
    const nfSub = el("div", "tp-subsection");
    nfSub.append(el("h4", "tp-subsection-title", `Aggregated Numeric Facts (${ec.numeric_facts.length})`));
    const wrap = el("div", "tp-table-wrap");
    const table = el("table", "tp-table");
    const thead = el("thead");
    const hr = el("tr");
    for (const h of ["Metric", "Value", "Normalized Value", "Unit", "Currency", "Geography", "Period", "Canonical Source", "Original Source", "Originating Agent", "Claim", "Source Excerpt"]) {
      hr.append(el("th", "", h));
    }
    thead.append(hr);
    table.append(thead);
    const tbody = el("tbody");
    for (const nf of ec.numeric_facts) {
      const record = nf && typeof nf === "object" && !Array.isArray(nf) ? nf : {};
      const fact = record.fact && typeof record.fact === "object" && !Array.isArray(record.fact)
        ? record.fact
        : {};
      const cellText = (value) => {
        if (typeof value === "number") return Number.isFinite(value) ? String(value) : "—";
        if (typeof value === "string" && value.trim()) return value.trim();
        return "—";
      };
      const year = cellText(fact.year);
      const forecastPeriod = cellText(fact.forecast_period);
      const period = [year, forecastPeriod].filter((value) => value !== "—").join(" · ") || "—";
      const tr = el("tr");
      const evidenceCell = el("td");
      const sourceRefs = [nf.canonical_source_id, nf.original_source_id].filter(
        (id, index, values) => typeof id === "string" && id && values.indexOf(id) === index,
      );
      const claimRefs = typeof nf.claim_id === "string" && nf.claim_id ? [nf.claim_id] : [];
      if (sourceRefs.length || claimRefs.length) {
        appendEvidenceRefs(evidenceCell, {
          canonical_source_ids: typeof nf.canonical_source_id === "string" && nf.canonical_source_id
            ? [nf.canonical_source_id]
            : [],
          original_source_ids: typeof nf.original_source_id === "string" && nf.original_source_id
            ? [nf.original_source_id]
            : [],
          claim_ids: claimRefs,
        }, resolvedEvidenceOptions);
      } else {
        evidenceCell.textContent = "No source or claim reference provided.";
      }
      tr.append(
        el("td", "", typeof fact.metric_type === "string" && fact.metric_type.trim() ? formatLabel(fact.metric_type) : "Metric"),
        el("td", "", cellText(fact.value)),
        el("td", "", cellText(fact.normalized_value)),
        el("td", "", cellText(fact.unit)),
        el("td", "", cellText(fact.currency)),
        el("td", "", cellText(fact.geography)),
        el("td", "", period),
        el("td", "", cellText(record.canonical_source_id)),
        el("td", "", cellText(record.original_source_id)),
        el("td", "", cellText(record.originating_agent)),
        el("td", "", cellText(record.claim_id)),
        el("td", "", cellText(fact.raw_excerpt)),
      );
      tbody.append(tr);
    }
    table.append(tbody);
    wrap.append(table);
    nfSub.append(wrap);
    card.append(nfSub);
  }

  // Provenance Safeguards: Conflicts, Invalid Refs, Rejected Strategic Findings, Coverage Limitations
  const hasSafeguards =
    (ec.unresolved_evidence_conflicts && ec.unresolved_evidence_conflicts.length > 0) ||
    (ec.unknown_or_invalid_references && ec.unknown_or_invalid_references.length > 0) ||
    (ec.rejected_strategic_findings && ec.rejected_strategic_findings.length > 0) ||
    (ec.evidence_coverage_limitations && ec.evidence_coverage_limitations.length > 0);

  if (hasSafeguards) {
    const sgSub = el("div", "tp-subsection");
    sgSub.append(el("h4", "tp-subsection-title", "Provenance Audit & Rejected Findings"));

    if (Array.isArray(ec.rejected_strategic_findings) && ec.rejected_strategic_findings.length > 0) {
      const rejBox = el("div", "tp-callout tp-callout-danger");
      rejBox.append(
        el(
          "strong",
          "",
          `Rejected Strategic Findings (${ec.rejected_strategic_findings.length}) — Excluded for Unverified References`,
        ),
      );
      const ul = el("ul", "editorial-list");
      for (const rf of ec.rejected_strategic_findings) {
        if (typeof rf === "string") ul.append(el("li", "", rf));
        else if (rf && typeof rf === "object") {
          ul.append(
            el(
              "li",
              "",
              `${rf.agent ? `[${formatLabel(rf.agent)}] ` : ""}${rf.finding_reference || rf.title || rf.statement || "Finding"} — ${rf.reason || rf.rejection_reason || "Invalid citation"}`,
            ),
          );
        }
      }
      rejBox.append(ul);
      sgSub.append(rejBox);
    }

    if (Array.isArray(ec.unresolved_evidence_conflicts) && ec.unresolved_evidence_conflicts.length > 0) {
      const confBox = el("div", "tp-callout tp-callout-warn");
      confBox.append(el("strong", "", `Unresolved Evidence Conflicts (${ec.unresolved_evidence_conflicts.length})`));
      const ul = el("ul", "editorial-list");
      for (const cf of ec.unresolved_evidence_conflicts) {
        ul.append(
          el(
            "li",
            "",
            typeof cf === "string"
              ? cf
              : `${cf.topic || cf.metric_type || "Conflict"}: ${cf.summary || cf.description || JSON.stringify(cf)}`,
          ),
        );
      }
      confBox.append(ul);
      sgSub.append(confBox);
    }

    if (Array.isArray(ec.unknown_or_invalid_references) && ec.unknown_or_invalid_references.length > 0) {
      appendLabeledList(
        sgSub,
        "Unknown or Invalid Citation References",
        ec.unknown_or_invalid_references.map((item) =>
          typeof item === "string" ? item : `${item.agent || "agent"}: ${item.reference || JSON.stringify(item)}`,
        ),
      );
    }

    appendLabeledList(sgSub, "Evidence Coverage Limitations", ec.evidence_coverage_limitations);
    card.append(sgSub);
  }

  // Conflicting Market Estimates (Agent 02 comparable conflicts, each source listed separately)
  const marketConflicts = Array.isArray(marketAssessment?.conflicting_market_estimates)
    ? marketAssessment.conflicting_market_estimates
    : [];
  if (marketConflicts.length > 0) {
    const mcSub = el("div", "tp-subsection");
    mcSub.append(
      el("h4", "tp-subsection-title", `Conflicting Market Estimates (${marketConflicts.length})`),
    );
    const mcGrid = el("div", "tp-grid-two");
    for (const conflict of marketConflicts) {
      const cCard = el("article", "tp-subcard");
      const top = el("div", "tp-badge-row");
      top.append(
        createInteractiveClassificationBadge(
          "CONFLICTING",
          {
            classification: "CONFLICTING",
            classification_reason: conflict.difference_explanation || "Comparable sources disagree.",
            supporting_sources: Array.isArray(conflict.estimates) ? conflict.estimates : [],
            calculation_eligibility: !conflict.prevents_direct_calculation,
            calculation_exclusion_reason: conflict.prevents_direct_calculation
              ? conflict.selection_rationale || "Conflicting estimates prevented direct calculation."
              : null,
            uncertainty_explanation: conflict.selection_rationale || null,
          },
          { onJumpToEvidence },
        ),
      );
      if (conflict.scope_label) top.append(createBadge(conflict.scope_label, "neutral"));
      if (conflict.currency) top.append(createBadge(conflict.currency, "model"));
      cCard.append(top);
      if (conflict.difference_explanation) {
        cCard.append(el("p", "swot-finding-detail", conflict.difference_explanation));
      }
      if (conflict.selection_rationale) {
        appendField(cCard, "Selection Rationale", conflict.selection_rationale);
      }
      if (Array.isArray(conflict.estimates) && conflict.estimates.length > 0) {
        for (const estRef of conflict.estimates) {
          const sRow = el("div", "ec-source-item");
          const sBadges = el("div", "tp-badge-row");
          if (estRef.reported_value) sBadges.append(createBadge(estRef.reported_value, "user"));
          if (estRef.reliability) sBadges.append(createBadge(formatLabel(estRef.reliability), "model"));
          sRow.append(sBadges);
          if (estRef.url) {
            sRow.append(createExternalLink(estRef.url, estRef.title || estRef.url, "source-url"));
          } else if (estRef.title) {
            sRow.append(el("p", "swot-finding-text", estRef.title));
          }
          if (estRef.excerpt) sRow.append(el("p", "swot-finding-detail", estRef.excerpt));
          appendEvidenceRefs(
            sRow,
            [estRef.canonical_source_id || estRef.source_id].filter(Boolean),
            { onJump: onJumpToEvidence },
          );
          cCard.append(sRow);
        }
      }
      mcGrid.append(cCard);
    }
    mcSub.append(mcGrid);
    card.append(mcSub);
  }

  return card;
}

// ---------------------------------------------------------------------------
// 11. Execution & Limitations Diagnostics
// ---------------------------------------------------------------------------
function renderDiagnosticsSection(diagnostics, { metadata = null, onJumpToEvidence = null } = {}) {
  const diag = diagnostics || {};
  const card = el("section", "report-section-card");
  card.id = "execution-diagnostics";

  const header = el("div", "report-section-header");
  const titleWrap = el("div", "report-section-title-wrap");
  titleWrap.append(el("span", "tp-phase-kicker", "SECTION 11 · EXECUTION TELEMETRY & LIMITATIONS"));
  titleWrap.append(el("h3", "report-section-title", "Execution & Limitations Diagnostics"));
  titleWrap.append(
    el(
      "p",
      "tp-section-lead",
      "Evaluation identifiers, per-agent execution status, attempts, retries, latencies, skipped or degraded nodes, and composer errors.",
    ),
  );
  header.append(titleWrap);
  card.append(header);

  if (metadata && typeof metadata === "object") {
    const metaSub = el("div", "tp-subsection");
    metaSub.append(el("h4", "tp-subsection-title", "Evaluation Run Metadata"));
    const metaBox = el("div", "tp-subcard");
    appendField(metaBox, "Evaluation ID", metadata.evaluation_id || "—");
    appendField(metaBox, "Run ID", metadata.run_id || "—");
    appendField(metaBox, "Overall Status", statusDisplayLabel(metadata.overall_workflow_status));
    appendField(metaBox, "Phase 1 (Research)", statusDisplayLabel(metadata.phase1_status));
    appendField(metaBox, "Phase 2 (Strategy)", statusDisplayLabel(metadata.phase2_status));
    appendField(metaBox, "Completeness", formatLabel(metadata.completeness || "—"));
    appendField(
      metaBox,
      "Composer",
      `${statusDisplayLabel(metadata.composer_status)}${metadata.composer_version ? ` (v${metadata.composer_version})` : ""}`,
    );
    appendField(metaBox, "Generated", formatTimestamp(metadata.generated_at));
    metaSub.append(metaBox);
    card.append(metaSub);
  }

  // Summary status groups
  const buckets = [
    ["Timed Out / Budget Exhausted", diag.timed_out_or_budget_exhausted_nodes],
    ["Failed Agents", diag.failed_agents],
    ["Partial Agents", diag.partial_agents],
    ["Insufficient Evidence Agents", diag.insufficient_evidence_agents],
    ["Skipped Agents", diag.skipped_agents],
    ["Malformed / Missing Outputs", diag.malformed_or_missing_outputs],
  ].filter(([, list]) => Array.isArray(list) && list.length > 0);

  if (buckets.length > 0) {
    const bRow = el("div", "tp-grid-three");
    for (const [label, list] of buckets) {
      const box = el("div", "tp-subcard");
      box.append(el("h4", "", label));
      appendList(box, list.map(formatLabel));
      bRow.append(box);
    }
    card.append(bRow);
  }

  // Per-Agent Records Table
  const records = Array.isArray(diag.agent_records) ? diag.agent_records : [];
  if (records.length > 0) {
    const tSub = el("div", "tp-subsection");
    tSub.append(el("h4", "tp-subsection-title", "Agent Execution Records"));
    const wrap = el("div", "tp-table-wrap");
    const table = el("table", "tp-table");
    const thead = el("thead");
    const hr = el("tr");
    for (const h of ["Agent", "Phase", "Status", "Availability", "Attempts / Retries", "Duration", "Errors / Limitations"]) {
      hr.append(el("th", "", h));
    }
    thead.append(hr);
    table.append(thead);
    const tbody = el("tbody");
    for (const rec of records) {
      const tr = el("tr");
      const notes = [
        ...(Array.isArray(rec.errors) ? rec.errors.map(formatErrorMessage) : []),
        ...(Array.isArray(rec.limitations) ? rec.limitations : []),
      ];
      const llmDiag = rec.llm_diagnostics;
      const attemptsLabel =
        llmDiag && typeof llmDiag.total_attempts === "number" && llmDiag.total_attempts > 0
          ? `Node ${rec.attempts ?? 0}/${rec.retries ?? 0} · LLM ${llmDiag.total_attempts}/${llmDiag.retry_count ?? 0}`
          : `Node ${rec.attempts ?? 0}/${rec.retries ?? 0}`;
      tr.append(
        el("td", "", formatLabel(rec.agent || "—")),
        el("td", "", rec.phase ? formatLabel(rec.phase) : "—"),
        el("td", "", statusDisplayLabel(rec.status)),
        el("td", "", statusDisplayLabel(rec.availability)),
        el("td", "", attemptsLabel),
        el("td", "", typeof rec.timing_ms === "number" ? `${Math.round(rec.timing_ms)} ms` : "—"),
        el("td", "", notes.length > 0 ? notes.join("; ") : "None"),
      );
      tbody.append(tr);
    }
    table.append(tbody);
    wrap.append(table);
    tSub.append(wrap);
    card.append(tSub);
  }

  // Agent 02 Market Evidence & Tier Eligibility Diagnostics (Interactive Badges)
  const marketCandidates = Array.isArray(diag.market_evidence_exclusions)
    ? diag.market_evidence_exclusions
    : [];
  if (marketCandidates.length > 0) {
    const mSub = el("div", "tp-subsection");
    mSub.append(
      el(
        "h4",
        "tp-subsection-title",
        `Agent 02 Market Evidence Diagnostics (${marketCandidates.length}) — Click Any Badge to Inspect`,
      ),
    );
    const mGrid = el("div", "tp-grid-two");
    for (const cand of marketCandidates) {
      const mCard = el("article", "tp-subcard");
      const top = el("div", "tp-badge-row");
      const clsKey = cand.evidence_classification || cand.explanation?.classification || "UNVERIFIED";
      top.append(
        createInteractiveClassificationBadge(clsKey, cand.explanation || null, {
          onJumpToEvidence,
        }),
      );
      const te = cand.tier_eligibility || cand.explanation?.tier_eligibility || null;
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
      } else {
        top.append(
          createBadge(
            cand.eligible_for_tam_sam_som ? "Sizing Eligible" : "Excluded from Sizing",
            cand.eligible_for_tam_sam_som ? "ok" : "warn",
          ),
        );
      }
      mCard.append(top);

      const valLabel = `${cand.currency ? `${cand.currency} ` : ""}${cand.original_value ?? "—"} ${cand.original_unit || ""}`.trim();
      mCard.append(el("h4", "", valLabel));
      if (cand.supporting_excerpt) {
        mCard.append(el("p", "swot-finding-detail", cand.supporting_excerpt));
      }
      appendField(mCard, "Geography", cand.geography || "Unspecified");
      appendField(mCard, "Period", cand.time_period);
      appendField(mCard, "Market Definition", cand.market_definition);
      if (cand.exclusion_reason) {
        appendField(mCard, "Exclusion / Note", cand.exclusion_reason);
      }
      if (cand.source_url) {
        mCard.append(createExternalLink(cand.source_url, cand.source_title || cand.source_url, "source-url"));
      }
      if (cand.source_id) {
        appendEvidenceRefs(mCard, [cand.source_id], { onJump: onJumpToEvidence });
      }
      mGrid.append(mCard);
    }
    mSub.append(mGrid);
    card.append(mSub);
  }

  if (Array.isArray(diag.provider_and_execution_limitations) && diag.provider_and_execution_limitations.length > 0) {
    const pSub = el("div", "tp-subsection");
    appendLabeledList(pSub, "Provider & Execution Limitations", diag.provider_and_execution_limitations);
    card.append(pSub);
  }

  if (Array.isArray(diag.composer_errors) && diag.composer_errors.length > 0) {
    const cSub = el("div", "tp-subsection");
    const cBox = el("div", "tp-callout tp-callout-danger");
    cBox.append(el("strong", "", `Composer Errors (${diag.composer_errors.length})`));
    const ul = el("ul", "editorial-list");
    for (const err of diag.composer_errors) {
      ul.append(
        el(
          "li",
          "",
          typeof err === "string" ? err : `[${err.code || "error"}] ${err.section ? `${err.section}: ` : ""}${err.message || ""}`,
        ),
      );
    }
    cBox.append(ul);
    cSub.append(cBox);
    card.append(cSub);
  }

  return card;
}

// ---------------------------------------------------------------------------
// Unified Top-Level FinalEvaluationResponse Renderer
// ---------------------------------------------------------------------------
let _activeAdvisorDeactivate = null;
let _activeExportPdfHandler = null;

function syncTopbarExportButton(handler) {
  if (typeof document === "undefined") return;
  const btn = document.querySelector("#topbar-export-pdf-button");
  if (!btn) return;
  if (_activeExportPdfHandler) {
    btn.removeEventListener("click", _activeExportPdfHandler);
    _activeExportPdfHandler = null;
  }
  if (typeof handler === "function") {
    _activeExportPdfHandler = handler;
    btn.addEventListener("click", handler);
    btn.hidden = false;
  } else {
    btn.hidden = true;
  }
}

export function renderFinalEvaluationReport(
  response,
  {
    mode = null,
    preservedNotice = null,
    metaContainer = null,
    preservedBanner = null,
    modeCallout = null,
    navWrap = null,
    root = null,
  } = {},
) {
  const metaNode = metaContainer || document.querySelector("#evaluation-meta-strip");
  const preservedNode = preservedBanner || document.querySelector("#evaluation-preserved-banner");
  const modeNode = modeCallout || document.querySelector("#evaluation-mode-callout");
  const navNode = navWrap || document.querySelector("#evaluation-nav-wrap");
  const reportRoot = root || document.querySelector("#evaluation-report-root");

  if (!reportRoot) return;

  if (typeof _activeAdvisorDeactivate === "function") {
    _activeAdvisorDeactivate();
    _activeAdvisorDeactivate = null;
  }

  clearChildren(reportRoot);
  if (navNode) clearChildren(navNode);

  if (preservedNode) {
    if (preservedNotice) {
      preservedNode.textContent = preservedNotice;
      preservedNode.hidden = false;
    } else {
      preservedNode.textContent = "";
      preservedNode.hidden = true;
    }
  }

  if (!response) {
    if (metaNode) metaNode.hidden = true;
    if (modeNode) modeNode.hidden = true;
    syncTopbarExportButton(null);
    return;
  }

  renderEvaluationMetadataStrip(metaNode, response.metadata);

  if (modeNode) {
    if (mode === "DEMO") {
      modeNode.className = "orchestration-mode-callout orchestration-mode-demo";
      modeNode.textContent =
        "Demo Preview — Simulated Data: Backend is operating in DEMO mode with deterministic fixture data. Figures, competitors, and sources are illustrative placeholders.";
      modeNode.hidden = false;
    } else if (mode === "LIVE") {
      modeNode.className = "orchestration-mode-callout orchestration-mode-live";
      modeNode.textContent =
        "Live Research — External web excerpts were retrieved live and synthesized across six agents. Retrieved sources are not independently audited facts.";
      modeNode.hidden = false;
    } else {
      modeNode.hidden = true;
    }
  }

  const filterButtons = [];
  const sectionCards = new Map();

  let advisorHandle = null;
  let exportHandle = null;

  const selectSection = (targetKey) => {
    for (const [key, btn] of filterButtons) {
      const active = key === targetKey;
      btn.className = `orchestration-filter-tab${active ? " is-active" : ""}`;
      safeSetAttr(btn, "aria-selected", active ? "true" : "false");
    }
    for (const [key, cardNode] of sectionCards.entries()) {
      cardNode.hidden = targetKey !== "all" && targetKey !== key;
    }
    if (targetKey === "advisor" && advisorHandle && typeof advisorHandle.activate === "function") {
      advisorHandle.activate();
    } else if (advisorHandle && typeof advisorHandle.deactivate === "function") {
      advisorHandle.deactivate();
    }
    if (targetKey === "export" && exportHandle && typeof exportHandle.refresh === "function") {
      exportHandle.refresh();
    }
  };

  const jumpToEvidence = () => {
    const evCard = sectionCards.get("evidence");
    if (evCard && evCard.hidden) selectSection("evidence");
  };
  closeEvidenceDrawer();
  closeExecutiveReportModal();
  const evidenceOptions = createEvidenceResolvers(response.evidence_and_confidence, {
    onJumpToEvidence: jumpToEvidence,
  });

  if (navNode) {
    const navBar = el("div", "report-nav-bar");
    safeSetAttr(navBar, "role", "tablist");
    safeSetAttr(navBar, "aria-label", "Evaluation report sections");

    for (const [key, label] of NAV_TABS) {
      const btn = el("button", `orchestration-filter-tab${key === "all" ? " is-active" : ""}`, label);
      btn.type = "button";
      safeSetAttr(btn, "role", "tab");
      safeSetAttr(btn, "data-tab-key", key);
      safeSetAttr(btn, "aria-selected", key === "all" ? "true" : "false");
      safeAddListener(btn, "click", () => selectSection(key));
      filterButtons.push([key, btn]);
      navBar.append(btn);
    }
    navNode.append(navBar);
  }

  const overviewCard = renderExecutiveOverviewSection(response);
  const ideaCard = renderIdeaResearchSection(response.idea_research, response.metadata, {
    onJumpToEvidence: jumpToEvidence,
    evidenceOptions,
  });
  const marketCard = renderMarketAssessmentSection(response.market_assessment, {
    onJumpToEvidence: jumpToEvidence,
    evidenceOptions,
  });
  const compCard = renderCompetitiveAssessmentSection(response.competitive_assessment, {
    onJumpToEvidence: jumpToEvidence,
    evidenceOptions,
  });
  const swotCard = renderSwotRiskSection(response.swot_risk_assessment, {
    onJumpToEvidence: jumpToEvidence,
    evidenceOptions,
  });
  const mvpCard = renderMvpSection(response.mvp_recommendation, {
    onJumpToEvidence: jumpToEvidence,
    evidenceOptions,
  });
  const gtmCard = renderGtmSection(response.gtm_strategy, {
    onJumpToEvidence: jumpToEvidence,
    evidenceOptions,
  });
  advisorHandle = renderAdvisorSection(response);
  _activeAdvisorDeactivate = advisorHandle.deactivate || null;
  const advisorCard = advisorHandle.card;
  exportHandle = renderExportReportSection(response, {
    getAdvisorSnapshot: () => advisorHandle?.getSnapshot?.() || null,
    onJumpToEvidence: jumpToEvidence,
  });
  const exportCard = exportHandle.card;
  syncTopbarExportButton(() => {
    const btn = typeof document !== "undefined" ? document.querySelector("#topbar-export-pdf-button") : null;
    const labelEl = btn ? btn.querySelector(".pc-topbar-export-label") : null;
    openExecutiveReportModal(response, {
      getAdvisorSnapshot: () => advisorHandle?.getSnapshot?.() || null,
      onJumpToEvidence: jumpToEvidence,
      cachedReport: exportHandle?.getLatestReport?.() || null,
      onReportGenerated: (report) => exportHandle?.setLatestReport?.(report),
      onLoadingChange: (loading) => {
        if (!btn) return;
        btn.disabled = loading;
        btn.classList.toggle("is-loading", loading);
        if (labelEl) {
          labelEl.textContent = loading ? "Preparing your executive report…" : "Export PDF";
        }
      },
    });
  });
  const consistencyCard = renderCrossAgentConsistencySection(response.cross_agent_consistency, {
    onJumpToEvidence: jumpToEvidence,
    evidenceOptions,
  });
  const evidenceCard = renderEvidenceConfidenceSection(response.evidence_and_confidence, {
    marketAssessment: response.market_assessment,
    onJumpToEvidence: jumpToEvidence,
    evidenceOptions,
  });
  const diagnosticsCard = renderDiagnosticsSection(response.execution_and_limitations, {
    metadata: response.metadata,
    onJumpToEvidence: jumpToEvidence,
  });

  const orderedPairs = [
    ["overview", overviewCard],
    ["idea", ideaCard],
    ["market", marketCard],
    ["competitors", compCard],
    ["swot", swotCard],
    ["mvp", mvpCard],
    ["gtm", gtmCard],
    ["advisor", advisorCard],
    ["export", exportCard],
    ["evidence", evidenceCard],
    ["consistency", consistencyCard],
    ["diagnostics", diagnosticsCard],
  ];

  for (const [key, sectionCard] of orderedPairs) {
    sectionCards.set(key, sectionCard);
    reportRoot.append(sectionCard);
  }
}
