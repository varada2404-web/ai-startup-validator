import test from "node:test";
import assert from "node:assert/strict";
import { renderFinalEvaluationReport } from "../js/render_report.js";

class ReportNode {
  constructor(tagName) {
    this.tagName = tagName.toLowerCase();
    this.children = [];
    this.attributes = {};
    this.listeners = new Map();
    this.className = "";
    this.hidden = false;
    this.style = {};
    this._text = "";
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; this._text = ""; }
  get childElementCount() { return this.children.length; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  addEventListener(type, callback) {
    const list = this.listeners.get(type) || [];
    list.push(callback);
    this.listeners.set(type, list);
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((node) => node.textContent || "").join(""); }
}

function nodesWithId(node, id, output = []) {
  if (node.id === id) output.push(node);
  for (const child of node.children || []) nodesWithId(child, id, output);
  return output;
}

function nodesWithTag(node, tagName, output = []) {
  if (node.tagName === tagName.toLowerCase()) output.push(node);
  for (const child of node.children || []) nodesWithTag(child, tagName, output);
  return output;
}

function makeResponse(agentRecords = [], numericFacts = []) {
  const section = { availability: "partial", execution_status: "succeeded" };
  return {
    metadata: {
      evaluation_id: "evaluation-1", run_id: "run-1", idea: "Clinic workflow software",
      target_geography: "India", target_customer: null, generated_at: "2026-01-01T00:00:00Z",
      overall_workflow_status: "partial", phase1_status: "partial", phase2_status: "partial",
      completeness: "partial", composer_status: "partial", composer_version: "1.0.0",
    },
    executive_summary: {
      startup_proposal: "Clinic software", market_opportunity: "Unknown", main_customer_problem: "Manual work",
      competitive_context: "Evidence limited", strategic_direction: "Validate with clinics",
      key_uncertainties: ["Willingness to pay"], supported_findings: ["A supported finding"],
      strategic_interpretations: ["An analytical interpretation"], epistemic_note: "No predictive success score is produced.",
    },
    idea_research: { ...section, interpreted_idea: null, research_findings: [], canonical_source_ids: [], coverage_and_limitations: [], uncovered_categories: [] },
    market_assessment: { ...section, market_definition: null, market_size_currency: "INR", tam: null, sam: null, som: null, market_size_discrepancies: [], growth_findings: null, customer_segments: [], pain_points: [], demand_signals: [], market_opportunities: [], geographic_opportunities: [], assumptions_and_limitations: [], agent_confidence: null, canonical_source_ids: [] },
    competitive_assessment: { ...section, competitors: [], search_status: null, evidence_status: null, classification_notes: [], evidence_backed_offerings: {}, competitive_positioning_summary: null, market_gaps: [], market_gap_claims: [], unavailable_information: [], search_and_evidence_limitations: [], unsupported_claims_count: 0, canonical_source_ids: [] },
    swot_risk_assessment: { ...section, analysis_status: "insufficient_evidence", summary: null, strengths: [], weaknesses: [], opportunities: [], threats: [], technical_risks: [], market_risks: [], financial_risks: [], operational_risks: [], regulatory_risks: [], prioritized_risks: [], key_strategic_observations: [], evidence_references: [], missing_information: [], limitations: [] },
    mvp_recommendation: { ...section, analysis_status: "insufficient_evidence", summary: null, problem_solution: null, early_adopter_profile: null, mvp_scope: null, prioritized_features: [], prioritized_roadmap: [], deferred_features: [], dependencies: [], experiments: [], success_metrics: [], assumptions: [], evidence_references: [], missing_information: [], limitations: [] },
    gtm_strategy: { ...section, analysis_status: "insufficient_evidence", summary: null, market_entry_strategy: null, positioning_messaging: null, acquisition_channels: [], pricing_hypotheses: [], verified_pricing_benchmarks: [], unverified_pricing_hypotheses: [], launch_phases: [], experiments: [], success_metrics: [], risks_and_dependencies: [], assumptions: [], evidence_references: [], missing_information: [], limitations: [] },
    cross_agent_consistency: { issues: [], comparisons_performed: [], undetermined_comparisons: [], counts_by_classification: {} },
    evidence_and_confidence: { canonical_sources: [], original_source_id_mappings: {}, canonical_claims: [], numeric_facts: numericFacts, epistemic_distribution: {}, agent_source_attribution: {}, unresolved_evidence_conflicts: [], unknown_or_invalid_references: [], rejected_strategic_findings: [], per_agent_confidence: [], qualitative_confidence: null, evidence_coverage_limitations: [] },
    execution_and_limitations: { agent_records: agentRecords, timed_out_or_budget_exhausted_nodes: [], skipped_agents: [], insufficient_evidence_agents: [], partial_agents: [], failed_agents: [], malformed_or_missing_outputs: [], provider_and_execution_limitations: [], composer_errors: [], node_timings_ms: {}, node_attempts: {}, node_retries: {} },
  };
}

test("full v2 response renders metadata plus the ten report sections and preserves partial status", () => {
  const meta = new ReportNode("div");
  const preserved = new ReportNode("div");
  const mode = new ReportNode("div");
  const nav = new ReportNode("nav");
  const root = new ReportNode("main");
  globalThis.document = {
    createElement: (tag) => new ReportNode(tag),
    createTextNode: (text) => ({ textContent: String(text), children: [] }),
    querySelector: () => null,
  };

  renderFinalEvaluationReport(makeResponse(), {
    mode: "DEMO", preservedNotice: "Previous run preserved.", metaContainer: meta,
    preservedBanner: preserved, modeCallout: mode, navWrap: nav, root,
  });

  const expected = [
    "executive-overview", "agent-idea-research", "agent-market-analysis", "agent-competitors",
    "agent-swot-risk", "agent-mvp-strategy", "agent-gtm-strategy",
    "cross-agent-consistency", "evidence-confidence", "execution-diagnostics",
  ];
  for (const id of expected) assert.equal(nodesWithId(root, id).length, 1, `${id} section rendered once`);
  assert.equal(root.children.length, 10);
  assert.match(meta.textContent, /Evaluation ID/);
  assert.match(preserved.textContent, /Previous run preserved/);
  assert.equal(preserved.hidden, false);
  assert.match(mode.textContent, /Demo Preview/);
  assert.equal(nav.children.length, 1);
  assert.equal(nav.children[0].children.length, 11);

  renderFinalEvaluationReport(makeResponse(), {
    mode: "DEMO", preservedNotice: "Previous run preserved.", metaContainer: meta,
    preservedBanner: preserved, modeCallout: mode, navWrap: nav, root,
  });
  assert.equal(root.children.length, 10, "rerender replaces report sections rather than appending duplicate sections");
  assert.equal(nodesWithId(root, "eval-source-canonical-1").length, 1);
  assert.equal(nodesWithId(root, "eval-source-canonical-2").length, 1);
  assert.equal(nodesWithId(root, "eval-claim-claim-1").length, 1);
  assert.equal(nodesWithId(root, "eval-claim-claim-2").length, 1);
  const links = [];
  const collectLinks = (node) => {
    if (node.tagName === "a") links.push(node);
    for (const child of node.children || []) collectLinks(child);
  };
  collectLinks(root);
  assert.ok(links.some((link) => link.href === "https://research.example/reports/market?year=2026#summary"));
  assert.ok(links.some((link) => link.href === "https://stats.example/clinic-counts"));
  assert.ok(links.some((link) => link.href === "#eval-source-canonical-1"), "canonical and mapped original IDs navigate to the source card");
  assert.ok(links.some((link) => link.href === "#eval-source-canonical-2"), "second original ID maps to the second source card");
  assert.ok(links.some((link) => link.href === "#eval-claim-claim-1"), "claim IDs navigate to canonical claim cards");
  assert.ok(links.some((link) => link.href === "#eval-claim-claim-2"));
  assert.match(root.textContent, /One attributed source supports the finding/);
  assert.match(root.textContent, /Qualitative Evidence Confidence Summary/);
  assert.match(root.textContent, /agent2:market-1/);
  assert.match(root.textContent, /Queries: clinic scheduling/);
  assert.match(root.textContent, /24/);
  assert.match(root.textContent, /million/);
  assert.match(root.textContent, /The report identifies 120 clinics\./);
  const numericTable = flatten(root).find((node) => node.tagName === "table" && node.textContent.includes("Raw Excerpt"));
  assert.ok(numericTable, "numeric facts table is rendered");
  const numericRows = flatten(numericTable).filter((node) => node.tagName === "tr" && node.children.some((child) => child.tagName === "td"));
  assert.equal(numericRows.length, 2);
  const firstFactCells = numericRows[0].children;
  const secondFactCells = numericRows[1].children;
  assert.ok(flatten(firstFactCells[5]).some((node) => node.href === "#eval-source-canonical-1"));
  assert.match(firstFactCells[6].textContent, /Market size reported as USD 24 million/);
  assert.ok(flatten(secondFactCells[5]).some((node) => node.href === "#eval-source-canonical-2"));
  assert.ok(flatten(secondFactCells[5]).some((node) => node.href === "#eval-claim-claim-2"));
  assert.match(secondFactCells[6].textContent, /The report identifies 120 clinics/);
});

test("missing evidence objects render unavailable source and claim references without dangling links", () => {
  globalThis.document = {
    createElement: (tag) => new ReportNode(tag),
    createTextNode: (text) => ({ textContent: String(text), children: [] }),
    querySelector: () => null,
  };
  const response = makeResponse();
  response.evidence_and_confidence.canonical_sources = [];
  response.evidence_and_confidence.canonical_claims = [];
  response.evidence_and_confidence.original_source_id_mappings = {};
  const root = new ReportNode("main");

  renderFinalEvaluationReport(response, { root, navWrap: new ReportNode("nav") });

  const unavailable = [];
  const links = [];
  const collect = (node) => {
    if (node.tagName === "a") links.push(node.href);
    if (node.className === "source-ref-unavailable") unavailable.push(node.textContent);
    for (const child of node.children || []) collect(child);
  };
  collect(root);
  assert.ok(unavailable.includes("Unavailable evidence reference: canonical-1"));
  assert.ok(unavailable.includes("Unavailable evidence reference: agent2:market-1"));
  assert.ok(unavailable.includes("Unavailable evidence reference: claim-1"));
  assert.ok(unavailable.includes("Unavailable evidence reference: canonical-2"));
  assert.ok(unavailable.includes("Unavailable evidence reference: claim-2"));
  assert.equal(links.some((href) => href.startsWith("#eval-source-") || href.startsWith("#eval-claim-")), false);
});

test("diagnostics formats multiple agent errors and preserves record telemetry and composer errors", () => {
  const root = new ReportNode("main");
  globalThis.document = {
    createElement: (tag) => new ReportNode(tag),
    createTextNode: (text) => ({ textContent: String(text), children: [] }),
    querySelector: () => null,
  };
  const response = makeResponse([{
    agent: "gtm_strategy", phase: "phase2_strategic", status: "failed", availability: "failed",
    attempts: 3, retries: 2, timing_ms: 2300,
    errors: [
      { agent: "agent6", code: "provider_unavailable", message: "Provider unavailable" },
      null,
    ],
    limitations: ["Research evidence was limited"],
  }]);
  response.execution_and_limitations.composer_errors = [
    { code: "composer_failed", section: "gtm_strategy", message: "Composition incomplete" },
  ];

  renderFinalEvaluationReport(response, { root });

  const diagnostics = nodesWithId(root, "execution-diagnostics")[0];
  assert.ok(diagnostics);
  assert.match(diagnostics.textContent, /\[provider_unavailable\] Provider unavailable/);
  assert.match(diagnostics.textContent, /Error details unavailable/);
  assert.match(diagnostics.textContent, /Research evidence was limited/);
  assert.match(diagnostics.textContent, /3 \/ 2/);
  assert.match(diagnostics.textContent, /2300 ms/);
  assert.match(diagnostics.textContent, /\[composer_failed\] gtm_strategy: Composition incomplete/);
  assert.doesNotMatch(diagnostics.textContent, /\[object Object\]/);
});

test("aggregated numeric facts render nested values and singular provenance safely", () => {
  const root = new ReportNode("main");
  globalThis.document = {
    createElement: (tag) => new ReportNode(tag),
    createTextNode: (text) => ({ textContent: String(text), children: [] }),
    querySelector: () => null,
  };
  const numericFacts = [
    {
      canonical_source_id: "SRC001",
      original_source_id: "ORIG001",
      originating_agent: "agent2",
      claim_id: "CLAIM001",
      fact: {
        metric_type: "market_size", value: 1250000000, normalized_value: 1250000000,
        unit: "USD", currency: "USD", geography: "India", year: 2025,
        forecast_period: "2024-2030", raw_excerpt: "Market value was USD 1.25B in India.",
      },
    },
    {
      canonical_source_id: "SRC002",
      original_source_id: "ORIG002",
      originating_agent: "agent2",
      claim_id: "CLAIM002",
      fact: {
        metric_type: "customer_count", value: 0, normalized_value: 0, unit: "customers",
        currency: null, geography: null, year: null, forecast_period: "2026-2030",
        raw_excerpt: "No customers were recorded in the sample.",
      },
    },
    {
      canonical_source_id: "SRC003", original_source_id: "ORIG003", originating_agent: "agent2", claim_id: "CLAIM003",
      fact: { metric_type: "market_share", value: 4.5, unit: "percent", raw_excerpt: "A 4.5 percent share." },
    },
    null,
    { canonical_source_id: "SRC005", fact: null },
    { fact: { value: 17 } },
  ];

  renderFinalEvaluationReport(makeResponse([], numericFacts), { root });

  const evidence = nodesWithId(root, "evidence-confidence")[0];
  const table = nodesWithTag(evidence, "table").find((item) => item.textContent.includes("Normalized Value"));
  assert.ok(table);
  assert.match(evidence.textContent, /Aggregated Numeric Facts \(6\)/);
  const rows = nodesWithTag(table, "tr");
  assert.equal(rows.length, 7, "one header plus one row per returned fact record");
  const cells = rows.slice(1).map((row) => row.children.map((cell) => cell.textContent));

  assert.deepEqual(cells[0], [
    "Market Size", "1250000000", "1250000000", "USD", "USD", "India", "2025 · 2024-2030",
    "SRC001", "ORIG001", "agent2", "CLAIM001", "Market value was USD 1.25B in India.",
  ]);
  assert.deepEqual(cells[1], [
    "Customer Count", "0", "0", "customers", "—", "—", "2026-2030",
    "SRC002", "ORIG002", "agent2", "CLAIM002", "No customers were recorded in the sample.",
  ]);
  assert.equal(cells[2][4], "—", "missing currency remains unavailable");
  assert.equal(cells[2][5], "—", "missing geography remains unavailable");
  assert.equal(cells[2][6], "—", "missing year and forecast remain unavailable");
  assert.equal(cells[2][7], "SRC003");
  assert.deepEqual(cells[3], Array(12).fill("—").map((value, index) => index === 0 ? "Metric" : value));
  assert.equal(cells[4][0], "Metric");
  assert.equal(cells[5][1], "17", "an incomplete but readable nested value is preserved");
  assert.doesNotMatch(evidence.textContent, /\[object Object\]/);
});

test("empty numeric-fact collections do not fabricate a count or rows", () => {
  const root = new ReportNode("main");
  globalThis.document = {
    createElement: (tag) => new ReportNode(tag),
    createTextNode: (text) => ({ textContent: String(text), children: [] }),
    querySelector: () => null,
  };

  renderFinalEvaluationReport(makeResponse([], []), { root });

  const evidence = nodesWithId(root, "evidence-confidence")[0];
  assert.doesNotMatch(evidence.textContent, /Aggregated Numeric Facts/);
  assert.equal(nodesWithTag(evidence, "table").some((table) => table.textContent.includes("Normalized Value")), false);
});

test("renders current provenance, confidence, and report section contract fields", () => {
  const root = new ReportNode("main");
  globalThis.document = { createElement: (tag) => new ReportNode(tag), createTextNode: (text) => ({ textContent: String(text), children: [] }), querySelector: () => null };
  const response = makeResponse();
  response.evidence_and_confidence.original_source_id_mappings = { "agent2:market-source-7": "SRC007" };
  response.evidence_and_confidence.qualitative_confidence = {
    level: "moderate_with_caveats", rationale: "Several sources support this view.",
    aggregation_note: "Native metrics remain separate.", key_limitations: ["Limited geography coverage"],
  };
  response.evidence_and_confidence.per_agent_confidence = [{ agent: "agent2", native_metric_name: "confidence", native_value: "medium", scale_description: "Provider supplied label", availability: "available" }];
  response.market_assessment.market_definition = { industry: "Health IT", sub_industry: "Clinic operations", business_model: "B2B SaaS", target_geography: "India", target_customer_segments: ["Small clinics"] };
  response.market_assessment.tam = { value: 1200000, currency: "INR", method: "top_down", geography: "India", year: 2025, assumptions: [], source_ids: [] };
  response.competitive_assessment.competitive_positioning_summary = "Evidence suggests a fragmented market.";
  response.competitive_assessment.search_and_evidence_limitations = ["Two competitors had limited public data"];
  response.mvp_recommendation.summary = "Start with appointment workflows.";
  response.mvp_recommendation.early_adopter_profile = { primary_segment: "Independent clinics", ideal_user_persona: "Clinic administrator", key_characteristics: [], onboarding_constraints: [], adoption_triggers: [], evidence_refs: [] };
  response.gtm_strategy.summary = "Pilot with local clinic groups.";
  response.gtm_strategy.market_entry_strategy = { initial_beachhead_segment: "Independent clinics", entry_geography: "Pune", entry_approach: "Founder-led pilots", expansion_path: "Nearby cities", entry_rationale: "Dense clinic network", assumptions: [], evidence_refs: [] };
  response.cross_agent_consistency.undetermined_comparisons = [{ category: "Pricing alignment", agents_involved: ["agent2", "gtm_strategy"], reason: "No verified benchmark was available." }];
  response.cross_agent_consistency.counts_by_classification = { evidence_gap: 1 };
  renderFinalEvaluationReport(response, { root });
  const evidence = nodesWithId(root, "evidence-confidence")[0];
  assert.match(evidence.textContent, /agent2:market-source-7/);
  assert.match(evidence.textContent, /SRC007/);
  assert.match(evidence.textContent, /Moderate With Caveats/);
  assert.match(evidence.textContent, /Several sources support this view/);
  assert.match(evidence.textContent, /Native metrics remain separate/);
  assert.match(evidence.textContent, /Limited geography coverage/);
  assert.match(evidence.textContent, /Provider supplied label/);
  assert.match(evidence.textContent, /medium/);
  assert.match(nodesWithId(root, "agent-market-analysis")[0].textContent, /Health IT/);
  assert.match(nodesWithId(root, "agent-competitors")[0].textContent, /fragmented market/);
  assert.match(nodesWithId(root, "agent-mvp-strategy")[0].textContent, /Independent clinics/);
  assert.match(nodesWithId(root, "agent-gtm-strategy")[0].textContent, /Founder-led pilots/);
  const consistency = nodesWithId(root, "cross-agent-consistency")[0];
  assert.match(consistency.textContent, /Pricing Alignment/);
  assert.match(consistency.textContent, /No verified benchmark was available/);
  assert.match(consistency.textContent, /Evidence Gap: 1/);
});

test("source mappings handle missing, empty, partial, and malformed values safely", () => {
  const root = new ReportNode("main");
  globalThis.document = { createElement: (tag) => new ReportNode(tag), createTextNode: (text) => ({ textContent: String(text), children: [] }), querySelector: () => null };
  const response = makeResponse();
  response.evidence_and_confidence.original_source_id_mappings = { "agent1:original": "SRC1", malformed: null, blank: "   " };
  renderFinalEvaluationReport(response, { root });
  const evidence = nodesWithId(root, "evidence-confidence")[0];
  assert.match(evidence.textContent, /agent1:original/);
  assert.match(evidence.textContent, /SRC1/);
  assert.doesNotMatch(evidence.textContent, /malformed/);
  for (const value of [undefined, {}, [], "bad"]) {
    const safeRoot = new ReportNode("main");
    const sparse = makeResponse();
    if (value !== undefined) sparse.evidence_and_confidence.original_source_id_mappings = value;
    else delete sparse.evidence_and_confidence.original_source_id_mappings;
    renderFinalEvaluationReport(sparse, { root: safeRoot });
    assert.doesNotMatch(nodesWithId(safeRoot, "evidence-confidence")[0].textContent, /Original Source ID Mappings/);
  }
});

test("qualitative confidence levels use their contracted badge variants", () => {
  const expectedVariants = new Map([
    ["high", "pill-ok"],
    ["moderate_with_caveats", "pill-warn"],
    ["low", "pill-missing"],
    ["unavailable", "pill-neutral"],
    ["unexpected_level", "pill-warn"],
  ]);
  for (const [level, expectedClass] of expectedVariants) {
    const root = new ReportNode("main");
    globalThis.document = { createElement: (tag) => new ReportNode(tag), createTextNode: (text) => ({ textContent: String(text), children: [] }), querySelector: () => null };
    const response = makeResponse();
    response.evidence_and_confidence.qualitative_confidence = {
      level, rationale: "Contract badge test.", aggregation_note: "Metrics remain distinct.", key_limitations: [],
    };
    renderFinalEvaluationReport(response, { root });
    const evidence = nodesWithId(root, "evidence-confidence")[0];
    const badge = nodesWithTag(evidence, "span").find((node) => node.textContent.startsWith("Level:"));
    assert.ok(badge, `badge is rendered for ${level}`);
    assert.ok(badge.className.includes(expectedClass), `${level} uses ${expectedClass}`);
  }
});
