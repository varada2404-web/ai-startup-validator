import test from "node:test";
import assert from "node:assert/strict";
import { formatErrorMessage } from "../js/dom.js";
import { renderTwoPhaseWorkspace } from "../js/render_workspace.js";

class TestNode {
  constructor(tagName) {
    this.tagName = tagName.toLowerCase();
    this.children = [];
    this.attributes = {};
    this.className = "";
    this._text = "";
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; this._text = ""; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((node) => node.textContent || "").join(""); }
}

function nodesWithId(root, id, output = []) {
  if (root.id === id) output.push(root);
  for (const child of root.children || []) nodesWithId(child, id, output);
  return output;
}

function setupDom() {
  globalThis.document = {
    createElement: (tag) => new TestNode(tag),
    createTextNode: (text) => ({ textContent: String(text), children: [] }),
  };
}

test("formats supported error values without object coercion", () => {
  assert.equal(formatErrorMessage("Provider timed out"), "Provider timed out");
  assert.equal(formatErrorMessage({ agent: "agent4", code: "provider_timeout", message: "Provider timed out", occurred_at: "2026-01-01T00:00:00Z" }), "[provider_timeout] Provider timed out");
  assert.equal(formatErrorMessage({ code: "composer_failed", section: "gtm_strategy", message: "Composition failed" }), "[composer_failed] gtm_strategy: Composition failed");
  assert.equal(formatErrorMessage({ message: "  Request rejected  " }), "Request rejected");
});

test("uses a consistent safe fallback for missing, empty, null, and malformed errors", () => {
  for (const error of [undefined, null, {}, { code: "failure" }, { message: "   " }, 42, [], "[object Object]", "Traceback (most recent call last):\nsecret details"]) {
    assert.equal(formatErrorMessage(error), error?.code ? "[failure] Error details unavailable" : "Error details unavailable");
  }
  assert.equal(formatErrorMessage({ message: "Request failed\n at internal.js:2" }), "Request failed");
  assert.equal(formatErrorMessage({ message: "key=sk-private-value rejected" }), "key=[redacted] rejected");
  assert.equal(formatErrorMessage({ message: "Authorization: Bearer secret-token" }), "authorization=[redacted]");
  assert.equal(formatErrorMessage({ message: "Credential rejected\nsecret=private-value\n at internal.js:2" }), "Credential rejected");
  assert.equal(formatErrorMessage({ message: "Useful first line\radditional diagnostics with password=private-value" }), "Useful first line");
  assert.equal(formatErrorMessage("Traceback (most recent call last):\n  File 'internal.py', line 2\nsecret=private-value"), "Error details unavailable");
  assert.equal(formatErrorMessage("Useful message\u2028private diagnostic detail"), "Useful message");
});

test("Phase 2 status card renders all errors and keeps execution details and status", () => {
  setupDom();
  const root = new TestNode("main");
  const record = {
    agent: "swot_risk",
    phase: "phase2_strategic",
    status: "partial",
    availability: "partial",
    attempts: 2,
    retries: 1,
    timing_ms: 1450,
    errors: [
      { agent: "agent4", code: "provider_timeout", message: "Provider timed out" },
      { agent: "agent4", code: "validation_failed", message: "Validation failed" },
      null,
      {},
      "Validation was incomplete",
    ],
  };
  renderTwoPhaseWorkspace(root, {
    isRunning: false,
    cancelled: false,
    elapsedSeconds: 4,
    agents: { swot_risk: "partial" },
    response: {
      metadata: { phase1_status: "succeeded", phase2_status: "partial", composer_status: "succeeded", completeness: "partial" },
      execution_and_limitations: { agent_records: [record] },
      evidence_and_confidence: { canonical_sources: [], canonical_claims: [], rejected_strategic_findings: [] },
      cross_agent_consistency: { issues: [] },
    },
  });

  const detail = nodesWithId(root, "agent-detail-swot_risk")[0];
  const status = nodesWithId(root, "agent-status-swot_risk")[0];
  assert.ok(detail);
  assert.match(detail.textContent, /\[provider_timeout\] Provider timed out/);
  assert.match(detail.textContent, /\[validation_failed\] Validation failed/);
  assert.match(detail.textContent, /Error details unavailable/);
  assert.match(detail.textContent, /Validation was incomplete/);
  assert.match(detail.textContent, /Coverage: Partial/);
  assert.match(detail.textContent, /1450 ms/);
  assert.match(detail.textContent, /2 attempts/);
  assert.equal(status.textContent, "Partial");
  assert.doesNotMatch(root.textContent, /\[object Object\]/);
});

test("error-looking HTML stays literal text in phase status cards", () => {
  setupDom();
  const root = new TestNode("main");
  const htmlLikeMessage = "<img src=x onerror=alert(1)>";
  renderTwoPhaseWorkspace(root, {
    isRunning: false,
    cancelled: false,
    agents: { swot_risk: "failed" },
    response: {
      metadata: {},
      execution_and_limitations: {
        agent_records: [{ agent: "swot_risk", status: "failed", errors: [htmlLikeMessage] }],
      },
      evidence_and_confidence: {},
      cross_agent_consistency: {},
    },
  });

  const detail = nodesWithId(root, "agent-detail-swot_risk")[0];
  assert.equal(detail.textContent, htmlLikeMessage);
  assert.equal(detail.children.length, 0);
});
