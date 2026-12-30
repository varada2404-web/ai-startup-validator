/** Primary browser controller for the completed six-agent evaluation workflow. */

import {
  ApiError,
  NetworkError,
  RequestTimeoutError,
  checkHealth,
  runTwoPhaseEvaluation,
  validateEvaluationInput,
} from "./api.js?v=3";
import { API_CONFIGURATION_ERROR, MAX_GEOGRAPHY_LENGTH, MAX_IDEA_LENGTH, MAX_TARGET_CUSTOMER_LENGTH } from "./config.js";
import { renderAdvisorSection } from "./advisor.js";
import { clearChildren } from "./dom.js";
import { initializeHealth as initializeHealthStatus } from "./health.js";
import { renderFinalEvaluationReport } from "./render_report.js";
import { renderTwoPhaseWorkspace } from "./render_workspace.js";
import {
  applyEvaluationCancellation,
  applyEvaluationFailure,
  applyEvaluationSuccess,
  buildEvaluationPayload,
  createValidationState,
  startEvaluationSubmission,
  validateSubmissionFields,
} from "./state.js";

const state = createValidationState();
const form = document.querySelector("#idea-form");
const idea = document.querySelector("#idea");
const geography = document.querySelector("#target-geography");
const customer = document.querySelector("#target-customer");
const submitButton = document.querySelector("#submit-button");
const cancelButton = document.querySelector("#cancel-evaluation-button");
const formError = document.querySelector("#form-validation-error");
const runError = document.querySelector("#evaluation-error");
const charCount = document.querySelector("#char-count");
const modeBadge = document.querySelector("#mode-badge");
const cardStatus = document.querySelector("#card-status-text");
const cardStatusDot = document.querySelector("#card-status-dot");
const runStatus = document.querySelector("#evaluation-run-status");
const reportLink = document.querySelector("#nav-report-link");
const advisorNavLink = document.querySelector("#nav-advisor-link");
const savedAdvisorSection = document.querySelector("#saved-advisor-section");
const savedAdvisorForm = document.querySelector("#saved-advisor-form");
const savedEvaluationIdInput = document.querySelector("#saved-evaluation-id");
const savedAdvisorError = document.querySelector("#saved-advisor-error");
const savedAdvisorRoot = document.querySelector("#saved-advisor-root");
const workspace = document.querySelector("#evaluation-workspace");
const report = document.querySelector("#evaluation-report");
const reportRoot = document.querySelector("#evaluation-report-root");
const elapsedLabel = document.querySelector("#evaluation-elapsed");
const LAST_EVALUATION_STORAGE_KEY = "pitchcheck:last_evaluation_v2";
let elapsedTimer = null;
let acknowledgedWarningSignature = null;
let standaloneAdvisorHandle = null;

const FIELD_INPUTS = {
  idea,
  target_geography: geography,
  target_customer: customer,
};

function submissionSignature(fields) {
  return JSON.stringify([
    (fields?.idea || "").trim(),
    (fields?.target_geography || "").trim(),
    (fields?.target_customer || "").trim(),
  ]);
}

function clearFieldFeedback(input) {
  if (!input) return;
  const errorEl = document.querySelector(`#${input.id}-error`);
  input.setAttribute("aria-invalid", "false");
  if (errorEl) {
    errorEl.textContent = "";
    delete errorEl.dataset.severity;
  }
}

function setFieldIssue(input, issue) {
  if (!input) return;
  const errorEl = document.querySelector(`#${input.id}-error`);
  if (!issue) {
    clearFieldFeedback(input);
    return;
  }
  const severity = issue.severity || "BLOCKING";
  const isBlocking = severity === "BLOCKING";
  input.setAttribute("aria-invalid", isBlocking ? "true" : "false");
  if (!errorEl) return;

  errorEl.textContent = "";
  errorEl.dataset.severity = severity.toLowerCase();

  const prefix =
    severity === "WARNING"
      ? "Warning: "
      : severity === "NEEDS_CLARIFICATION"
        ? "Clarification: "
        : "";
  const msgSpan = document.createElement("span");
  msgSpan.textContent = `${prefix}${issue.message || ""}`;
  errorEl.append(msgSpan);

  if (issue.error_code === "geography_typo_suggestion" && issue.suggestion && input === geography) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ghost-button";
    btn.style.marginLeft = "8px";
    btn.style.padding = "2px 8px";
    btn.style.fontSize = "0.82rem";
    btn.textContent = `Use ${issue.suggestion}`;
    btn.addEventListener("click", () => {
      geography.value = issue.suggestion;
      acknowledgedWarningSignature = null;
      clearFieldFeedback(geography);
      formError.hidden = true;
      formError.textContent = "";
      geography.focus();
    });
    errorEl.append(btn);
  } else if (issue.suggestion) {
    const sugSpan = document.createElement("span");
    sugSpan.textContent = ` ${issue.suggestion}`;
    errorEl.append(sugSpan);
  }
}

function applyStructuredFieldIssues(issues, { focusFirstBlocking = true } = {}) {
  const list = Array.isArray(issues) ? issues : [];
  const byField = { idea: null, target_geography: null, target_customer: null };
  for (const item of list) {
    const fieldName = item?.field;
    if (!(fieldName in byField)) continue;
    // Prioritize BLOCKING over WARNING/NEEDS_CLARIFICATION if multiple exist for same field.
    if (!byField[fieldName] || item.severity === "BLOCKING") {
      byField[fieldName] = item;
    }
  }
  setFieldIssue(idea, byField.idea);
  setFieldIssue(geography, byField.target_geography);
  setFieldIssue(customer, byField.target_customer);

  const hasBlocking = Object.values(byField).some((i) => i && i.severity === "BLOCKING");
  const hasAdvisory = Object.values(byField).some((i) => i && i.severity !== "BLOCKING");

  if (hasBlocking) {
    formError.hidden = false;
    formError.textContent = "Please correct the highlighted fields before continuing.";
    if (focusFirstBlocking) {
      const firstInvalid = [idea, geography, customer].find(
        (input) => input.getAttribute("aria-invalid") === "true",
      );
      firstInvalid?.focus();
    }
  } else if (hasAdvisory) {
    formError.hidden = false;
    formError.textContent =
      "Please review the advisory note(s) above, or click 'Run full evaluation' again to proceed.";
  } else {
    formError.hidden = true;
    formError.textContent = "";
  }
  return { hasBlocking, hasAdvisory };
}

function validateForm() {
  const result = validateSubmissionFields({
    idea: idea.value,
    target_geography: geography.value,
    target_customer: customer.value,
  });
  applyStructuredFieldIssues(result.issues, { focusFirstBlocking: true });
  return result.valid ? result.fields : null;
}

function updateCharacterCount() {
  charCount.textContent = `${Array.from(idea.value).length.toLocaleString()} / ${MAX_IDEA_LENGTH.toLocaleString()} characters`;
}

function showError(message) {
  runError.textContent = message;
  runError.hidden = !message;
  const retryButton = document.querySelector("#retry-evaluation-button");
  if (retryButton) retryButton.hidden = !(message || state.evaluation.status === "failed") || state.evaluation.isRunning;
}

function formatRequestError(error) {
  if (error instanceof RequestTimeoutError) return error.message;
  if (error instanceof NetworkError) {
    return "PitchCheck could not reach the evaluation service. Check your connection and backend configuration, then retry.";
  }
  if (error instanceof ApiError) {
    if (error.code === "invalid_response" || error.code === "invalid_json") {
      return "The evaluation service returned an incomplete or malformed report. Your previous completed report, if any, is preserved below.";
    }
    if (error.status === 413) {
      return "Your submission exceeds the maximum allowed request size. Please shorten your idea description and retry.";
    }
    if (error.status === 409) {
      return error.message || "An evaluation for this request is already running. Please wait for it to finish.";
    }
    if (error.status === 401 || error.status === 403) {
      return "Access to the evaluation service was rejected due to authentication or permission configuration.";
    }
    if (error.status === 422) {
      if (Array.isArray(error.fieldErrors) && error.fieldErrors.length > 0) {
        return error.message || "Please correct the highlighted fields before continuing.";
      }
      return error.message || "The backend rejected the submission. Review the idea, geography, and customer fields and retry.";
    }
    if (error.status === 429) return "The service is handling its current evaluation capacity. Wait briefly, then retry.";
    if (error.status === 502) return "An upstream AI or research provider returned an invalid response. Please retry shortly.";
    if (error.status === 503) return "The evaluation service is temporarily unavailable. Please retry shortly.";
    return error.message;
  }
  if (error?.name === "AbortError") return "The evaluation request was cancelled.";
  return "An unexpected error interrupted this evaluation. Your previous completed report, if any, is preserved below.";
}

function setBusy(busy) {
  submitButton.disabled = busy;
  submitButton.setAttribute("aria-busy", String(busy));
  submitButton.querySelector(".button-label").textContent = busy ? "Evaluating your idea…" : "Run full evaluation";
  cancelButton.hidden = !busy;
  if (cardStatus) cardStatus.textContent = busy ? "EVALUATION RUNNING" : "READY";
  if (cardStatusDot) cardStatusDot.className = `status-dot status-${busy ? "running" : "idle"}`;
  runStatus.textContent = busy ? "Evaluation in progress · phase details arrive with the completed response" : "Ready when you are";
  runStatus.dataset.status = busy ? "running" : state.evaluation.status;
  if (busy && elapsedTimer === null) {
    state.evaluation.elapsedSeconds = 0;
    elapsedLabel.hidden = false;
    elapsedLabel.textContent = "Elapsed: 0s";
    elapsedTimer = window.setInterval(() => {
      state.evaluation.elapsedSeconds += 1;
      elapsedLabel.textContent = `Elapsed: ${state.evaluation.elapsedSeconds}s`;
    }, 1000);
  } else {
    if (elapsedTimer !== null) window.clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

function persistLastEvaluation(response) {
  if (!isValidEvaluationResponse(response)) return;
  try {
    window.localStorage.setItem(LAST_EVALUATION_STORAGE_KEY, JSON.stringify(response));
  } catch {
    // Ignore storage quota or privacy-mode errors.
  }
}

function restoreLastEvaluation() {
  try {
    const raw = window.localStorage.getItem(LAST_EVALUATION_STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (isValidEvaluationResponse(parsed)) {
      state.evaluation.response = parsed;
      state.evaluation.lastSuccessfulResponse = parsed;
      state.evaluation.status = parsed.metadata?.overall_workflow_status || "completed";
    }
  } catch {
    // Ignore malformed or unavailable storage entries.
  }
}

function openStandaloneAdvisor(rawEvaluationId) {
  if (!savedAdvisorRoot) return;
  const cleaned = String(rawEvaluationId || "").trim();
  if (!cleaned) {
    if (savedAdvisorError) {
      savedAdvisorError.textContent = "Enter a completed evaluation ID to open the Startup Advisor.";
      savedAdvisorError.hidden = false;
    }
    return;
  }
  if (savedAdvisorError) {
    savedAdvisorError.textContent = "";
    savedAdvisorError.hidden = true;
  }
  if (standaloneAdvisorHandle && typeof standaloneAdvisorHandle.deactivate === "function") {
    standaloneAdvisorHandle.deactivate();
  }
  clearChildren(savedAdvisorRoot);
  standaloneAdvisorHandle = renderAdvisorSection({
    metadata: { evaluation_id: cleaned },
  });
  savedAdvisorRoot.append(standaloneAdvisorHandle.card);
  standaloneAdvisorHandle.activate();
}

function render() {
  const evaluation = state.evaluation;
  renderTwoPhaseWorkspace(workspace, evaluation);
  const visibleReport = evaluation.response || evaluation.lastSuccessfulResponse;
  report.hidden = !visibleReport;
  if (reportLink) reportLink.hidden = !visibleReport;
  if (savedAdvisorSection) {
    savedAdvisorSection.hidden = Boolean(visibleReport);
    if (visibleReport && standaloneAdvisorHandle && typeof standaloneAdvisorHandle.deactivate === "function") {
      standaloneAdvisorHandle.deactivate();
    }
  }
  if (advisorNavLink) {
    advisorNavLink.setAttribute("href", visibleReport ? "#startup-advisor" : "#saved-advisor-section");
  }
  renderFinalEvaluationReport(visibleReport, {
    mode: state.health.mode,
    preservedNotice: evaluation.preservedNotice,
    root: reportRoot,
  });
  setBusy(evaluation.isRunning);
  if (evaluation.error) showError(evaluation.error);
  else showError("");
  if (!evaluation.isRunning) {
    runStatus.textContent = evaluation.preservedNotice || (evaluation.status === "failed" ? "Latest evaluation failed" : evaluation.status === "partial" ? "Evaluation completed with partial results" : evaluation.status === "insufficient_evidence" ? "Evaluation completed · evidence is insufficient" : visibleReport ? "Evaluation complete" : "Ready when you are");
    runStatus.dataset.status = evaluation.status;
    if (cardStatus) cardStatus.textContent = evaluation.status === "failed" ? "ACTION NEEDED" : visibleReport ? "REPORT READY" : "READY";
    if (cardStatusDot) cardStatusDot.className = `status-dot status-${evaluation.status === "failed" ? "failed" : visibleReport ? "completed" : "idle"}`;
  }
}

function isValidEvaluationResponse(payload) {
  if (!payload || typeof payload !== "object") return false;
  const meta = payload.metadata;
  if (!meta || typeof meta !== "object") return false;
  if (typeof meta.run_id !== "string" || !meta.run_id.trim()) return false;
  if (typeof meta.overall_workflow_status !== "string" || !meta.overall_workflow_status.trim()) return false;
  return true;
}

async function submitEvaluation(event) {
  event.preventDefault();
  if (state.evaluation.isRunning) return;
  const fields = validateForm();
  if (!fields) return;

  const sig = submissionSignature(fields);
  if (!API_CONFIGURATION_ERROR && acknowledgedWarningSignature !== sig) {
    try {
      const preflight = await validateEvaluationInput(fields);
      const issues = Array.isArray(preflight?.field_errors) ? preflight.field_errors : [];
      if (issues.length > 0) {
        const { hasBlocking, hasAdvisory } = applyStructuredFieldIssues(issues, {
          focusFirstBlocking: true,
        });
        if (hasBlocking) {
          showError("");
          return;
        }
        if (hasAdvisory) {
          acknowledgedWarningSignature = sig;
          showError("");
          return;
        }
      }
      if (preflight?.normalized_geography) {
        fields.target_geography = preflight.normalized_geography;
      }
    } catch {
      // If preflight endpoint is unreachable, proceed to authoritative /api/v2/evaluations validation.
    }
  }

  acknowledgedWarningSignature = null;
  formError.hidden = true;
  formError.textContent = "";

  const { sequence } = startEvaluationSubmission(state, fields);
  state.evaluation.requestSequence = sequence;
  showError("");
  report.hidden = !state.evaluation.lastSuccessfulResponse;
  render();
  const payload = buildEvaluationPayload(state);
  try {
    if (API_CONFIGURATION_ERROR) throw new ApiError(API_CONFIGURATION_ERROR, { code: "api_configuration_missing" });
    const response = await runTwoPhaseEvaluation(payload, { signal: state.evaluation.controller.signal });
    if (!isValidEvaluationResponse(response)) {
      throw new ApiError(
        "The evaluation service returned an incomplete or malformed report. Your previous completed report, if any, is preserved below.",
        { status: 200, code: "invalid_response" },
      );
    }
    applyEvaluationSuccess(state, response, sequence);
    persistLastEvaluation(response);
  } catch (error) {
    if (error instanceof ApiError && error.status === 422 && Array.isArray(error.fieldErrors) && error.fieldErrors.length > 0) {
      applyStructuredFieldIssues(error.fieldErrors, { focusFirstBlocking: true });
      applyEvaluationFailure(state, sequence, "");
      render();
      return;
    }
    const message = formatRequestError(error);
    if (error?.name === "AbortError") applyEvaluationCancellation(state, sequence, message);
    else applyEvaluationFailure(state, sequence, message);
  }
  render();
  if (state.evaluation.response && !state.evaluation.error) {
    report.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  }
}

async function initializeHealth() {
  await initializeHealthStatus({
    configurationError: API_CONFIGURATION_ERROR,
    checkHealth,
    modeBadge,
    state,
  });
}

form?.addEventListener("submit", submitEvaluation);
idea?.addEventListener("input", () => {
  acknowledgedWarningSignature = null;
  updateCharacterCount();
  if (idea.getAttribute("aria-invalid") === "true" || document.querySelector("#idea-error")?.textContent) {
    clearFieldFeedback(idea);
  }
});
geography?.addEventListener("input", () => {
  acknowledgedWarningSignature = null;
  if (geography.getAttribute("aria-invalid") === "true" || document.querySelector("#target-geography-error")?.textContent) {
    clearFieldFeedback(geography);
  }
});
customer?.addEventListener("input", () => {
  acknowledgedWarningSignature = null;
  if (customer.getAttribute("aria-invalid") === "true" || document.querySelector("#target-customer-error")?.textContent) {
    clearFieldFeedback(customer);
  }
});
cancelButton?.addEventListener("click", () => state.evaluation.controller?.abort());
document.querySelector("#retry-evaluation-button")?.addEventListener("click", () => form.requestSubmit());

for (const [input, maxLength] of [[idea, MAX_IDEA_LENGTH], [geography, MAX_GEOGRAPHY_LENGTH], [customer, MAX_TARGET_CUSTOMER_LENGTH]]) {
  input.maxLength = maxLength;
  input.addEventListener("blur", () => {
    if (input.value.trim()) validateForm();
  });
}

savedAdvisorForm?.addEventListener("submit", (event) => {
  event.preventDefault();
  openStandaloneAdvisor(savedEvaluationIdInput?.value || "");
});

advisorNavLink?.addEventListener("click", () => {
  const visibleReport = state.evaluation.response || state.evaluation.lastSuccessfulResponse;
  if (!visibleReport) return;
  const advisorTab = document.querySelector('#evaluation-nav-wrap button[data-tab-key="advisor"]');
  if (advisorTab) advisorTab.click();
});

restoreLastEvaluation();
updateCharacterCount();
render();
initializeHealth();

try {
  const params = new URLSearchParams(window.location.search);
  const urlEvalId = (params.get("evaluation_id") || "").trim();
  if (urlEvalId && !(state.evaluation.response || state.evaluation.lastSuccessfulResponse)) {
    if (savedEvaluationIdInput) savedEvaluationIdInput.value = urlEvalId;
    openStandaloneAdvisor(urlEvalId);
  }
} catch {
  // Ignore URL parsing errors.
}
