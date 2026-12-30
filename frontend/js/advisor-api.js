/**
 * API client for PitchCheck Agent 07 — Startup Advisor endpoints.
 * Reuses existing API configuration and error extraction conventions.
 */

import { API_BASE, API_CONFIGURATION_ERROR } from "./config.js";
import { ApiError, NetworkError, RequestTimeoutError, extractApiError } from "./api.js";

const ADVISOR_TIMEOUT_MS = 60_000;

function advisorUrl(evaluationId, suffix) {
  if (!API_BASE) {
    throw new ApiError(
      API_CONFIGURATION_ERROR || "Backend URL is not configured.",
      { status: 0, code: "api_not_configured" },
    );
  }
  const encoded = encodeURIComponent(String(evaluationId || "").trim());
  if (!encoded) {
    throw new ApiError("Missing evaluation ID for Startup Advisor.", {
      status: 400,
      code: "missing_evaluation_id",
    });
  }
  return `${API_BASE}/api/v1/evaluations/${encoded}/advisor/${suffix}`;
}

async function postAdvisorJson(url, body = null, { signal = null } = {}) {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort("timeout"), ADVISOR_TIMEOUT_MS);
  const onAbort = () => controller.abort("cancelled");
  if (signal) {
    if (signal.aborted) {
      window.clearTimeout(timeoutId);
      throw new DOMException("Advisor request cancelled.", "AbortError");
    }
    signal.addEventListener("abort", onAbort, { once: true });
  }

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: body !== null ? JSON.stringify(body) : "{}",
      signal: controller.signal,
    });

    let parsed = null;
    try {
      parsed = await response.json();
    } catch {
      parsed = null;
    }

    if (!response.ok) {
      throw extractApiError(parsed, response.status);
    }
    return parsed;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err?.name === "AbortError" || controller.signal.aborted) {
      if (controller.signal.reason === "timeout") {
        throw new RequestTimeoutError(
          "The Startup Advisor request timed out. Please try again.",
        );
      }
      throw new DOMException("Advisor request cancelled.", "AbortError");
    }
    throw new NetworkError("Unable to reach the Startup Advisor endpoint.");
  } finally {
    window.clearTimeout(timeoutId);
    if (signal) signal.removeEventListener("abort", onAbort);
  }
}

export async function startAdvisorSession(evaluationId, { signal = null } = {}) {
  const url = advisorUrl(evaluationId, "session");
  return postAdvisorJson(url, {}, { signal });
}

export async function sendAdvisorMessage(
  evaluationId,
  { message, history = [] },
  { signal = null } = {},
) {
  const url = advisorUrl(evaluationId, "message");
  const boundedHistory = Array.isArray(history)
    ? history
        .slice(-8)
        .filter((t) => t && (t.role === "user" || t.role === "advisor") && typeof t.text === "string" && t.text.trim())
        .map((t) => ({ role: t.role, text: t.text.trim() }))
    : [];
  return postAdvisorJson(
    url,
    { message: String(message || "").trim(), history: boundedHistory },
    { signal },
  );
}
