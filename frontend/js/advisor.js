/**
 * PitchCheck Agent 07 — Dual-Mode Startup Advisor UI (Vanilla JavaScript).
 *
 * Renders the Advisor tab inside the existing evaluation report without modifying
 * Agents 01–06 or the Composer. Keeps conversation history strictly in JS state.
 */

import {
  clearChildren,
  createBadge,
  createExternalLink,
  el,
  formatLabel,
  safeAddListener,
  safeSetAttr,
} from "./dom.js";
import { sendAdvisorMessage, startAdvisorSession } from "./advisor-api.js";
import { createVoiceController } from "./advisor-voice.js";
import {
  extractPublisherDomain,
  openEvidenceDrawer,
  renderAgentHeader,
  renderConfidenceIndicator,
  renderVerdictBadge,
} from "./ui_components.js";

const VERDICT_VARIANT = Object.freeze({
  GO: "succeeded",
  VALIDATE: "partial",
  PIVOT: "failed",
});

const VOICE_STATE_LABELS = Object.freeze({
  idle: "Ready — tap microphone to speak",
  listening: "Listening… speak your question",
  processing: "Thinking… consulting your evaluation",
  speaking: "Speaking response…",
  error: "Voice unavailable — you can use Text mode",
});

function renderSourcePills(container, evidenceSources) {
  const sources = Array.isArray(evidenceSources) ? evidenceSources : [];
  if (sources.length === 0) return;

  const wrap = el("div", "advisor-sources-wrap");
  wrap.append(el("span", "advisor-sources-label", "Verified Sources:"));
  const row = el("div", "advisor-source-pills");
  for (const src of sources) {
    if (!src || typeof src !== "object") continue;
    const domain = extractPublisherDomain(src.url);
    const label = domain || String(src.publisher || src.title || "Verified Source").trim();
    const btn = el("button", "pc-citation-pill");
    btn.type = "button";
    btn.title = src.title ? `${label} — ${src.title}` : label;
    btn.append(el("span", "pc-citation-pill-domain", label));
    safeAddListener(btn, "click", () => {
      openEvidenceDrawer(src, { requestedId: src.source_id || src.canonical_source_id || null });
    });
    row.append(btn);
  }
  wrap.append(row);
  container.append(wrap);
}

function renderAssessmentCard(container, sessionData) {
  clearChildren(container);
  const assessment = sessionData?.initial_assessment;
  if (!assessment) return;

  const card = el("div", "advisor-assessment-card");

  // Top verdict strip (standardized GO / VALIDATE / PIVOT badge)
  const topRow = el("div", "advisor-assessment-top");
  const verdict = String(assessment.verdict || "VALIDATE").toUpperCase();
  const verdictBadge = renderVerdictBadge(verdict) || createBadge(`Verdict: ${verdict}`, VERDICT_VARIANT[verdict] || "partial");
  topRow.append(verdictBadge);

  const confBadge = renderConfidenceIndicator(assessment.confidence);
  if (confBadge) {
    topRow.append(confBadge);
  }
  if (sessionData.advisor_status === "fallback") {
    topRow.append(createBadge("Deterministic Local Fallback", "warn"));
  } else if (sessionData.advisor_status === "demo") {
    topRow.append(createBadge("Demo Mode", "neutral"));
  } else if (sessionData.provider) {
    topRow.append(createBadge(`AI Advisor (${formatLabel(sessionData.provider)})`, "model"));
  }
  card.append(topRow);

  if (assessment.summary) {
    card.append(el("p", "advisor-summary-text", assessment.summary));
  }

  // Risks + MVP focus two-column layout
  const split = el("div", "tp-grid-two advisor-brief-grid");

  const risksBox = el("div", "tp-subcard");
  risksBox.append(el("h4", "", "Top 3 Risks"));
  const risks = Array.isArray(assessment.top_risks) ? assessment.top_risks.slice(0, 3) : [];
  if (risks.length === 0) {
    risksBox.append(el("p", "empty-note", "No specific risks were recorded in the saved evaluation."));
  } else {
    const ul = el("ul", "advisor-bullet-list");
    for (const r of risks) ul.append(el("li", "", r));
    risksBox.append(ul);
  }
  split.append(risksBox);

  const mvpBox = el("div", "tp-subcard");
  mvpBox.append(el("h4", "", "Recommended MVP Focus"));
  mvpBox.append(
    el(
      "p",
      "advisor-mvp-text",
      assessment.recommended_mvp_focus || "MVP guidance was unavailable in the saved evaluation.",
    ),
  );
  split.append(mvpBox);
  card.append(split);

  // 30-Day 4-week action plan
  const plan = Array.isArray(assessment.action_plan) ? assessment.action_plan : [];
  if (plan.length > 0) {
    const planWrap = el("div", "advisor-plan-section");
    planWrap.append(el("h4", "tp-subsection-title", "30-Day Weekly Action Plan"));
    const planGrid = el("div", "advisor-plan-grid");
    for (const wk of plan) {
      const wCard = el("div", "tp-subcard advisor-week-card");
      wCard.append(el("span", "advisor-week-kicker", wk.week || "Week"));
      wCard.append(el("h5", "advisor-week-focus", wk.focus || ""));
      if (Array.isArray(wk.actions) && wk.actions.length > 0) {
        const ul = el("ul", "advisor-bullet-list");
        for (const act of wk.actions) ul.append(el("li", "", act));
        wCard.append(ul);
      }
      planGrid.append(wCard);
    }
    planWrap.append(planGrid);
    card.append(planWrap);
  }

  // Verified sources (readable title pills only — no raw csrc_* IDs)
  renderSourcePills(card, sessionData.evidence_sources);

  // Limitations if any
  const limitations = Array.isArray(sessionData.limitations) ? sessionData.limitations : [];
  if (limitations.length > 0) {
    const limBox = el("div", "tp-callout tp-callout-info advisor-limitations-box");
    limBox.append(el("strong", "", "Advisor Limitations & Uncertainties"));
    const ul = el("ul", "advisor-bullet-list");
    for (const lim of limitations) ul.append(el("li", "", lim));
    limBox.append(ul);
    card.append(limBox);
  }

  container.append(card);
}

/**
 * Render the Agent 07 Startup Advisor section and return `{ card, activate }`.
 * `activate()` can be invoked when the user switches to the Advisor tab so the
 * initial session loads on demand without firing unwanted LLM calls upfront.
 */
export function renderAdvisorSection(evaluationResponse) {
  const evaluationId =
    evaluationResponse?.metadata?.evaluation_id ||
    evaluationResponse?.metadata?.run_id ||
    "";

  const card = el("section", "report-section-card advisor-section");
  card.id = "startup-advisor";

  // Unified Agent 07 Header
  card.append(
    renderAgentHeader({
      agentNumber: "07",
      phase: "OPTIONAL STARTUP ADVISOR",
      title: "Dual-Mode Startup Advisor",
      subtitle:
        "Ask follow-up questions by voice or text. Answers stay strictly grounded in your persisted PitchCheck evaluation with zero fabricated citations.",
      icon: "07",
    }),
  );

  if (!evaluationId) {
    card.append(
      el(
        "p",
        "empty-note",
        "Startup Advisor requires a completed evaluation ID. Run an evaluation first.",
      ),
    );
    return { card, activate: () => {}, deactivate: () => {} };
  }

  // Local JS state (no DB table required for prototype)
  const state = {
    sessionLoaded: false,
    sessionLoading: false,
    sessionData: null,
    sending: false,
    mode: "text", // "text" | "voice"
    history: [], // [{ role: "user" | "advisor", text, spoken_response?, intent?, verdict?, action_items?, confidence?, evidence_sources?, advisor_status? }]
  };

  // Status / error callout
  const errorBox = el("div", "tp-callout tp-callout-danger advisor-error-banner");
  safeSetAttr(errorBox, "role", "alert");
  errorBox.hidden = true;
  card.append(errorBox);

  function showError(msg) {
    if (!msg) {
      errorBox.hidden = true;
      errorBox.textContent = "";
      return;
    }
    errorBox.textContent = msg;
    errorBox.hidden = false;
  }

  // Assessment container
  const assessmentHost = el("div", "advisor-assessment-host");
  const launchWrap = el("div", "advisor-launch-box");
  const launchBtn = el("button", "primary-button advisor-launch-btn", "Load Advisor Assessment");
  launchBtn.type = "button";
  launchWrap.append(
    el(
      "p",
      "advisor-launch-note",
      "Generate a verdict (GO / VALIDATE / PIVOT), top risks, MVP focus, and 30-day plan directly from your saved evaluation.",
    ),
    launchBtn,
  );
  assessmentHost.append(launchWrap);
  card.append(assessmentHost);

  // Dual-mode Chat Workspace
  const chatWrap = el("div", "advisor-chat-workspace");

  // Mode toggle bar
  const modeBar = el("div", "advisor-mode-bar");
  const textModeBtn = el("button", "orchestration-filter-tab is-active", "Text Mode");
  textModeBtn.type = "button";
  const voiceModeBtn = el("button", "orchestration-filter-tab", "Talk to me (Voice)");
  voiceModeBtn.type = "button";
  modeBar.append(textModeBtn, voiceModeBtn);
  chatWrap.append(modeBar);

  // Message thread
  const threadEl = el("div", "advisor-chat-thread");
  safeSetAttr(threadEl, "aria-live", "polite");
  threadEl.append(
    el(
      "p",
      "empty-note advisor-thread-placeholder",
      "Ask about your verdict, top risks, MVP priorities, GTM channels, or pricing strategy.",
    ),
  );
  chatWrap.append(threadEl);

  // Voice controls panel (visible in Voice-first mode)
  const voicePanel = el("div", "advisor-voice-panel");
  voicePanel.hidden = true;

  const micBtn = el("button", "advisor-mic-button", "Hold / Tap to Talk");
  micBtn.type = "button";
  const stopAudioBtn = el("button", "ghost-button advisor-stop-audio-btn", "Stop Speaking");
  stopAudioBtn.type = "button";
  stopAudioBtn.hidden = true;
  const voiceStatusEl = el("p", "advisor-voice-status", VOICE_STATE_LABELS.idle);
  voicePanel.append(micBtn, stopAudioBtn, voiceStatusEl);
  chatWrap.append(voicePanel);

  // Text input panel (visible in Text mode, and always available as fallback)
  const textForm = el("form", "advisor-text-form");
  const textInput = el("input", "advisor-text-input");
  textInput.type = "text";
  textInput.maxLength = 1500;
  textInput.placeholder = "Ask your Startup Advisor (e.g., What should I validate in Week 1?)";
  const sendBtn = el("button", "primary-button advisor-send-btn", "Send");
  sendBtn.type = "submit";
  textForm.append(textInput, sendBtn);
  chatWrap.append(textForm);

  card.append(chatWrap);

  // Modular voice controller
  const voice = createVoiceController({
    onStateChange: (vState) => {
      voiceStatusEl.textContent = VOICE_STATE_LABELS[vState] || VOICE_STATE_LABELS.idle;
      micBtn.classList.toggle("is-listening", vState === "listening");
      micBtn.disabled = state.sending || vState === "processing";
      micBtn.textContent =
        vState === "listening"
          ? "Listening… Tap to Stop"
          : vState === "processing"
            ? "Processing…"
            : "Tap to Talk";
      stopAudioBtn.hidden = vState !== "speaking";
      updateListenButtons();
    },
    onError: (msg) => {
      showError(msg);
    },
  });

  if (!voice.support.sttSupported) {
    voiceStatusEl.textContent =
      "Browser speech recognition is unavailable here. Switch to Text Mode to chat.";
    micBtn.disabled = true;
  }

  function updateListenButtons() {
    const activeKey = voice.getActiveMessageKey();
    const isSpeaking = voice.getState() === "speaking";
    for (const btn of threadEl.querySelectorAll(".advisor-listen-btn")) {
      const key = btn.getAttribute("data-msg-key");
      const playingThis = isSpeaking && key && key === activeKey;
      btn.textContent = playingThis ? "Stop" : "Listen";
    }
  }

  function renderThread() {
    clearChildren(threadEl);
    if (state.history.length === 0) {
      threadEl.append(
        el(
          "p",
          "empty-note advisor-thread-placeholder",
          "Ask about your verdict, top risks, MVP priorities, GTM channels, or pricing strategy.",
        ),
      );
      return;
    }

    state.history.forEach((msg, idx) => {
      const bubble = el(
        "div",
        `advisor-msg ${msg.role === "user" ? "advisor-msg-user" : "advisor-msg-advisor"}`,
      );
      const metaRow = el("div", "advisor-msg-meta");
      metaRow.append(
        el("span", "advisor-msg-role", msg.role === "user" ? "You" : "Startup Advisor"),
      );
      if (msg.role === "advisor") {
        if (msg.verdict) {
          metaRow.append(
            renderVerdictBadge(msg.verdict) ||
              createBadge(msg.verdict, VERDICT_VARIANT[msg.verdict] || "partial"),
          );
        }
        if (msg.intent) {
          metaRow.append(createBadge(formatLabel(msg.intent), "neutral"));
        }
        if (msg.advisor_status === "fallback") {
          metaRow.append(createBadge("Fallback", "warn"));
        }
        if (voice.support.ttsSupported && msg.spoken_response) {
          const msgKey = `msg_${idx}`;
          const listenBtn = el("button", "ghost-button advisor-listen-btn", "Listen");
          listenBtn.type = "button";
          safeSetAttr(listenBtn, "data-msg-key", msgKey);
          safeAddListener(listenBtn, "click", () => {
            if (voice.getState() === "speaking" && voice.getActiveMessageKey() === msgKey) {
              voice.stopSpeaking();
            } else {
              showError("");
              voice.speak(msg.spoken_response, { messageKey: msgKey });
            }
          });
          metaRow.append(listenBtn);
        }
      }
      bubble.append(metaRow);

      bubble.append(el("p", "advisor-msg-text", msg.text));

      if (Array.isArray(msg.action_items) && msg.action_items.length > 0) {
        const actWrap = el("div", "advisor-msg-actions");
        actWrap.append(el("strong", "", "Next Steps:"));
        const ul = el("ul", "advisor-bullet-list");
        for (const item of msg.action_items) ul.append(el("li", "", item));
        actWrap.append(ul);
        bubble.append(actWrap);
      }

      if (msg.role === "advisor" && Array.isArray(msg.evidence_sources) && msg.evidence_sources.length > 0) {
        renderSourcePills(bubble, msg.evidence_sources);
      }

      threadEl.append(bubble);
    });

    if (state.sending) {
      threadEl.append(el("p", "advisor-typing-note", "Startup Advisor is reviewing your evaluation…"));
    }
    threadEl.scrollTop = threadEl.scrollHeight;
    updateListenButtons();
  }

  function setMode(nextMode) {
    state.mode = nextMode;
    voice.stopListening({ submit: false });
    if (nextMode === "text") {
      voice.stopSpeaking();
    }
    textModeBtn.classList.toggle("is-active", nextMode === "text");
    voiceModeBtn.classList.toggle("is-active", nextMode === "voice");
    voicePanel.hidden = nextMode !== "voice";
    textForm.hidden = nextMode !== "text";
  }

  async function loadSession() {
    if (state.sessionLoaded || state.sessionLoading) return;
    state.sessionLoading = true;
    showError("");
    clearChildren(assessmentHost);
    assessmentHost.append(
      el("p", "advisor-loading-note", "Loading Startup Advisor brief from your saved evaluation…"),
    );

    try {
      const data = await startAdvisorSession(evaluationId);
      state.sessionLoaded = true;
      state.sessionData = data;
      renderAssessmentCard(assessmentHost, data);
    } catch (err) {
      clearChildren(assessmentHost);
      const retryBtn = el("button", "ghost-button ghost-button-accent", "Retry Advisor Brief");
      retryBtn.type = "button";
      safeAddListener(retryBtn, "click", () => loadSession());
      assessmentHost.append(retryBtn);
      showError(err?.message || "Unable to load Startup Advisor session.");
    } finally {
      state.sessionLoading = false;
    }
  }

  async function submitUserText(rawText, { autoSpeak = false } = {}) {
    const cleaned = String(rawText || "").trim();
    if (!cleaned || state.sending) return;

    showError("");
    state.sending = true;
    sendBtn.disabled = true;
    textInput.disabled = true;
    micBtn.disabled = true;

    const priorHistory = state.history.slice(-8).map((m) => ({ role: m.role, text: m.text }));
    state.history.push({ role: "user", text: cleaned });
    renderThread();

    try {
      const reply = await sendAdvisorMessage(evaluationId, {
        message: cleaned,
        history: priorHistory,
      });
      state.history.push({
        role: "advisor",
        text: reply.text_response,
        spoken_response: reply.spoken_response,
        intent: reply.intent,
        verdict: reply.verdict,
        action_items: reply.action_items || [],
        confidence: reply.confidence,
        evidence_sources: reply.evidence_sources || [],
        advisor_status: reply.advisor_status,
      });
      renderThread();

      if (autoSpeak && voice.support.ttsSupported && reply.spoken_response) {
        voice.speak(reply.spoken_response, {
          messageKey: `msg_${state.history.length - 1}`,
        });
      } else {
        voice.setState("idle");
      }
    } catch (err) {
      voice.setState("idle");
      showError(err?.message || "Startup Advisor could not answer right now. Please try again.");
    } finally {
      state.sending = false;
      sendBtn.disabled = false;
      textInput.disabled = false;
      micBtn.disabled = !voice.support.sttSupported;
      renderThread();
    }
  }

  // Wire events
  safeAddListener(launchBtn, "click", () => loadSession());
  safeAddListener(textModeBtn, "click", () => setMode("text"));
  safeAddListener(voiceModeBtn, "click", () => setMode("voice"));

  safeAddListener(textForm, "submit", (event) => {
    event.preventDefault();
    const val = textInput.value;
    if (!val.trim() || state.sending) return;
    textInput.value = "";
    submitUserText(val, { autoSpeak: false });
  });

  safeAddListener(micBtn, "click", () => {
    if (state.sending) return;
    if (voice.getState() === "listening") {
      voice.stopListening({ submit: true });
      return;
    }
    showError("");
    voice.startListening({
      onInterim: ({ combinedTranscript }) => {
        if (combinedTranscript) {
          voiceStatusEl.textContent = `Listening… "${combinedTranscript}"`;
          textInput.value = combinedTranscript;
        }
      },
      onTranscript: (transcript) => {
        textInput.value = "";
        submitUserText(transcript, { autoSpeak: true });
      },
      onEmpty: () => {
        textInput.value = "";
        showError("No speech detected. Tap the microphone and try again.");
      },
    });
  });

  safeAddListener(stopAudioBtn, "click", () => {
    voice.stopSpeaking();
  });

  return {
    card,
    activate: () => {
      if (!state.sessionLoaded && !state.sessionLoading) {
        loadSession();
      }
    },
    deactivate: () => {
      voice.stopListening();
      voice.stopSpeaking();
    },
    getSnapshot: () => ({
      sessionLoaded: state.sessionLoaded,
      sessionData: state.sessionData,
      history: state.history.map((m) => ({ ...m })),
    }),
  };
}
