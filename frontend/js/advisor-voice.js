/**
 * Modular voice layer for PitchCheck Agent 07 (Startup Advisor).
 *
 * Uses browser-native SpeechRecognition / webkitSpeechRecognition and
 * window.speechSynthesis with silence-debounced capture (continuous + interim
 * results accumulated until 1.8s of silence or manual Stop).
 * Completely decoupled from Advisor UI and backend API logic so Cloudflare
 * STT/TTS or another voice provider can be swapped in later behind the same
 * controller interface.
 */

const SILENCE_DEBOUNCE_MS = 1800;

export function checkVoiceSupport() {
  const win = typeof window !== "undefined" ? window : null;
  const SpeechRecognitionCtor = win
    ? win.SpeechRecognition || win.webkitSpeechRecognition || null
    : null;
  const speechSynthesisSupported = Boolean(win && "speechSynthesis" in win && win.SpeechSynthesisUtterance);
  return {
    sttSupported: Boolean(SpeechRecognitionCtor),
    ttsSupported: speechSynthesisSupported,
    SpeechRecognitionCtor,
  };
}

function mapRecognitionError(errorCode) {
  switch (errorCode) {
    case "not-allowed":
    case "service-not-allowed":
      return "Microphone permission was denied. Enable microphone access or switch to Text mode.";
    case "no-speech":
      return "No speech was detected. Tap the microphone and try speaking again.";
    case "audio-capture":
      return "No microphone was found on this device. You can continue in Text mode.";
    case "network":
      return "Browser speech recognition encountered a network issue. Try again or use Text mode.";
    case "aborted":
      return "";
    default:
      return "Speech recognition could not complete. Try again or switch to Text mode.";
  }
}

export function createVoiceController({ lang = "en-US", onStateChange = null, onError = null } = {}) {
  const support = checkVoiceSupport();
  let state = "idle";
  let activeRecognition = null;
  let activeUtterance = null;
  let activeMessageKey = null;
  let silenceTimerId = null;
  let activeSession = null;

  function clearSilenceTimer() {
    if (silenceTimerId !== null && typeof window !== "undefined") {
      window.clearTimeout(silenceTimerId);
    }
    silenceTimerId = null;
  }

  function setState(nextState) {
    state = nextState;
    if (typeof onStateChange === "function") {
      onStateChange(nextState, { activeMessageKey });
    }
  }

  function emitError(message) {
    if (!message) return;
    setState("error");
    if (typeof onError === "function") {
      onError(message);
    }
  }

  function stopSpeaking() {
    if (support.ttsSupported && typeof window !== "undefined") {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore browser cancel errors.
      }
    }
    activeUtterance = null;
    activeMessageKey = null;
    if (state === "speaking") {
      setState("idle");
    }
  }

  function finalizeSession(session, { submit = false } = {}) {
    if (!session || session.closed) return;
    session.closed = true;
    clearSilenceTimer();

    const rec = activeRecognition;
    activeRecognition = null;
    activeSession = null;

    if (rec) {
      try {
        rec.stop();
      } catch {
        // Ignore already-stopped recognition instances.
      }
    }

    const transcript = session.latestTranscript.trim();
    if (submit && transcript) {
      setState("processing");
      if (typeof session.onTranscript === "function") {
        session.onTranscript(transcript);
      }
      return;
    }

    if (state === "listening") {
      setState("idle");
    }
  }

  function stopListening({ submit = false } = {}) {
    clearSilenceTimer();
    if (activeSession) {
      finalizeSession(activeSession, { submit });
      return;
    }
    if (activeRecognition) {
      const rec = activeRecognition;
      activeRecognition = null;
      try {
        rec.stop();
      } catch {
        // Ignore already-stopped recognition instances.
      }
    }
    if (state === "listening") {
      setState("idle");
    }
  }

  function startListening({ onTranscript, onInterim, onEmpty } = {}) {
    if (!support.sttSupported || !support.SpeechRecognitionCtor) {
      emitError("Speech recognition is not supported in this browser. Use Text mode instead.");
      return false;
    }
    if (state === "listening" || state === "processing") {
      return false;
    }

    stopSpeaking();
    clearSilenceTimer();

    const session = {
      closed: false,
      latestTranscript: "",
      onTranscript,
      onInterim,
      onEmpty,
    };

    try {
      const recognition = new support.SpeechRecognitionCtor();
      recognition.lang = lang;
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.maxAlternatives = 1;
      activeRecognition = recognition;
      activeSession = session;

      const scheduleSilenceStop = () => {
        clearSilenceTimer();
        if (session.closed || typeof window === "undefined") return;
        silenceTimerId = window.setTimeout(() => {
          silenceTimerId = null;
          finalizeSession(session, { submit: Boolean(session.latestTranscript.trim()) });
        }, SILENCE_DEBOUNCE_MS);
      };

      recognition.onstart = () => {
        if (session.closed) return;
        setState("listening");
      };

      recognition.onresult = (event) => {
        if (session.closed) return;
        let finalText = "";
        let interimText = "";
        const results = event?.results;
        if (results) {
          for (let i = 0; i < results.length; i += 1) {
            const chunk = String(results[i]?.[0]?.transcript || "").trim();
            if (!chunk) continue;
            if (results[i].isFinal) {
              finalText = finalText ? `${finalText} ${chunk}` : chunk;
            } else {
              interimText = interimText ? `${interimText} ${chunk}` : chunk;
            }
          }
        }

        const combined = [finalText, interimText].filter(Boolean).join(" ").replace(/\s+/g, " ").trim();
        session.latestTranscript = combined;

        if (typeof session.onInterim === "function") {
          session.onInterim({
            finalTranscript: finalText,
            interimTranscript: interimText,
            combinedTranscript: combined,
          });
        }

        scheduleSilenceStop();
      };

      recognition.onerror = (event) => {
        clearSilenceTimer();
        if (session.closed) return;
        session.closed = true;
        activeRecognition = null;
        activeSession = null;
        const friendly = mapRecognitionError(event?.error);
        if (friendly) {
          emitError(friendly);
        } else {
          setState("idle");
        }
      };

      recognition.onend = () => {
        clearSilenceTimer();
        if (session.closed) return;
        session.closed = true;
        activeRecognition = null;
        activeSession = null;

        const transcript = session.latestTranscript.trim();
        if (transcript) {
          setState("processing");
          if (typeof session.onTranscript === "function") {
            session.onTranscript(transcript);
          }
          return;
        }

        if (state === "listening") {
          setState("idle");
          if (typeof session.onEmpty === "function") {
            session.onEmpty();
          }
        }
      };

      recognition.start();
      return true;
    } catch {
      clearSilenceTimer();
      session.closed = true;
      activeRecognition = null;
      activeSession = null;
      emitError("Could not start microphone listening. Check browser permissions or use Text mode.");
      return false;
    }
  }

  function speak(text, { messageKey = null, onEnd = null } = {}) {
    const cleaned = String(text || "").trim();
    if (!cleaned) return false;
    if (!support.ttsSupported || typeof window === "undefined") {
      emitError("Speech playback is not supported in this browser.");
      return false;
    }

    stopListening();
    stopSpeaking();

    try {
      const utterance = new window.SpeechSynthesisUtterance(cleaned);
      utterance.lang = lang;
      utterance.rate = 1.0;
      activeUtterance = utterance;
      activeMessageKey = messageKey;

      utterance.onstart = () => {
        setState("speaking");
      };
      utterance.onend = () => {
        activeUtterance = null;
        activeMessageKey = null;
        setState("idle");
        if (typeof onEnd === "function") onEnd();
      };
      utterance.onerror = () => {
        activeUtterance = null;
        activeMessageKey = null;
        emitError("Unable to play voice audio in this browser.");
      };

      setState("speaking");
      window.speechSynthesis.speak(utterance);
      return true;
    } catch {
      activeUtterance = null;
      activeMessageKey = null;
      emitError("Unable to start speech playback.");
      return false;
    }
  }

  return {
    support,
    getState: () => state,
    getActiveMessageKey: () => activeMessageKey,
    setState,
    startListening,
    stopListening,
    speak,
    stopSpeaking,
  };
}
