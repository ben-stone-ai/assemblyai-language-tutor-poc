// --- DOM References ---
const statusIndicator = document.getElementById("statusIndicator");
const statusText = document.getElementById("statusText");
const headerElapsed = document.getElementById("headerElapsed");
const headerCost = document.getElementById("headerCost");
const headerProjected = document.getElementById("headerProjected");
const toggleInspectorBtn = document.getElementById("toggleInspectorBtn");

const languageSelect = document.getElementById("languageSelect");
const regionSelect = document.getElementById("regionSelect");
const llmModelSelect = document.getElementById("llmModelSelect");
let defaultSttModel = "assemblyai-stt-3-7-realtime-agent";
const ttsVoiceSelect = document.getElementById("ttsVoiceSelect");
const customVoiceInput = document.getElementById("customVoiceInput");

const minSilenceRange = document.getElementById("minSilenceRange");
const minSilenceVal = document.getElementById("minSilenceVal");
const maxSilenceRange = document.getElementById("maxSilenceRange");
const maxSilenceVal = document.getElementById("maxSilenceVal");
const vadRange = document.getElementById("vadRange");
const vadVal = document.getElementById("vadVal");

const agentContextToggle = document.getElementById("agentContextToggle");
const agentContextLabel = document.getElementById("agentContextLabel");
const gradingBackendSelect = document.getElementById("gradingBackendSelect");
const gradingBackendHint = document.getElementById("gradingBackendHint");
const strictnessSelect = document.getElementById("strictnessSelect");
const strictnessRange = document.getElementById("strictnessRange");
const strictnessVal = document.getElementById("strictnessVal");

const stackSttPill = document.getElementById("stackSttPill");
const stackLlmPill = document.getElementById("stackLlmPill");
const stackTtsPill = document.getElementById("stackTtsPill");
const bargeInBadge = document.getElementById("bargeInBadge");

const captionWho = document.getElementById("captionWho");
const captionText = document.getElementById("captionText");
const phraseList = document.getElementById("phraseList");
const micSelect = document.getElementById("micSelect");
const micMeter = document.getElementById("micMeter");
const muteWhileSpeaking = document.getElementById("muteWhileSpeaking");
const callBtn = document.getElementById("callBtn");
const textInput = document.getElementById("textInput");
const sendTextBtn = document.getElementById("sendTextBtn");

const settingsBtn = document.getElementById("settingsBtn");
const closeSettingsBtn = document.getElementById("closeSettingsBtn");
const settingsOverlay = document.getElementById("settingsOverlay");

const tabTelemetry = document.getElementById("tabTelemetry");
const tabEvents = document.getElementById("tabEvents");
const panelTelemetry = document.getElementById("panelTelemetry");
const panelEvents = document.getElementById("panelEvents");
const clearWireBtn = document.getElementById("clearWireBtn");
const wireLog = document.getElementById("wireLog");

// Telemetry DOM
const sessionClock = document.getElementById("sessionClock");
const metricSttTtfs = document.getElementById("metricSttTtfs");
const metricLlmTtft = document.getElementById("metricLlmTtft");
const metricTtsTtfa = document.getElementById("metricTtsTtfa");
const metricV2V = document.getElementById("metricV2V");
const metricV2VPct = document.getElementById("metricV2VPct");
const metricConf = document.getElementById("metricConf");
const metricCost1k = document.getElementById("metricCost1k");
const metricSttCost = document.getElementById("metricSttCost");
const metricStt1k = document.getElementById("metricStt1k");
const metricTtsCost = document.getElementById("metricTtsCost");
const metricTts1k = document.getElementById("metricTts1k");
const metricSessionCost = document.getElementById("metricSessionCost");
const metricTotal1k = document.getElementById("metricTotal1k");
const metricChars = document.getElementById("metricChars");
const evalCard = document.getElementById("evalCard");
const evalSummary = document.getElementById("evalSummary");

// --- Runtime State ---
let ws = null;
let sessionActive = false;
let sessionStartedAt = 0;
let micStream = null;
let micCtx = null;
let micWorkletNode = null;
let playbackCtx = null;
let nextPlayTime = 0;
let activeAudioSources = [];
let isAgentAudioPlaying = false;
let activePhraseCard = null;
let gradingStartedAt = 0;
let ttsSampleRate = 24000;
let idleTimeoutSeconds = 90;
let azureConfigured = false;
let endpointDebounceTimer = null;
let strictnessDebounceTimer = null;

// Inline AudioWorklet processor: resamples browser mic Float32 -> 16kHz Int16 PCM (100ms chunks)
const WORKLET_CODE = `
  class Pcm16kProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      this.targetRate = 16000;
      this.chunkSize = 1600; // 100ms at 16kHz
      this.buffer = [];
      this.ratio = sampleRate / this.targetRate;
      this.phase = 0;
    }
    process(inputs) {
      const input = inputs[0];
      if (!input || !input[0]) return true;
      const samples = input[0];
      let sumSq = 0;
      for (let i = 0; i < samples.length; i++) sumSq += samples[i] * samples[i];
      const rms = Math.sqrt(sumSq / samples.length);

      while (this.phase < samples.length) {
        const idx = Math.floor(this.phase);
        const s = Math.max(-1, Math.min(1, samples[idx]));
        this.buffer.push(s < 0 ? s * 0x8000 : s * 0x7fff);
        this.phase += this.ratio;
      }
      this.phase -= samples.length;

      if (this.buffer.length >= this.chunkSize) {
        const out = new Int16Array(this.chunkSize);
        for (let i = 0; i < this.chunkSize; i++) out[i] = this.buffer[i];
        this.buffer = this.buffer.slice(this.chunkSize);
        this.port.postMessage({ pcm: out.buffer, rms }, [out.buffer]);
      }
      return true;
    }
  }
  registerProcessor("pcm16k-processor", Pcm16kProcessor);
`;

// --- Helpers ---
function formatClock(totalSeconds) {
  const s = Math.max(0, Math.floor(totalSeconds));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

function setStatus(state, label) {
  statusIndicator.className = "status" + (state ? ` ${state}` : "");
  statusText.textContent = label || state || "idle";
}

function activeVoiceId() {
  const custom = customVoiceInput.value.trim();
  return custom || ttsVoiceSelect.value || "aai-kyla";
}

function updateStackAndCodePreview() {
  const region = regionSelect.value;
  const sttModel = defaultSttModel;
  const llmModel = llmModelSelect.value;
  const voiceId = activeVoiceId();
  const minSil = Number(minSilenceRange.value);
  const maxSil = Number(maxSilenceRange.value);
  const vad = Number(vadRange.value).toFixed(2);

  stackSttPill.textContent = "STT-3.7 Agent";
  stackLlmPill.textContent = llmModel;
  stackTtsPill.textContent = `TTS-1 (${region.toUpperCase()})`;

  // Update projected $/1,000 min badge before starting
  if (!sessionActive) {
    const stt1k = 7.5;
    const tts1k = 1.8;
    const proj1k = stt1k + tts1k;
    headerProjected.textContent = `~$${proj1k.toFixed(2)} / 1,000 min`;
    metricCost1k.textContent = `$${proj1k.toFixed(2)} / 1,000 min`;
    metricStt1k.textContent = `$${stt1k.toFixed(2)}`;
    metricTts1k.textContent = `$${tts1k.toFixed(2)}`;
    metricTotal1k.textContent = `$${proj1k.toFixed(2)}`;
  }
}

// --- Settings Overlay & Right Inspector Controls ---
function setSettingsOpen(open) {
  settingsOverlay.hidden = !open;
  settingsBtn.classList.toggle("active", open);
  settingsBtn.setAttribute("aria-expanded", String(open));
}
settingsBtn.addEventListener("click", () => {
  setSettingsOpen(settingsOverlay.hidden);
});
closeSettingsBtn.addEventListener("click", () => setSettingsOpen(false));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !settingsOverlay.hidden) {
    setSettingsOpen(false);
  }
});

function selectTab(name) {
  tabTelemetry.classList.toggle("on", name === "telemetry");
  tabEvents.classList.toggle("on", name === "events");
  panelTelemetry.hidden = name !== "telemetry";
  panelEvents.hidden = name !== "events";
  clearWireBtn.hidden = name !== "events";
}
tabTelemetry.addEventListener("click", () => selectTab("telemetry"));
tabEvents.addEventListener("click", () => selectTab("events"));

toggleInspectorBtn.addEventListener("click", () => {
  const hidden = document.body.classList.toggle("no-side");
  toggleInspectorBtn.textContent = hidden ? "Show inspector" : "Hide inspector";
});

// --- Microphone Enumeration ---
async function populateMicrophones() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const inputs = devices.filter((d) => d.kind === "audioinput");
    const prev = micSelect.value;
    micSelect.innerHTML = `<option value="">Default microphone</option>`;
    inputs.forEach((d, idx) => {
      if (!d.deviceId) return;
      const opt = document.createElement("option");
      opt.value = d.deviceId;
      opt.textContent = d.label || `Microphone ${idx + 1}`;
      micSelect.appendChild(opt);
    });
    if (prev) micSelect.value = prev;
  } catch (_) {}
}

// --- Load Server Config & Committed Eval Fixtures ---
async function loadInitialConfig() {
  try {
    const res = await fetch("/api/config");
    const cfg = await res.json();
    ttsSampleRate = cfg.tts_sample_rate || 24000;
    idleTimeoutSeconds = cfg.idle_timeout_seconds || 90;

    regionSelect.value = cfg.default_region || "eu";
    defaultSttModel = cfg.default_stt_model || "assemblyai-stt-3-7-realtime-agent";
    llmModelSelect.value = cfg.default_llm_model || "gemma-4-31b";

    if (cfg.default_min_turn_silence != null) {
      minSilenceRange.value = String(cfg.default_min_turn_silence);
      minSilenceVal.textContent = `${cfg.default_min_turn_silence} ms`;
    }
    if (cfg.default_max_turn_silence != null) {
      maxSilenceRange.value = String(cfg.default_max_turn_silence);
      maxSilenceVal.textContent = `${cfg.default_max_turn_silence} ms`;
    }
    if (cfg.default_vad_threshold != null) {
      vadRange.value = String(cfg.default_vad_threshold);
      vadVal.textContent = Number(cfg.default_vad_threshold).toFixed(2);
    }
    azureConfigured = Boolean(cfg.azure_configured);
    if (cfg.default_pronunciation_backend) {
      gradingBackendSelect.value = cfg.default_pronunciation_backend;
    }
    updateBackendHint(gradingBackendSelect.value);
    if (cfg.default_pronunciation_strictness) {
      strictnessSelect.value = cfg.default_pronunciation_strictness;
    }
    if (cfg.default_pronunciation_pass_pct != null) {
      strictnessRange.value = String(cfg.default_pronunciation_pass_pct);
      strictnessVal.textContent = `${cfg.default_pronunciation_pass_pct}%`;
    }

    if (Array.isArray(cfg.tts_voices) && cfg.tts_voices.length > 0) {
      ttsVoiceSelect.innerHTML = "";
      cfg.tts_voices.forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = `${v.id} (${v.label})`;
        ttsVoiceSelect.appendChild(opt);
      });
      if (cfg.tts_voice_id) {
        const exists = Array.from(ttsVoiceSelect.options).some((o) => o.value === cfg.tts_voice_id);
        if (exists) ttsVoiceSelect.value = cfg.tts_voice_id;
        else customVoiceInput.value = cfg.tts_voice_id;
      }
    }

    sessionClock.textContent = `0.0s active | Auto-closes after ${idleTimeoutSeconds}s idle`;

    if (!cfg.api_key_configured) {
      appendSystemLine("Config", "ASSEMBLYAI_API_KEY is not configured in poc/.env.");
    }

    if (cfg.latest_eval && cfg.latest_eval.summary) {
      renderEvalSnapshot(cfg.latest_eval);
    }
    updateStackAndCodePreview();
    populateMicrophones();
  } catch (err) {
    console.error("Failed to load config:", err);
  }
}

function renderEvalSnapshot(report) {
  const s = report.summary || {};
  const m = report.metrics || {};
  const tts = report.tts || {};
  evalCard.style.display = "flex";

  const wer = s.overall_wer_pct != null ? `${Number(s.overall_wer_pct).toFixed(1)}%` : "--";
  const recall = s.target_phrase_recall_pct != null ? `${Math.round(Number(s.target_phrase_recall_pct))}%` : "--";
  const recallDetail = (m.target_phrases_matched != null && m.target_phrases_total != null)
    ? `Foreign phrases understood accurately (${m.target_phrases_matched}/${m.target_phrases_total})`
    : "Foreign phrases understood accurately";
  const cutoff = s.premature_cutoff_rate_pct != null ? `${Number(s.premature_cutoff_rate_pct).toFixed(1)}%` : "--";
  const ttfs = s.ttfs_p50_ms != null ? `${Math.round(Number(s.ttfs_p50_ms))} ms` : "--";
  const ttfsDetail = s.ttfs_p95_ms != null
    ? `Median time to final text (p95 ${Math.round(Number(s.ttfs_p95_ms))}ms)`
    : "Median time to final text after speech stops";
  const ttfa = s.tts_ttfa_p50_ms != null ? `${Math.round(Number(s.tts_ttfa_p50_ms))} ms` : "--";
  const ttfaDetail = tts.ttfa_p95_ms != null
    ? `Median time to first audio (p95 ${Math.round(Number(tts.ttfa_p95_ms))}ms)`
    : "Median time to first spoken audio";
  const ttsAcc = s.tts_native_accuracy_pct != null ? `${Number(s.tts_native_accuracy_pct).toFixed(1)}%` : "--";
  const ttsDetail = (tts.phrase_count && tts.language_count)
    ? `Pronunciation audit across ${tts.language_count} languages (${tts.phrase_count} phrases)`
    : "Pronunciation audit across languages";

  const rows = [
    { step: 1, title: "Word Error Rate (WER)", desc: "Mistakes when mixing English + foreign phrases", val: wer, tone: "" },
    { step: 2, title: "Target-Phrase Recall", desc: recallDetail, val: recall, tone: "" },
    { step: 3, title: "Premature Cutoff Rate", desc: "Hesitant pauses held without interrupting", val: cutoff, tone: "" },
    { step: 4, title: "Transcript Speed (TTFS)", desc: ttfsDetail, val: ttfs, tone: "cobalt" },
    { step: 5, title: "Voice Start Speed (TTFA)", desc: ttfaDetail, val: ttfa, tone: "cobalt" },
    { step: 6, title: "Native Accent Accuracy", desc: ttsDetail, val: ttsAcc, tone: "" },
  ];

  evalSummary.innerHTML = rows.map((r) => `
    <li class="eval-row">
      <span class="eval-step">${r.step}</span>
      <div class="eval-meta">
        <span class="eval-title">${r.title}</span>
        <span class="eval-desc">${r.desc}</span>
      </div>
      <strong class="eval-val ${r.tone}">${r.val}</strong>
    </li>
  `).join("");
}

// --- Live Caption Strip & Growing Phrase Completion Cards ---
const LANG_SHORT = {
  Spanish: "ES",
  French: "FR",
  German: "DE",
  Italian: "IT",
  Portuguese: "PT",
};

function normWord(w) {
  return String(w || "")
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9]/g, "");
}

function setCaption(whoLabel, whoClass, text, isMuted = false, segments = null) {
  captionWho.textContent = whoLabel;
  captionWho.className = "caption-who" + (whoClass ? ` ${whoClass}` : "");
  captionText.className = "caption-text" + (isMuted ? " muted" : "");

  if (Array.isArray(segments) && segments.length > 0) {
    captionText.innerHTML = "";
    const tgtCode = LANG_SHORT[languageSelect.value] || String(languageSelect.value || "ES").slice(0, 2).toUpperCase();
    segments.forEach((seg, idx) => {
      if (idx > 0) captionText.appendChild(document.createTextNode(" "));
      const span = document.createElement("span");
      if (seg.lang === "target") {
        span.className = "caption-seg-target";
        span.title = `Routed to native AssemblyAI-TTS-1 (${languageSelect.value}) socket`;
        const badge = document.createElement("span");
        badge.className = "caption-lang-badge";
        badge.textContent = tgtCode;
        span.appendChild(badge);
        span.appendChild(document.createTextNode(seg.text || ""));
      } else {
        span.className = "caption-seg-en";
        span.textContent = seg.text || "";
      }
      captionText.appendChild(span);
    });
    return;
  }

  captionText.textContent = text;
}

function appendSystemLine(tag, text) {
  setCaption(tag, "", text, true);
}

function clearEmptyState() {
  const empty = phraseList.querySelector(".empty-state");
  if (empty) empty.remove();
}

function upsertPhraseCard(cardData) {
  if (!cardData || !cardData.target) return;
  clearEmptyState();

  const targetKey = normWord(cardData.target);
  // If Kyla is coaching a retry on the same phrase, reuse the active card cleanly
  if (activePhraseCard && activePhraseCard.targetKey === targetKey) {
    activePhraseCard.el.classList.add("active");
    activePhraseCard.el.classList.remove("completed");
    activePhraseCard.heardEl.textContent = "Try saying the phrase aloud again...";
    return activePhraseCard;
  }

  if (activePhraseCard) {
    activePhraseCard.el.classList.remove("active");
  }

  const langCode = LANG_SHORT[cardData.language] || String(cardData.language || "ES").slice(0, 2).toUpperCase();
  const el = document.createElement("article");
  el.className = "phrase-card active";

  const lines = document.createElement("div");
  lines.className = "phrase-lines";

  // Line 1: English meaning
  const enRow = document.createElement("div");
  enRow.className = "phrase-line";
  enRow.innerHTML = `<span class="lang-tag en">EN</span><span class="phrase-en"></span>`;
  enRow.querySelector(".phrase-en").textContent = cardData.english || "";

  // Line 2: Target language phrase split into trackable word spans
  const tgtRow = document.createElement("div");
  tgtRow.className = "phrase-line";
  const tgtTag = document.createElement("span");
  tgtTag.className = "lang-tag target";
  tgtTag.textContent = langCode;

  const tgtWrap = document.createElement("div");
  tgtWrap.className = "phrase-target";
  const rawTokens = cardData.target.trim().split(/\s+/);
  const wordSpans = rawTokens.map((tok) => {
    const span = document.createElement("span");
    span.className = "target-word";
    const textEl = document.createElement("span");
    textEl.textContent = tok;
    const pctEl = document.createElement("span");
    pctEl.className = "word-pct";
    pctEl.hidden = true;
    span.appendChild(textEl);
    span.appendChild(pctEl);
    tgtWrap.appendChild(span);
    return { span, pctEl, norm: normWord(tok) };
  });

  tgtRow.appendChild(tgtTag);
  tgtRow.appendChild(tgtWrap);
  lines.appendChild(enRow);
  lines.appendChild(tgtRow);

  // Footer: Live attempt tracker + loading/score bar + 3-star rating
  const footer = document.createElement("div");
  footer.className = "phrase-footer";
  footer.innerHTML = `
    <div class="progress-track"><div class="progress-fill"></div></div>
    <div class="phrase-status-row">
      <span class="attempt-heard">Speak the phrase aloud to track your attempt...</span>
      <div class="star-rating" aria-label="Star rating">
        <span class="star" data-star="1">&#9733;</span>
        <span class="star" data-star="2">&#9733;</span>
        <span class="star" data-star="3">&#9733;</span>
        <span class="score-pill">0 / 3</span>
      </div>
    </div>
    <div class="phrase-sub-meta" hidden></div>
  `;

  el.appendChild(lines);
  el.appendChild(footer);
  phraseList.appendChild(el);
  phraseList.scrollTop = phraseList.scrollHeight;

  activePhraseCard = {
    el,
    targetKey,
    wordSpans,
    progressEl: footer.querySelector(".progress-fill"),
    heardEl: footer.querySelector(".attempt-heard"),
    starsEls: Array.from(footer.querySelectorAll(".star")),
    scorePillEl: footer.querySelector(".score-pill"),
    subMetaEl: footer.querySelector(".phrase-sub-meta"),
  };
  return activePhraseCard;
}

function trackSpeechOnActiveCard(transcript) {
  if (!activePhraseCard || !transcript) return;
  const heardTokens = transcript.split(/\s+/).map(normWord).filter(Boolean);
  if (!heardTokens.length) return;

  const remaining = [...heardTokens];
  let matched = 0;
  activePhraseCard.wordSpans.forEach(({ span, norm }) => {
    span.classList.remove("weak");
    const idx = remaining.indexOf(norm);
    if (norm && idx !== -1) {
      span.classList.add("matched");
      remaining.splice(idx, 1);
      matched += 1;
    } else {
      span.classList.remove("matched");
    }
  });

  // Only update the card's tracking progress if at least one word overlaps the target phrase
  if (matched === 0) return;

  const pct = Math.round((matched / Math.max(1, activePhraseCard.wordSpans.length)) * 100);
  activePhraseCard.progressEl.className = "progress-fill";
  activePhraseCard.progressEl.style.width = `${Math.max(12, pct)}%`;
  activePhraseCard.heardEl.innerHTML = `Tracking: <strong></strong>`;
  activePhraseCard.heardEl.querySelector("strong").textContent = `"${transcript}"`;
}

function setCardGradingLoading(heardText) {
  if (!activePhraseCard) return;
  gradingStartedAt = performance.now();
  activePhraseCard.progressEl.className = "progress-fill loading";
  activePhraseCard.heardEl.innerHTML = `Scoring attempt: <strong></strong>`;
  activePhraseCard.heardEl.querySelector("strong").textContent = `"${heardText}"`;
  activePhraseCard.scorePillEl.className = "score-pill";
  activePhraseCard.scorePillEl.textContent = "Scoring...";
}

function clearCardGradingLoading() {
  if (!activePhraseCard) return;
  activePhraseCard.progressEl.className = "progress-fill";
  activePhraseCard.progressEl.style.width = "0%";
  activePhraseCard.heardEl.textContent = "Speak the phrase aloud to track your attempt...";
  activePhraseCard.scorePillEl.className = "score-pill";
  activePhraseCard.scorePillEl.textContent = "0 / 3";
  activePhraseCard.wordSpans.forEach(({ span, pctEl }) => {
    span.classList.remove("matched", "weak", "missed");
    if (pctEl) pctEl.hidden = true;
  });
}

function applyPronunciationResultToCard(pron) {
  if (!activePhraseCard || !pron) return;
  const card = activePhraseCard;
  const isPass = pron.verdict === "PASS";
  if (isPass) {
    // Detach immediately so subsequent learner questions never modify this completed card
    activePhraseCard = null;
  }
  // Ensure the loading bar is smoothly visible for at least 420ms before revealing the stars
  const elapsed = gradingStartedAt ? (performance.now() - gradingStartedAt) : 0;
  const waitMs = Math.max(0, 420 - elapsed);

  const renderFinal = () => {
    const stars = Number(pron.stars != null ? pron.stars : (isPass ? 3 : 1));
    const pct = Math.max(8, Math.min(100, Number(pron.closeness_pct || 0)));

    // Highlight per-word accuracy scores (Azure) or matched/missing words (Lexical)
    const missedSet = new Set((pron.missing_words || []).map(normWord));
    const azureWords = Array.isArray(pron.word_scores) ? pron.word_scores : [];
    const passPct = Number(pron.pass_threshold_pct || 70);
    const usedAzureIdx = new Set();

    card.wordSpans.forEach(({ span, pctEl, norm }) => {
      span.classList.remove("matched", "weak", "missed");
      if (pctEl) pctEl.hidden = true;
      span.title = "";

      if (pron.backend === "azure" && azureWords.length > 0) {
        const matchIdx = azureWords.findIndex((w, i) => !usedAzureIdx.has(i) && (w.norm === norm || normWord(w.word) === norm));
        if (matchIdx >= 0) {
          usedAzureIdx.add(matchIdx);
          const aw = azureWords[matchIdx];
          const wScore = Number(aw.score_pct || 0);
          const isOmitted = aw.error_type === "Omission";
          const isBad = aw.error_type === "Mispronunciation" || wScore < Math.max(45, passPct - 10);
          if (isOmitted) {
            span.classList.add("missed");
          } else if (isBad) {
            span.classList.add("weak");
          } else {
            span.classList.add("matched");
          }
          if (pctEl) {
            pctEl.textContent = isOmitted ? "missed" : `${wScore}%`;
            pctEl.hidden = false;
          }
          const tips = [];
          if (Array.isArray(aw.weak_syllables) && aw.weak_syllables.length) {
            tips.push("Weak syllables: " + aw.weak_syllables.map((s) => `'${s.syllable}' ${s.score_pct}%`).join(", "));
          }
          if (Array.isArray(aw.weak_phonemes) && aw.weak_phonemes.length) {
            tips.push("Weak sounds: " + aw.weak_phonemes.map((p) => `/${p.phoneme}/ ${p.score_pct}%`).join(", "));
          }
          if (tips.length) span.title = tips.join(" | ");
          return;
        }
      }

      if (missedSet.has(norm)) {
        span.classList.add("missed");
      } else if (isPass || pct >= 55) {
        span.classList.add("matched");
      }
    });

    // Fill bar to final closeness score
    const barTone = stars >= 3 ? "good" : (stars === 2 ? "mid" : "low");
    card.progressEl.className = `progress-fill ${barTone}`;
    card.progressEl.style.width = `${pct}%`;

    // Reveal 3-star rating
    card.starsEls.forEach((sEl, idx) => {
      sEl.classList.toggle("filled", idx < stars);
    });

    card.el.classList.remove("active");
    card.el.classList.toggle("completed", isPass);
    if (!isPass) card.el.classList.add("active");
    card.scorePillEl.className = `score-pill ${isPass ? "pass" : "retry"}`;
    card.scorePillEl.textContent = `${stars} / 3 · ${pron.closeness_pct}%`;

    card.heardEl.innerHTML = `Heard: <strong></strong>`;
    card.heardEl.querySelector("strong").textContent = `"${pron.heard_transcript}"`;

    // Show transparent grading telemetry (Azure breakdown or lexical word match)
    const details = [];
    if (pron.backend === "azure") {
      const parts = [];
      if (pron.accuracy_score != null) parts.push(`Accuracy ${pron.accuracy_score}%`);
      if (pron.fluency_score != null) parts.push(`Fluency ${pron.fluency_score}%`);
      if (pron.completeness_score != null) parts.push(`Completeness ${pron.completeness_score}%`);
      const msTag = pron.latency_ms != null ? ` (${Math.round(pron.latency_ms)}ms)` : "";
      details.push(`Pronunciation (Azure): ${parts.join(" | ")}${msTag}`);
    } else if (pron.text_match_pct != null) {
      details.push(`Word match ${pron.text_match_pct}%`);
    }
    if (pron.fallback_reason) {
      details.push(`fallback: ${pron.fallback_reason}`);
    }
    if (pron.missing_words && pron.missing_words.length) {
      details.push(`missed: ${pron.missing_words.join(", ")}`);
    }
    if (details.length) {
      card.subMetaEl.hidden = false;
      card.subMetaEl.textContent = details.join(" | ");
    } else {
      card.subMetaEl.hidden = true;
    }
  };

  if (waitMs > 0) setTimeout(renderFinal, waitMs);
  else renderFinal();
}

function updatePartialLine(text) {
  if (!text) return;
  setCaption("You", "user", text, false);
  trackSpeechOnActiveCard(text);
}

function finalizeUserLine(msg) {
  setCaption("You", "user", msg.transcript, false);
}

function logWire(direction, channel, payload) {
  if (wireLog.children.length === 1 && !wireLog.children[0].classList.contains("wire-entry")) {
    wireLog.innerHTML = "";
  }
  const elapsed = sessionStartedAt ? formatClock((Date.now() - sessionStartedAt) / 1000) : "0:00";
  const div = document.createElement("div");
  div.className = "wire-entry";
  const dirCls = direction === "out" ? "wire-dir-out" : "wire-dir-in";
  const dirArrow = direction === "out" ? "->" : "<-";
  const compact = JSON.stringify(payload);
  const clipped = compact.length > 260 ? compact.slice(0, 260) + "..." : compact;
  div.innerHTML = `<span class="wire-at">${elapsed}</span><span class="${dirCls}">${dirArrow}</span><span class="wire-ch">[${channel.toUpperCase()}]</span><span class="wire-json"></span>`;
  div.querySelector(".wire-json").textContent = clipped;
  wireLog.appendChild(div);
  while (wireLog.children.length > 100) wireLog.removeChild(wireLog.firstChild);
  wireLog.scrollTop = wireLog.scrollHeight;
}

function renderTelemetry(data) {
  if (!data) return;
  headerElapsed.textContent = formatClock(data.session_seconds || 0);
  sessionClock.textContent = `${Number(data.session_seconds || 0).toFixed(1)}s active | Auto-closes after ${idleTimeoutSeconds}s idle`;

  const last = data.last_turn || {};
  const lat = data.latency_ms || {};
  const econ = data.economics || {};

  metricSttTtfs.textContent = last.stt_final_ms != null ? `${Math.round(last.stt_final_ms)} ms` : "--";
  metricLlmTtft.textContent = last.llm_ttft_ms != null ? `${Math.round(last.llm_ttft_ms)} ms` : "--";
  metricTtsTtfa.textContent = last.tts_ttfa_ms != null ? `${Math.round(last.tts_ttfa_ms)} ms` : "--";

  metricV2V.textContent = last.voice_to_voice_ms != null ? `${Math.round(last.voice_to_voice_ms)} ms` : "--";
  const p50 = lat.voice_to_voice && lat.voice_to_voice.p50 != null ? `${Math.round(lat.voice_to_voice.p50)}ms` : "--";
  const p95 = lat.voice_to_voice && lat.voice_to_voice.p95 != null ? `${Math.round(lat.voice_to_voice.p95)}ms` : "--";
  metricV2VPct.textContent = `Median ${p50} | p95 ${p95}`;
  metricConf.textContent = last.end_of_turn_confidence != null
    ? Number(last.end_of_turn_confidence).toFixed(2)
    : "--";

  if (econ.projected_usd_per_1k_learner_min != null) {
    headerCost.textContent = `$${econ.session_cost_usd.toFixed(4)}`;
    headerProjected.textContent = `~$${econ.projected_usd_per_1k_learner_min.toFixed(2)} / 1,000 min`;
    metricCost1k.textContent = `$${econ.projected_usd_per_1k_learner_min.toFixed(2)} / 1,000 min`;
    if (econ.stt_session_cost_usd != null) metricSttCost.textContent = `$${econ.stt_session_cost_usd.toFixed(4)}`;
    if (econ.tts_session_cost_usd != null) metricTtsCost.textContent = `$${econ.tts_session_cost_usd.toFixed(4)}`;
    if (econ.projected_stt_per_1k_learner_min != null) metricStt1k.textContent = `$${econ.projected_stt_per_1k_learner_min.toFixed(2)}`;
    if (econ.projected_tts_per_1k_learner_min != null) metricTts1k.textContent = `$${econ.projected_tts_per_1k_learner_min.toFixed(2)}`;
    metricSessionCost.textContent = `$${econ.session_cost_usd.toFixed(4)}`;
    metricTotal1k.textContent = `$${econ.projected_usd_per_1k_learner_min.toFixed(2)}`;
    metricChars.textContent = `${data.tts_chars} spoken chars | ${data.turn_count} turns`;
  }
}

// --- Audio Playback (24kHz PCM) ---
function ensurePlaybackContext() {
  if (!playbackCtx) {
    playbackCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: ttsSampleRate });
  }
  if (playbackCtx.state === "suspended") playbackCtx.resume();
}

function stopAllPlayback() {
  activeAudioSources.forEach((src) => {
    try { src.stop(); } catch (_) {}
  });
  activeAudioSources = [];
  nextPlayTime = 0;
  isAgentAudioPlaying = false;
  if (sessionActive) setStatus("listening", "listening");
}

function playPcmBase64(base64Audio) {
  ensurePlaybackContext();
  const raw = atob(base64Audio);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  const int16 = new Int16Array(bytes.buffer);
  const float32 = new Float32Array(int16.length);
  for (let i = 0; i < int16.length; i++) float32[i] = int16[i] / 32768.0;

  const audioBuffer = playbackCtx.createBuffer(1, float32.length, ttsSampleRate);
  audioBuffer.copyToChannel(float32, 0);

  const src = playbackCtx.createBufferSource();
  src.buffer = audioBuffer;
  src.connect(playbackCtx.destination);

  const startAt = Math.max(playbackCtx.currentTime + 0.02, nextPlayTime);
  isAgentAudioPlaying = true;
  setStatus("speaking", "speaking");
  src.start(startAt);
  nextPlayTime = startAt + audioBuffer.duration;
  activeAudioSources.push(src);

  src.onended = () => {
    activeAudioSources = activeAudioSources.filter((s) => s !== src);
    if (activeAudioSources.length === 0) {
      isAgentAudioPlaying = false;
      if (sessionActive) setStatus("listening", "listening");
    }
  };
}

// --- Microphone Capture (16kHz PCM AudioWorklet) ---
async function startMicrophone() {
  try {
    const audioConstraints = {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    };
    if (micSelect.value) {
      audioConstraints.deviceId = { exact: micSelect.value };
    }
    micStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
    populateMicrophones();

    micCtx = new (window.AudioContext || window.webkitAudioContext)();
    const blobUrl = URL.createObjectURL(new Blob([WORKLET_CODE], { type: "application/javascript" }));
    await micCtx.audioWorklet.addModule(blobUrl);
    URL.revokeObjectURL(blobUrl);

    const source = micCtx.createMediaStreamSource(micStream);
    micWorkletNode = new AudioWorkletNode(micCtx, "pcm16k-processor");
    micWorkletNode.port.onmessage = (e) => {
      const { pcm, rms } = e.data;
      const pct = Math.min(100, Math.round(rms * 420));
      micMeter.style.width = pct + "%";

      if (!ws || ws.readyState !== WebSocket.OPEN || !sessionActive) return;
      if (muteWhileSpeaking.checked && isAgentAudioPlaying) return;
      ws.send(pcm);
    };
    source.connect(micWorkletNode);
  } catch (err) {
    appendSystemLine("Mic", `Microphone unavailable (${err.message}). Stream a 16kHz sample clip or type a turn below.`);
  }
}

function stopMicrophone() {
  if (micWorkletNode) {
    micWorkletNode.disconnect();
    micWorkletNode = null;
  }
  if (micCtx) {
    micCtx.close().catch(() => {});
    micCtx = null;
  }
  if (micStream) {
    micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
  }
  micMeter.style.width = "0%";
}

// --- Session Lifecycle ---
function setControlsForSession(active) {
  callBtn.disabled = false;
  callBtn.textContent = active ? "End call" : "Start call";
  callBtn.classList.toggle("live", active);

  // Connect-time levers lock while active; live mid-stream levers stay interactive!
  languageSelect.disabled = active;
  regionSelect.disabled = active;
  vadRange.disabled = active;
  ttsVoiceSelect.disabled = active;
  customVoiceInput.disabled = active;
  micSelect.disabled = active;

  textInput.disabled = !active;
  sendTextBtn.disabled = !active;
}

async function startSession() {
  ensurePlaybackContext();
  callBtn.disabled = true;
  setStatus("connecting", "connecting");

  // Cleanly close any prior browser WebSocket before opening a fresh call
  if (ws && ws.readyState === WebSocket.OPEN) {
    try { ws.close(); } catch (_) {}
  }

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws/session`);

  ws.onopen = () => {
    ws.send(JSON.stringify({
      type: "start_session",
      target_language: languageSelect.value,
      region: regionSelect.value,
      stt_model: defaultSttModel,
      llm_model: llmModelSelect.value,
      tts_voice_id: activeVoiceId(),
      min_turn_silence: Number(minSilenceRange.value),
      max_turn_silence: Number(maxSilenceRange.value),
      vad_threshold: Number(vadRange.value),
      pronunciation_backend: gradingBackendSelect.value,
      pronunciation_strictness: strictnessSelect.value,
      pronunciation_pass_pct: Number(strictnessRange.value),
      agent_context_enabled: agentContextToggle.checked,
    }));
  };

  ws.onmessage = async (event) => {
    const msg = JSON.parse(event.data);
    switch (msg.type) {
      case "session_ready":
        activePhraseCard = null;
        sessionActive = true;
        sessionStartedAt = Date.now();
        setControlsForSession(true);
        setStatus("listening", "listening");
        setCaption(
          "Live",
          "user",
          `Connected (${msg.region.toUpperCase()}). Ask how to say any phrase in ${msg.target_language}...`,
          true
        );
        updateStackAndCodePreview();
        await startMicrophone();
        break;

      case "speech_started":
        stopAllPlayback();
        bargeInBadge.textContent = "Interrupting";
        bargeInBadge.className = "stack-pill live-badge";
        break;

      case "stt_partial":
        updatePartialLine(msg.transcript);
        break;

      case "grading_started":
        setCardGradingLoading(msg.heard_transcript);
        break;

      case "pronunciation_result":
        applyPronunciationResultToCard(msg.pronunciation);
        break;

      case "grading_cancelled":
        clearCardGradingLoading();
        break;

      case "stt_final":
        bargeInBadge.textContent = "Interrupt ready";
        bargeInBadge.className = "stack-pill";
        finalizeUserLine(msg);
        break;

      case "llm_done":
        setCaption("Kyla", "agent", msg.text, false, msg.segments || null);
        if (msg.phrase_card && msg.phrase_card.target) {
          upsertPhraseCard(msg.phrase_card);
        }
        break;

      case "levers_updated":
        minSilenceRange.value = String(msg.min_turn_silence);
        minSilenceVal.textContent = `${msg.min_turn_silence} ms`;
        maxSilenceRange.value = String(msg.max_turn_silence);
        maxSilenceVal.textContent = `${msg.max_turn_silence} ms`;
        agentContextToggle.checked = Boolean(msg.agent_context_enabled);
        agentContextLabel.textContent = msg.agent_context_enabled ? "Agent Context ON" : "Agent Context OFF";
        llmModelSelect.value = msg.llm_model;
        if (msg.pronunciation_backend) {
          gradingBackendSelect.value = msg.pronunciation_backend;
          updateBackendHint(gradingBackendSelect.value);
        }
        if (msg.pronunciation_pass_pct != null) {
          strictnessRange.value = String(msg.pronunciation_pass_pct);
          strictnessVal.textContent = `${msg.pronunciation_pass_pct}%`;
        }
        if (msg.pronunciation_strictness && ["lenient", "balanced", "strict"].includes(msg.pronunciation_strictness)) {
          strictnessSelect.value = msg.pronunciation_strictness;
        }
        updateStackAndCodePreview();
        break;

      case "tts_audio":
        if (msg.audio) playPcmBase64(msg.audio);
        break;

      case "telemetry":
        renderTelemetry(msg.data);
        break;

      case "wire_event":
        logWire(msg.direction, msg.channel, msg.payload);
        break;

      case "fixture_streaming":
        if (msg.status === "started") {
          appendSystemLine("Fixture", `Streaming 16kHz PCM clip: ${msg.label}`);
        }
        break;

      case "session_terminated":
        sessionActive = false;
        stopMicrophone();
        stopAllPlayback();
        clearCardGradingLoading();
        setControlsForSession(false);
        setStatus("", "terminated");
        if (msg.telemetry) renderTelemetry(msg.telemetry);
        const sttSec = msg.stt_termination ? msg.stt_termination.session_duration_seconds : "?";
        appendSystemLine("Terminate", `Closed cleanly (${msg.reason}). Server-billed STT duration: ${sttSec}s.`);
        break;

      case "error":
        clearCardGradingLoading();
        setStatus("error", msg.message);
        appendSystemLine("Error", msg.message);
        break;
    }
  };

  ws.onclose = () => {
    const wasActive = sessionActive;
    sessionActive = false;
    stopMicrophone();
    setControlsForSession(false);
    if (wasActive || statusText.textContent === "connecting") {
      setStatus("", "idle");
    }
  };
}

function stopSession() {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "stop_session" }));
  }
  stopMicrophone();
  stopAllPlayback();
}

// --- Event Listeners ---
callBtn.addEventListener("click", () => {
  if (sessionActive) stopSession();
  else startSession();
});

function sendLeverUpdate(patch) {
  if (ws && ws.readyState === WebSocket.OPEN && sessionActive) {
    ws.send(JSON.stringify({ type: "update_levers", ...patch }));
  }
}

// Live mid-stream semantic endpointing sliders (debounced 180ms -> UpdateConfiguration)
function pushEndpointingUpdate() {
  let minVal = Number(minSilenceRange.value);
  let maxVal = Number(maxSilenceRange.value);
  if (maxVal < minVal + 100) {
    maxVal = Math.min(3000, minVal + 100);
    maxSilenceRange.value = String(maxVal);
  }
  minSilenceVal.textContent = `${minVal} ms`;
  maxSilenceVal.textContent = `${maxVal} ms`;
  updateStackAndCodePreview();

  clearTimeout(endpointDebounceTimer);
  endpointDebounceTimer = setTimeout(() => {
    sendLeverUpdate({ min_turn_silence: minVal, max_turn_silence: maxVal });
  }, 180);
}
minSilenceRange.addEventListener("input", pushEndpointingUpdate);
maxSilenceRange.addEventListener("input", pushEndpointingUpdate);

// Connect-time VAD slider
vadRange.addEventListener("input", () => {
  vadVal.textContent = Number(vadRange.value).toFixed(2);
  updateStackAndCodePreview();
});

// Live mid-stream agent_context toggle
agentContextToggle.addEventListener("change", () => {
  const enabled = agentContextToggle.checked;
  agentContextLabel.textContent = enabled ? "Agent Context ON" : "Agent Context OFF";
  updateStackAndCodePreview();
  sendLeverUpdate({ agent_context_enabled: enabled });
});

// Live mid-stream pronunciation strictness & backend scaler
const STRICTNESS_PRESET_PCT = { lenient: 60, balanced: 70, strict: 82 };
function updateBackendHint(backend) {
  if (backend === "azure" && !azureConfigured) {
    gradingBackendHint.textContent = "Set AZURE_SPEECH_KEY & AZURE_SPEECH_REGION in poc/.env and restart (auto-falls back to lexical match).";
    gradingBackendHint.style.display = "block";
  } else {
    gradingBackendHint.style.display = "none";
  }
}
function pushStrictnessUpdate(strictness, passPct, backend = gradingBackendSelect.value) {
  strictnessVal.textContent = `${passPct}%`;
  updateBackendHint(backend);
  updateStackAndCodePreview();
  clearTimeout(strictnessDebounceTimer);
  strictnessDebounceTimer = setTimeout(() => {
    sendLeverUpdate({ strictness, pass_pct: passPct, backend });
  }, 120);
}
gradingBackendSelect.addEventListener("change", () => {
  pushStrictnessUpdate(strictnessSelect.value, Number(strictnessRange.value), gradingBackendSelect.value);
});
strictnessSelect.addEventListener("change", () => {
  const preset = strictnessSelect.value;
  const pct = STRICTNESS_PRESET_PCT[preset] || 70;
  strictnessRange.value = String(pct);
  pushStrictnessUpdate(preset, pct);
});
strictnessRange.addEventListener("input", () => {
  const pct = Number(strictnessRange.value);
  const nearest = pct >= 78 ? "strict" : (pct <= 64 ? "lenient" : "balanced");
  strictnessSelect.value = nearest;
  pushStrictnessUpdate(nearest, pct);
});

// Per-turn LLM switcher (works even mid-session!)
llmModelSelect.addEventListener("change", () => {
  updateStackAndCodePreview();
  sendLeverUpdate({ llm_model: llmModelSelect.value });
});

// Connect-time selectors refresh the live code preview
[languageSelect, regionSelect, ttsVoiceSelect, customVoiceInput].forEach((el) => {
  el.addEventListener("input", updateStackAndCodePreview);
  el.addEventListener("change", updateStackAndCodePreview);
});

// Text turn fallback
function submitTextTurn() {
  const val = textInput.value.trim();
  if (!val || !ws || !sessionActive) return;
  ws.send(JSON.stringify({ type: "send_text_turn", text: val }));
  textInput.value = "";
}
sendTextBtn.addEventListener("click", submitTextTurn);
textInput.addEventListener("keydown", (e) => { if (e.key === "Enter") submitTextTurn(); });
clearWireBtn.addEventListener("click", () => { wireLog.innerHTML = ""; });

loadInitialConfig();
