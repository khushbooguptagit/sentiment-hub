// Sentiment Analyzer — Voice-Enabled Multilingual NLP Suite (Frontend)

const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:5000" : "";
const HISTORY_KEY = "sentiment_app_history_v3";
const MAX_HISTORY_ITEMS = 200;
const MAX_CHARS = 5000;

const SHORT_LANG = { english: "EN", hindi: "हिंदी", hinglish: "HING" };
const EMOTION_META = {
  happy: { label: "Happy", emoji: "😊" },
  sad: { label: "Sad", emoji: "😢" },
  angry: { label: "Angry", emoji: "😠" },
  fear: { label: "Fear", emoji: "😨" },
  excited: { label: "Excited", emoji: "🤩" },
  disgust: { label: "Disgust", emoji: "🤢" },
  surprise: { label: "Surprise", emoji: "😲" },
  neutral: { label: "Neutral", emoji: "😌" },
  // Legacy compatibility for older localStorage history entries
  happiness: { label: "Happy", emoji: "😊" },
  sadness: { label: "Sad", emoji: "😢" },
  anger: { label: "Angry", emoji: "😠" },
  excitement: { label: "Excited", emoji: "🤩" },
  frustration: { label: "Frustrated", emoji: "😤" },
};
const EMOTION_ORDER = ["happy", "sad", "angry", "fear", "excited", "disgust", "surprise", "neutral"];
const VALID_TABS = new Set(["home", "analyze", "voice", "how", "help", "about", "analytics", "csv", "history", "evaluation", "compare", "topics", "lab", "feedback", "drift"]);
window.API_BASE = API_BASE;

// App State
let selectedLanguage = "auto";
let analyticsSource = "history";
let latestCsvData = null;
let selectedCsvFile = null;
let modelMetrics = null;

// Voice Recording State (MediaRecorder -> local Flask faster-whisper backend)
let mediaRecorder = null;
let mediaStream = null;
let audioChunks = [];
let activeVoiceMode = null; // "studio" | "inline" | null
let isRecording = false;
let isStartingSpeech = false;
let isProcessingAudio = false;
let recordTimerHandle = null;
let recordStartTime = 0;
let previewAudioUrl = null;
let backendSttInfo = null;
let discardRecordingOnStop = false;
let audioCtx = null;
let waveRafId = null;
let browserRecognition = null;
let browserFinalTranscript = "";
let usingBrowserSpeech = false;

function getSpeechRecognitionCtor() {
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}
function hasBrowserSpeechSupport() {
  return Boolean(getSpeechRecognitionCtor());
}
function isLocalHostEnv() {
  const h = window.location.hostname;
  return h === "127.0.0.1" || h === "localhost" || h === "" || window.location.protocol === "file:";
}
function shouldUseBrowserSpeech() {
  if (!hasBrowserSpeechSupport()) return false;
  if (backendSttInfo && backendSttInfo.available === false) return true;
  // On cloud deployments (e.g. Vercel), use browser speech immediately even before /api/health returns
  if (!isLocalHostEnv() && (!backendSttInfo || !backendSttInfo.available)) return true;
  return false;
}

// Tooltip
const tooltipEl = document.getElementById("floatingTooltip");
function showTooltip(text, x, y) {
  tooltipEl.textContent = text;
  tooltipEl.style.left = `${x}px`;
  tooltipEl.style.top = `${y}px`;
  tooltipEl.classList.remove("hidden");
}
function hideTooltip() {
  tooltipEl.classList.add("hidden");
}

// Light theme only (clears any legacy dark-mode preference)
document.documentElement.removeAttribute("data-theme");
try { localStorage.removeItem("sentiment_ai_theme_v2"); } catch {}

// ==================== SIDEBAR NAVIGATION ====================
const TAB_TITLES = {
  home: "Dashboard",
  analyze: "Text Analyzer",
  voice: "Voice Analyzer",
  csv: "CSV & File Analyzer",
  analytics: "Analytics",
  history: "History",
  evaluation: "Model Evaluation",
  compare: "Compare Mode",
  topics: "Topics & Trends",
  lab: "Model Comparison Lab",
  feedback: "Feedback Loop",
  drift: "Drift Monitor",
  how: "How It Works",
  help: "Help & Guide",
  about: "About Project",
};
const sidebar = document.getElementById("sidebar");
const sidebarBackdrop = document.getElementById("sidebarBackdrop");
const sidebarCloseBtn = document.getElementById("sidebarCloseBtn");
const primaryNav = document.getElementById("primaryNav");
const mobileMenuBtn = document.getElementById("mobileMenuBtn");
const topbarTitle = document.getElementById("topbarTitle");

function closeMenus() {
  sidebar.classList.remove("open");
  sidebarBackdrop.classList.remove("open");
  mobileMenuBtn.setAttribute("aria-expanded", "false");
}

function openSidebar() {
  sidebar.classList.add("open");
  sidebarBackdrop.classList.add("open");
  mobileMenuBtn.setAttribute("aria-expanded", "true");
}

const ADVANCED_TABS = new Set(["lab", "drift", "feedback", "evaluation", "how", "help", "about"]);
function switchTab(tabName, updateHash = true) {
  const target = VALID_TABS.has(tabName) ? tabName : "home";
  const advGroup = document.getElementById("advancedNavGroup");
  if (advGroup && ADVANCED_TABS.has(target)) advGroup.open = true;
  primaryNav.querySelectorAll(".nav-link[data-tab]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-tab") === target);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${target}`);
  });
  if (topbarTitle) topbarTitle.textContent = TAB_TITLES[target] || "Dashboard";
  if (updateHash) history.replaceState(null, "", `#${target}`);
  closeMenus();
  hideTooltip();

  if (target === "home") renderDashboard();
  if (target === "analytics") renderAnalyticsDashboard();
  if (target === "history") renderFullHistory();
  if (target === "evaluation" && modelMetrics) renderEvaluation(modelMetrics);
  if (target === "evaluation" && typeof window.loadCalibrationReport === "function") window.loadCalibrationReport();
  if (target === "lab" && typeof window.initModelLab === "function") window.initModelLab();
  if (target === "feedback" && typeof window.loadFeedbackQueue === "function") window.loadFeedbackQueue();
  if (target === "drift" && typeof window.loadDriftReport === "function") window.loadDriftReport();
  if (target === "voice") syncVoiceSupportUI();
}

primaryNav.addEventListener("click", (e) => {
  const item = e.target.closest("[data-tab]");
  if (item) switchTab(item.getAttribute("data-tab"));
});
document.body.addEventListener("click", (e) => {
  const gotoBtn = e.target.closest("[data-goto]");
  if (gotoBtn) switchTab(gotoBtn.getAttribute("data-goto"));
});
mobileMenuBtn.addEventListener("click", () => {
  if (sidebar.classList.contains("open")) closeMenus();
  else openSidebar();
});
sidebarBackdrop.addEventListener("click", closeMenus);
sidebarCloseBtn.addEventListener("click", closeMenus);
sidebarCloseBtn.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") closeMenus(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenus(); });
window.addEventListener("hashchange", () => {
  const h = window.location.hash.replace("#", "");
  if (VALID_TABS.has(h)) switchTab(h, false);
});

// ==================== HELPERS ====================
function fmtPct(val) {
  return `${(Number(val || 0) * 100).toFixed(1)}%`;
}
function fmtTime(iso) {
  if (!iso) return "";
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
    });
  } catch {
    return "";
  }
}
function csvEscape(v) {
  return `"${String(v ?? "").replace(/"/g, '""')}"`;
}
function downloadCsv(filename, header, rows) {
  const lines = [header.map(csvEscape).join(",")];
  rows.forEach((r) => lines.push(r.map(csvEscape).join(",")));
  const blob = new Blob(["\ufeff" + lines.join("\r\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
function updateWordCount(inputEl, targetEl, includeChars = false) {
  const raw = inputEl.value;
  const trimmed = raw.trim();
  const words = trimmed ? trimmed.split(/\s+/).length : 0;
  targetEl.textContent = `${words} ${words === 1 ? "word" : "words"}`;
  if (includeChars) {
    document.getElementById("charCount").textContent = `${raw.length.toLocaleString()} / ${MAX_CHARS.toLocaleString()}`;
  }
}

// ==================== STORAGE ====================
function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    }
    const legacy = localStorage.getItem("sentiment_app_history_v2");
    if (legacy) {
      const arr = JSON.parse(legacy);
      return Array.isArray(arr) ? arr : [];
    }
    return [];
  } catch {
    return [];
  }
}
function saveHistory(items) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, MAX_HISTORY_ITEMS)));
  } catch {
    // Ignore storage quota errors
  }
  document.getElementById("historyCountBadge").textContent = String(loadHistory().length);
}
function addToHistory(result) {
  const items = loadHistory();
  items.unshift({
    id: `${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    text: result.text,
    sentiment: result.sentiment,
    label: result.label,
    emoji: result.emoji,
    confidence: result.confidence,
    scores: result.scores,
    language: result.language,
    language_label: result.language_label,
    is_mixed: result.is_mixed,
    offensive_status: result.offensive_status,
    offensive_label: result.offensive_label,
    offensive_confidence: result.offensive_confidence,
    emotion: result.emotion,
    emotion_label: result.emotion_label,
    emotion_emoji: result.emotion_emoji,
    emotion_confidence: result.emotion_confidence,
    emotion_scores: result.emotion_scores,
    explanation: result.explanation,
    top_feature_weights: result.top_feature_weights || [],
    aspects: result.aspects || [],
    timestamp: result.timestamp || new Date().toISOString(),
  });
  saveHistory(items);
  renderQuickHistory();
  renderDashboard();
}

// ==================== API HEALTH & METRICS ====================
async function fetchModelHealth() {
  const dot = document.getElementById("apiStatusDot");
  const txt = document.getElementById("apiStatusText");
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    const data = await res.json();
    if (!res.ok || !data.model_loaded) throw new Error(data.error || "Model not ready");

    dot.classList.remove("offline");
    dot.classList.add("online");
    const sDot = document.getElementById("sidebarStatusDot");
    if (sDot) { sDot.classList.remove("offline"); sDot.classList.add("online"); }
    txt.textContent = "ML Ready";

    const m = data.metrics || {};
    modelMetrics = m;

    // Home stats
    document.getElementById("homeSentAcc").textContent = fmtPct(m.accuracy);
    document.getElementById("homeTrainCount").textContent = (m.dataset_size || 0).toLocaleString();
    if (m.emotion_test_metrics) {
      document.getElementById("homeEmoAcc").textContent = fmtPct(m.emotion_test_metrics.accuracy);
      document.getElementById("metricEmotionAcc").textContent = fmtPct(m.emotion_test_metrics.accuracy);
    }
    if (m.offensive_test_metrics) {
      document.getElementById("homeOffF1").textContent = fmtPct(m.offensive_test_metrics.offensive_f1);
      document.getElementById("metricOffF1").textContent = fmtPct(m.offensive_test_metrics.offensive_f1);
    }

    // Sidebar snapshot
    document.getElementById("metricAccuracy").textContent = fmtPct(m.accuracy);
    if (m.negative_class_test) document.getElementById("metricNegF1").textContent = fmtPct(m.negative_class_test.f1);
    if (data.algorithm) document.getElementById("algoTag").textContent = data.algorithm;

    // How It Works specs
    document.getElementById("howSentAlgo").textContent = data.algorithm || "—";
    document.getElementById("howEmoAlgo").textContent = data.emotion_algorithm || "—";
    document.getElementById("howOffAlgo").textContent = data.offensive_algorithm || "—";
    document.getElementById("howFeatures").textContent = `${(data.vocabulary_size || 0).toLocaleString()} combined features`;

    // About specs
    document.getElementById("aboutTrainSize").textContent = `${(m.dataset_size || 0).toLocaleString()} rows`;
    document.getElementById("aboutTestSize").textContent = `${(m.test_size || 0).toLocaleString()} unseen`;
    document.getElementById("aboutEmoTrain").textContent = `${(m.emotion_dataset_size || 0).toLocaleString()} rows`;
    document.getElementById("aboutEmoTest").textContent = `${(m.emotion_test_size || 0).toLocaleString()} unseen`;

    if (data.speech_to_text) {
      backendSttInfo = data.speech_to_text;
      const sttLbl = document.getElementById("sidebarSttLabel");
      if (sttLbl) sttLbl.textContent = backendSttInfo.available ? "Whisper STT • 100% Local" : "100% Private & Local";
      syncVoiceSupportUI();
    }
    renderEvaluation(m);
  } catch {
    dot.classList.remove("online");
    dot.classList.add("offline");
    const sDotErr = document.getElementById("sidebarStatusDot");
    if (sDotErr) { sDotErr.classList.remove("online"); sDotErr.classList.add("offline"); }
    txt.textContent = "Offline";
  }
}

// ==================== SHARED PREDICTION CALL ====================
async function callPredictApi(text, languageMode) {
  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language: languageMode }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "Unable to analyze sentiment.");
  return data;
}

// ==================== TAB: SENTIMENT ANALYZER ====================
const langPills = document.getElementById("langPills");
const textInput = document.getElementById("textInput");
const wordCountEl = document.getElementById("wordCount");
const analyzeBtn = document.getElementById("analyzeBtn");
const analyzeBtnText = document.getElementById("analyzeBtnText");
const btnSpinner = document.getElementById("btnSpinner");
const clearBtn = document.getElementById("clearBtn");
const errorAlert = document.getElementById("errorAlert");
const errorMessage = document.getElementById("errorMessage");

langPills.addEventListener("click", (e) => {
  const pill = e.target.closest(".lang-pill");
  if (!pill) return;
  selectedLanguage = pill.getAttribute("data-lang") || "auto";
  langPills.querySelectorAll(".lang-pill").forEach((p) => {
    const active = p === pill;
    p.classList.toggle("active", active);
    p.setAttribute("aria-checked", active ? "true" : "false");
  });
});

function showError(msg) {
  errorMessage.textContent = msg;
  errorAlert.classList.remove("hidden");
}
function hideError() {
  errorAlert.classList.add("hidden");
  errorMessage.textContent = "";
}
function renderResult(data) {
  const sentiment = data.sentiment || "neutral";
  const scores = data.scores || { positive: 0, neutral: 0, negative: 0 };

  const banner = document.getElementById("resultBanner");
  banner.classList.remove("sentiment-positive", "sentiment-neutral", "sentiment-negative");
  banner.classList.add(`sentiment-${sentiment}`);
  document.getElementById("resultEmoji").textContent = data.emoji || "🔎";
  document.getElementById("resultLabel").textContent = data.label || sentiment;
  document.getElementById("confidencePill").textContent = `${fmtPct(data.confidence)} confidence`;
  document.getElementById("resultTimestamp").textContent = fmtTime(data.timestamp);
  document.getElementById("detectedLangPill").textContent = `🌐 ${data.language_label || "English"}${data.is_mixed ? " • Mixed" : ""}`;

  const emoPill = document.getElementById("emotionPill");
  if (data.mixed_emotions && data.mixed_emotion_summary) {
    emoPill.textContent = data.mixed_emotion_summary;
    emoPill.classList.remove("hidden");
  } else if (data.emotion) {
    const em = EMOTION_META[data.emotion] || { label: data.emotion, emoji: "🙂" };
    emoPill.textContent = `${data.emotion_emoji || em.emoji} ${data.emotion_label || em.label}${
      typeof data.emotion_confidence === "number" ? ` (${fmtPct(data.emotion_confidence)})` : ""
    }`;
    emoPill.classList.remove("hidden");
  } else emoPill.classList.add("hidden");

  const offPill = document.getElementById("offensivePill");
  if (data.offensive_status) {
    const isOff = data.offensive_status === "offensive";
    offPill.classList.remove("hidden", "offensive", "non-offensive");
    offPill.classList.add(isOff ? "offensive" : "non-offensive");
    offPill.textContent = isOff ? `⚠️ Offensive (${fmtPct(data.offensive_confidence)})` : `✅ Non-Offensive`;
  } else offPill.classList.add("hidden");

  const excerpt = data.text.length > 200 ? `${data.text.slice(0, 200)}...` : data.text;
  document.getElementById("resultExcerpt").textContent = `"${excerpt}"`;

  const expBox = document.getElementById("explanationBox");
  if (data.explanation) {
    document.getElementById("explanationText").textContent = data.explanation;
    const fwRow = document.getElementById("featureWeightsRow");
    if (fwRow) {
      const weights = Array.isArray(data.top_feature_weights) ? data.top_feature_weights : [];
      if (weights.length) {
        fwRow.innerHTML = weights.map((w) => `<span class="weight-chip ${w.direction || sentiment}">${w.term} <small>(+${Number(w.weight).toFixed(2)})</small></span>`).join("");
        fwRow.classList.remove("hidden");
      } else {
        fwRow.classList.add("hidden");
      }
    }
    expBox.classList.remove("hidden");
  } else expBox.classList.add("hidden");

  const aspectsSec = document.getElementById("aspectsSection");
  const aspectsGrid = document.getElementById("aspectsGrid");
  if (aspectsSec && aspectsGrid) {
    const aspects = Array.isArray(data.aspects) ? data.aspects : [];
    if (aspects.length) {
      aspectsGrid.innerHTML = aspects.map((a) => {
        const safeClause = String(a.clause || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
        const emoTag = a.emotion_label ? ` · ${a.emotion_emoji || ""} ${a.emotion_label}` : "";
        return `<div class="aspect-card ${a.sentiment}">
          <div class="aspect-top"><span>${a.aspect}</span><span class="aspect-sent">${a.emoji || ""} ${a.label} (${Number(a.confidence_percent || (a.confidence * 100)).toFixed(0)}%)${emoTag}</span></div>
          <div class="aspect-clause">"${safeClause}"</div>
        </div>`;
      }).join("");
      aspectsSec.classList.remove("hidden");
    } else {
      aspectsSec.classList.add("hidden");
    }
  }

  document.getElementById("scorePositive").textContent = fmtPct(scores.positive);
  document.getElementById("scoreNeutral").textContent = fmtPct(scores.neutral);
  document.getElementById("scoreNegative").textContent = fmtPct(scores.negative);
  document.getElementById("barPositive").style.width = "0%";
  document.getElementById("barNeutral").style.width = "0%";
  document.getElementById("barNegative").style.width = "0%";

  const emoBars = document.getElementById("emotionBars");
  const emoSection = document.getElementById("emotionBreakdownSection");
  emoBars.innerHTML = "";
  const eScores = data.emotion_scores || {};
  if (Object.keys(eScores).length > 0) {
    emoSection.classList.remove("hidden");
    Object.entries(eScores).sort((a, b) => b[1] - a[1]).forEach(([emo, prob]) => {
      const em = EMOTION_META[emo] || { label: emo, emoji: "•" };
      const item = document.createElement("div");
      item.className = "bar-item";
      item.innerHTML = `<div class="bar-meta"><span class="bar-name">${em.emoji} ${em.label}</span><span class="bar-value">${fmtPct(prob)}</span></div>
        <div class="bar-track"><div class="bar-fill fill-${emo}" data-w="${Math.min(100, prob * 100).toFixed(1)}%"></div></div>`;
      emoBars.appendChild(item);
    });
  } else emoSection.classList.add("hidden");
  if (typeof window.onSentimentResultRendered === "function") window.onSentimentResultRendered(data);

  document.getElementById("resultCard").classList.remove("hidden");
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      document.getElementById("barPositive").style.width = `${Math.min(100, scores.positive * 100)}%`;
      document.getElementById("barNeutral").style.width = `${Math.min(100, scores.neutral * 100)}%`;
      document.getElementById("barNegative").style.width = `${Math.min(100, scores.negative * 100)}%`;
      emoBars.querySelectorAll(".bar-fill").forEach((el) => { el.style.width = el.getAttribute("data-w") || "0%"; });
    });
  });
}

async function analyzeSentiment() {
  hideError();
  const text = textInput.value.trim();
  if (!text) {
    showError("Please enter text or use Voice Input before clicking Analyze Sentiment.");
    textInput.focus();
    return;
  }
  analyzeBtn.disabled = true;
  btnSpinner.classList.remove("hidden");
  analyzeBtnText.textContent = "Analyzing...";
  try {
    const data = await callPredictApi(text, selectedLanguage);
    renderResult(data);
    addToHistory(data);
  } catch (err) {
    showError(
      err instanceof TypeError
        ? "Cannot connect to Flask backend. Ensure `python app.py` is running in backend/."
        : err.message
    );
  } finally {
    analyzeBtn.disabled = false;
    btnSpinner.classList.add("hidden");
    analyzeBtnText.textContent = "Analyze Sentiment";
  }
}

textInput.addEventListener("input", () => {
  updateWordCount(textInput, wordCountEl, true);
  if (!errorAlert.classList.contains("hidden")) hideError();
});
textInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); analyzeSentiment(); }
});
analyzeBtn.addEventListener("click", analyzeSentiment);
function resetTextAnalyzer() {
  textInput.value = "";
  updateWordCount(textInput, wordCountEl, true);
  hideError();
  document.getElementById("resultCard").classList.add("hidden");
  textInput.focus();
}
clearBtn.addEventListener("click", resetTextAnalyzer);
document.getElementById("analyzeAnotherBtn").addEventListener("click", resetTextAnalyzer);
document.getElementById("exampleChips").addEventListener("click", (e) => {
  const chip = e.target.closest("[data-example]");
  if (!chip) return;
  textInput.value = chip.getAttribute("data-example") || "";
  updateWordCount(textInput, wordCountEl, true);
  hideError();
  textInput.focus();
});

// ==================== VOICE ANALYZER (MEDIARECORDER -> LOCAL FASTER-WHISPER) ====================
const MAX_AUDIO_SIZE_BYTES = 15 * 1024 * 1024; // 15 MB
const ALLOWED_AUDIO_EXTS = new Set([".webm", ".wav", ".mp3", ".ogg", ".m4a", ".mp4", ".flac"]);

const voiceLangSelect = document.getElementById("voiceLangSelect");
const voiceEngineNote = document.getElementById("voiceEngineNote");
const voiceSecureBanner = document.getElementById("voiceSecureBanner");
const voiceUnsupportedBanner = document.getElementById("voiceUnsupportedBanner");
const voiceUnsupportedText = document.getElementById("voiceUnsupportedText");
const voiceFallbackBox = document.getElementById("voiceFallbackBox");
const recordingStatusBox = document.getElementById("recordingStatusBox");
const recordingStatusText = document.getElementById("recordingStatusText");
const voiceHeroMicBtn = document.getElementById("voiceHeroMicBtn");
const voiceTimerEl = document.getElementById("voiceTimer");
const startRecordBtn = document.getElementById("startRecordBtn");
const stopRecordBtn = document.getElementById("stopRecordBtn");
const retryRecordBtn = document.getElementById("retryRecordBtn");
const voiceAudioFileInput = document.getElementById("voiceAudioFileInput");
const voiceInterimText = document.getElementById("voiceInterimText");
const voiceAudioPreview = document.getElementById("voiceAudioPreview");
const voiceErrorAlert = document.getElementById("voiceErrorAlert");
const voiceErrorMessage = document.getElementById("voiceErrorMessage");
const voiceSuccessAlert = document.getElementById("voiceSuccessAlert");
const voiceSuccessMessage = document.getElementById("voiceSuccessMessage");
const voiceTranscript = document.getElementById("voiceTranscript");
const voiceWordCount = document.getElementById("voiceWordCount");
const analyzeVoiceBtn = document.getElementById("analyzeVoiceBtn");
const analyzeVoiceBtnText = document.getElementById("analyzeVoiceBtnText");
const voiceSpinner = document.getElementById("voiceSpinner");
const clearVoiceBtn = document.getElementById("clearVoiceBtn");
const voiceResetBtn = document.getElementById("voiceResetBtn");

const inlineMicBtn = document.getElementById("inlineMicBtn");
const inlineMicDot = document.getElementById("inlineMicDot");
const inlineMicLabel = document.getElementById("inlineMicLabel");
const inlineVoiceStatus = document.getElementById("inlineVoiceStatus");

function isSecureForMic() {
  const host = window.location.hostname;
  return (
    window.isSecureContext ||
    host === "localhost" ||
    host === "127.0.0.1" ||
    host === "::1"
  );
}

function hasMediaRecorderSupport() {
  return Boolean(
    typeof window.MediaRecorder !== "undefined" &&
    navigator.mediaDevices &&
    typeof navigator.mediaDevices.getUserMedia === "function"
  );
}

function pickSupportedAudioMime() {
  if (typeof window.MediaRecorder === "undefined" || typeof window.MediaRecorder.isTypeSupported !== "function") {
    return "";
  }
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/ogg",
    "audio/mp4",
  ];
  return candidates.find((m) => window.MediaRecorder.isTypeSupported(m)) || "";
}

function mimeToFileExt(mime) {
  const base = String(mime || "").split(";")[0].trim().toLowerCase();
  if (base.includes("ogg")) return ".ogg";
  if (base.includes("mp4") || base.includes("m4a")) return ".m4a";
  if (base.includes("wav")) return ".wav";
  if (base.includes("mp3") || base.includes("mpeg")) return ".mp3";
  if (base.includes("flac")) return ".flac";
  return ".webm";
}

function formatDurationClock(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mins = String(Math.floor(totalSec / 60)).padStart(2, "0");
  const secs = String(totalSec % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

const voiceWaveformEl = document.getElementById("voiceWaveform");
function stopWaveformVisualizer() {
  if (waveRafId) { cancelAnimationFrame(waveRafId); waveRafId = null; }
  if (audioCtx) { try { audioCtx.close(); } catch {} audioCtx = null; }
  if (voiceWaveformEl) {
    voiceWaveformEl.classList.remove("active", "processing");
    voiceWaveformEl.querySelectorAll(".wave-bar").forEach((bar) => { bar.style.height = "8px"; });
  }
}
function startWaveformVisualizer(stream) {
  stopWaveformVisualizer();
  if (!voiceWaveformEl) return;
  const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextCtor) { voiceWaveformEl.classList.add("processing"); return; }
  try {
    audioCtx = new AudioContextCtor();
    const source = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 64;
    source.connect(analyser);
    const dataArr = new Uint8Array(analyser.frequencyBinCount);
    const bars = Array.from(voiceWaveformEl.querySelectorAll(".wave-bar"));
    voiceWaveformEl.classList.add("active");
    const draw = () => {
      if (!isRecording) return;
      analyser.getByteFrequencyData(dataArr);
      bars.forEach((bar, i) => {
        const val = dataArr[i % dataArr.length] || 0;
        const h = Math.max(6, Math.min(34, 6 + (val / 255) * 28));
        bar.style.height = `${h.toFixed(0)}px`;
      });
      waveRafId = requestAnimationFrame(draw);
    };
    draw();
  } catch {
    voiceWaveformEl.classList.add("processing");
  }
}

function setVoiceStatus(state, label) {
  // state: "ready" | "recording" | "processing" | "success" | "error"
  recordingStatusBox.classList.remove("listening", "processing", "success", "error");
  if (state === "recording") recordingStatusBox.classList.add("listening");
  else if (state === "processing") recordingStatusBox.classList.add("processing");
  else if (state === "success") recordingStatusBox.classList.add("success");
  else if (state === "error") recordingStatusBox.classList.add("error");
  if (voiceWaveformEl) {
    if (state === "processing") {
      voiceWaveformEl.classList.remove("active");
      voiceWaveformEl.classList.add("processing");
    } else if (state !== "recording") {
      voiceWaveformEl.classList.remove("active", "processing");
    }
  }
  recordingStatusText.textContent = label;
}

function showVoiceError(mode, msg) {
  if (mode === "inline") {
    inlineVoiceStatus.textContent = `⚠️ ${msg}`;
    inlineVoiceStatus.className = "alert alert-error";
  } else {
    voiceErrorMessage.textContent = msg;
    voiceErrorAlert.classList.remove("hidden");
    voiceSuccessAlert.classList.add("hidden");
    voiceFallbackBox.classList.remove("hidden");
    setVoiceStatus("error", "Recording or transcription failed");
  }
}

function showVoiceSuccess(mode, msg) {
  if (mode === "inline") {
    inlineVoiceStatus.textContent = `✅ ${msg}`;
    inlineVoiceStatus.className = "alert alert-success";
  } else {
    voiceSuccessMessage.textContent = msg;
    voiceSuccessAlert.classList.remove("hidden");
    voiceErrorAlert.classList.add("hidden");
    setVoiceStatus("success", "Transcription successful");
  }
}

function hideVoiceAlerts(mode) {
  if (mode === "inline") {
    inlineVoiceStatus.classList.add("hidden");
  } else {
    voiceErrorAlert.classList.add("hidden");
    voiceSuccessAlert.classList.add("hidden");
  }
}

function syncVoiceSupportUI() {
  const secure = isSecureForMic();
  const backendReady = !backendSttInfo || backendSttInfo.available !== false;
  const browserFallback = !backendReady && hasBrowserSpeechSupport();
  const canRecord = backendReady ? hasMediaRecorderSupport() : browserFallback;

  if (backendSttInfo) {
    if (backendSttInfo.available && backendSttInfo.engine === "groq-whisper") {
      voiceEngineNote.textContent = `Cloud engine: Groq Whisper (${backendSttInfo.model_size}) — works in Brave, Chrome, Firefox & Safari`;
    } else if (backendSttInfo.available) {
      voiceEngineNote.textContent = `Local engine: faster-whisper (${backendSttInfo.model_size}) — no Google cloud needed`;
    } else if (browserFallback) {
      voiceEngineNote.textContent = "Cloud mode: Browser Voice Recognition active (English & Hindi live mic)";
    } else {
      voiceEngineNote.textContent = "Voice transcription unavailable in this browser — type/paste text below";
    }
  }

  voiceSecureBanner.classList.toggle("hidden", secure);
  if (browserFallback) {
    voiceUnsupportedBanner.classList.add("hidden");
  } else if (!backendReady && !browserFallback) {
    voiceUnsupportedText.innerHTML =
      '<strong>Live voice transcription is unavailable in this browser on the cloud deployment.</strong> ' +
      'Please open this site in <strong>Chrome or Edge</strong> for live microphone input, or type/paste text directly below.';
    voiceUnsupportedBanner.classList.remove("hidden");
  } else if (!hasMediaRecorderSupport()) {
    voiceUnsupportedText.innerHTML =
      '<strong>Live microphone recording (MediaRecorder) is unavailable in this browser.</strong> ' +
      'You can upload a WebM, WAV, or MP3 audio file or type/paste text directly below.';
    voiceUnsupportedBanner.classList.remove("hidden");
  } else {
    voiceUnsupportedBanner.classList.add("hidden");
  }

  const usable = secure && canRecord;
  voiceHeroMicBtn.disabled = !usable || isProcessingAudio;
  startRecordBtn.disabled = !usable || isRecording || isStartingSpeech || isProcessingAudio;
  stopRecordBtn.disabled = !isRecording || activeVoiceMode !== "studio";
  retryRecordBtn.disabled = !usable || isProcessingAudio;
  voiceAudioFileInput.disabled = !backendReady || isRecording || isProcessingAudio;
  const uploadLbl = document.getElementById("uploadAudioLabel");
  if (uploadLbl) {
    uploadLbl.title = backendReady
      ? "Upload WebM, WAV, MP3, OGG, M4A, or FLAC"
      : "Audio file upload requires local server STT — live microphone works in Chrome/Edge";
    uploadLbl.classList.toggle("hidden", !backendReady);
  }

  if (!secure) {
    setVoiceStatus("error", "Requires HTTPS or localhost");
    voiceFallbackBox.classList.remove("hidden");
  } else if (!canRecord) {
    setVoiceStatus("error", "Use Chrome/Edge or type text");
    voiceFallbackBox.classList.remove("hidden");
  } else if (!isRecording && !isProcessingAudio) {
    voiceFallbackBox.classList.add("hidden");
    setVoiceStatus("ready", "Ready to record");
  }
}

function releaseMediaStream() {
  stopWaveformVisualizer();
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => {
      try { track.stop(); } catch { /* ignore */ }
    });
    mediaStream = null;
  }
}

function clearRecordTimer() {
  if (recordTimerHandle) {
    window.clearInterval(recordTimerHandle);
    recordTimerHandle = null;
  }
}

function setRecordingUI(active, mode) {
  isRecording = active;
  const studioActive = active && mode === "studio";
  voiceHeroMicBtn.classList.toggle("recording", studioActive);
  startRecordBtn.disabled = active || isStartingSpeech || isProcessingAudio;
  stopRecordBtn.disabled = !studioActive;
  if (studioActive) {
    setVoiceStatus("recording", "Recording in progress (00:00)");
    voiceInterimText.textContent = "Recording directly from your microphone... Click Stop when finished.";
    voiceInterimText.classList.remove("hidden");
  }

  const inlineActive = active && mode === "inline";
  inlineMicBtn.classList.toggle("recording", inlineActive);
  inlineMicBtn.setAttribute("aria-pressed", inlineActive ? "true" : "false");
  inlineMicDot.classList.toggle("hidden", !inlineActive);
  inlineMicLabel.textContent = inlineActive ? "Stop & Transcribe" : "🎙️ Voice Input";
}

function setPreviewAudio(blob) {
  if (previewAudioUrl) {
    URL.revokeObjectURL(previewAudioUrl);
    previewAudioUrl = null;
  }
  if (!blob) {
    voiceAudioPreview.classList.add("hidden");
    voiceAudioPreview.removeAttribute("src");
    return;
  }
  previewAudioUrl = URL.createObjectURL(blob);
  voiceAudioPreview.src = previewAudioUrl;
  voiceAudioPreview.classList.remove("hidden");
}

function micErrorMessage(err) {
  const name = (err && err.name) || "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return "Microphone permission denied. Click the lock/site-info icon in your browser address bar, set Microphone to 'Allow', refresh, and retry.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "No microphone was found on this device. Connect/enable a microphone, or use 'Upload Audio' (WebM/WAV/MP3) or manual text entry.";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "Your microphone is busy or locked by another application (e.g. Zoom, Teams, Meet). Close that app and click Retry Recording.";
  }
  if (name === "SecurityError") {
    return "Microphone access was blocked because this page is not served over HTTPS or localhost (127.0.0.1).";
  }
  return `Could not access the microphone (${name || "error"}). Please check browser permissions or upload an audio file instead.`;
}

async function uploadAndTranscribeAudio(blobOrFile, filename, mode) {
  if (!blobOrFile || blobOrFile.size < 128) {
    showVoiceError(mode, "The recording is empty or too short. Please speak for at least 1 second and click Retry Recording.");
    return;
  }
  if (blobOrFile.size > MAX_AUDIO_SIZE_BYTES) {
    showVoiceError(mode, `Audio file is too large (${formatBytes(blobOrFile.size)}). Maximum allowed size is 15 MB.`);
    return;
  }

  isProcessingAudio = true;
  hideVoiceAlerts(mode);
  const langChoice = mode === "inline"
    ? (selectedLanguage === "hindi" ? "hi-IN" : selectedLanguage === "english" ? "en-IN" : "auto")
    : voiceLangSelect.value;

  const isGroq = backendSttInfo && backendSttInfo.engine === "groq-whisper";
  if (mode === "studio") {
    setVoiceStatus("processing", "Processing audio...");
    voiceInterimText.textContent = isGroq
      ? "Transcribing audio with Whisper cloud engine and running sentiment analysis..."
      : "Transcribing audio locally with faster-whisper and running sentiment analysis...";
    voiceInterimText.classList.remove("hidden");
    startRecordBtn.disabled = true;
    stopRecordBtn.disabled = true;
    voiceHeroMicBtn.disabled = true;
    analyzeVoiceBtn.disabled = true;
  } else {
    inlineVoiceStatus.textContent = isGroq
      ? "⏳ Processing audio with Whisper cloud engine..."
      : "⏳ Processing audio locally with faster-whisper...";
    inlineVoiceStatus.className = "alert alert-info";
  }

  const form = new FormData();
  form.append("audio", blobOrFile, filename);
  form.append("language", langChoice);
  form.append("analyze", mode === "studio" ? "true" : "false");

  try {
    const res = await fetch(`${API_BASE}/api/transcribe`, { method: "POST", body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Transcription failed (HTTP ${res.status}).`);
    }

    const transcript = String(data.transcript || data.text || "").trim();
    if (!transcript) {
      throw new Error("No speech could be transcribed from this recording. Please try again.");
    }

    const stt = data.stt || {};
    const metaNote = `${stt.detected_language ? stt.detected_language.toUpperCase() : "AUTO"}${stt.duration_seconds ? ` • ${stt.duration_seconds}s` : ""}`;

    if (mode === "inline") {
      const existing = textInput.value.trim();
      textInput.value = existing ? `${existing} ${transcript}` : transcript;
      updateWordCount(textInput, wordCountEl, true);
      showVoiceSuccess("inline", `Transcribed (${metaNote}) — ready to analyze.`);
    } else {
      voiceTranscript.value = transcript;
      updateWordCount(voiceTranscript, voiceWordCount, false);
      voiceInterimText.classList.add("hidden");
      voiceFallbackBox.classList.add("hidden");
      showVoiceSuccess("studio", `Transcription successful (${metaNote}) — sentiment analyzed automatically!`);

      if (data.analysis) {
        renderVoiceResult(data.analysis);
        addToHistory(data.analysis);
      } else if (data.warning) {
        showVoiceError("studio", data.warning);
      }
    }
  } catch (err) {
    const rawMsg = err instanceof TypeError
      ? "Cannot reach the Flask backend (/api/transcribe). Make sure python app.py is running."
      : (err.message || "Audio transcription failed.");
    if (/faster-whisper|not installed|unavailable on the cloud/i.test(rawMsg)) {
      backendSttInfo = Object.assign({}, backendSttInfo || {}, { available: false });
      syncVoiceSupportUI();
      const friendly = hasBrowserSpeechSupport()
        ? "Live Browser Voice Recognition is now ready! Please click Start Recording again (no server install needed)."
        : "Server audio transcription is unavailable on the cloud deployment. Please use Chrome or Edge for live mic input, or type/paste text below.";
      if (mode === "studio") {
        voiceInterimText.classList.add("hidden");
        setVoiceStatus(hasBrowserSpeechSupport() ? "ready" : "error", hasBrowserSpeechSupport() ? "Ready to record" : "Use Chrome/Edge or type text");
        voiceErrorAlert.classList.add("hidden");
        voiceSuccessAlert.classList.add("hidden");
        if (hasBrowserSpeechSupport()) showVoiceSuccess("studio", friendly);
        else showVoiceError("studio", friendly);
      } else {
        inlineVoiceStatus.textContent = friendly;
        inlineVoiceStatus.className = "alert alert-info";
      }
    } else {
      showVoiceError(mode, rawMsg);
      if (mode === "studio") voiceInterimText.classList.add("hidden");
    }
  } finally {
    isProcessingAudio = false;
    analyzeVoiceBtn.disabled = false;
    const usable = isSecureForMic() && hasMediaRecorderSupport() && (!backendSttInfo || backendSttInfo.available !== false);
    voiceHeroMicBtn.disabled = !usable;
    startRecordBtn.disabled = !usable || isRecording;
    stopRecordBtn.disabled = !isRecording || activeVoiceMode !== "studio";
    if (mode === "inline") {
      inlineMicBtn.disabled = false;
    }
  }
}

function startBrowserSpeechRecognition(mode) {
  const Ctor = getSpeechRecognitionCtor();
  if (!Ctor) {
    showVoiceError(mode, "Live voice recognition is unavailable in this browser. Please try Chrome or Edge, or type text below.");
    return;
  }

  usingBrowserSpeech = true;
  discardRecordingOnStop = false;
  activeVoiceMode = mode;
  browserFinalTranscript = "";

  const rec = new Ctor();
  const selLang = mode === "inline"
    ? (selectedLanguage === "hindi" ? "hi-IN" : selectedLanguage === "english" ? "en-IN" : "en-IN")
    : (voiceLangSelect.value === "auto" ? "en-IN" : voiceLangSelect.value);
  rec.lang = selLang;
  rec.continuous = true;
  rec.interimResults = true;
  rec.maxAlternatives = 1;
  browserRecognition = rec;

  rec.onstart = () => {
    recordStartTime = Date.now();
    if (mode === "studio") {
      voiceTimerEl.textContent = "00:00";
      voiceFallbackBox.classList.add("hidden");
      voiceInterimText.textContent = `Listening (${selLang})... Speak clearly, then click Stop.`;
      voiceInterimText.classList.remove("hidden");
    } else {
      inlineVoiceStatus.textContent = `🎙️ Listening (${selLang})... Speak clearly, then click 'Stop & Transcribe'.`;
      inlineVoiceStatus.className = "alert alert-info";
    }
    setRecordingUI(true, mode);
    clearRecordTimer();
    recordTimerHandle = window.setInterval(() => {
      const clock = formatDurationClock(Date.now() - recordStartTime);
      if (mode === "studio") {
        voiceTimerEl.textContent = clock;
        setVoiceStatus("recording", `Listening (${clock})`);
      } else {
        inlineVoiceStatus.textContent = `🎙️ Listening (${clock})... Click 'Stop & Transcribe' when finished.`;
      }
    }, 500);
  };

  rec.onresult = (event) => {
    let interim = "";
    let finals = "";
    for (let i = 0; i < event.results.length; i++) {
      const chunk = event.results[i][0].transcript;
      if (event.results[i].isFinal) finals += `${chunk} `;
      else interim += chunk;
    }
    browserFinalTranscript = finals.trim();
    const preview = `${browserFinalTranscript}${interim ? ` ${interim}` : ""}`.trim();
    if (mode === "studio") {
      voiceTranscript.value = preview;
      updateWordCount(voiceTranscript, voiceWordCount, false);
      voiceInterimText.textContent = preview || "Listening...";
    } else if (preview) {
      inlineVoiceStatus.textContent = `🎙️ ${preview}`;
    }
  };

  rec.onerror = (event) => {
    const code = (event && event.error) || "";
    if (code === "no-speech" || code === "aborted") return;
    if (code === "not-allowed" || code === "service-not-allowed") {
      showVoiceError(mode, "Microphone permission denied. Allow Microphone access in your browser settings and try again.");
    } else if (code === "network") {
      const isBrave = Boolean(navigator.brave);
      showVoiceError(
        mode,
        isBrave
          ? "Brave Browser blocks built-in voice recognition (Google speech service). Please open https://sentiment-hub-black.vercel.app/ in Google Chrome or Microsoft Edge for live mic input, or type/paste text below."
          : "Browser speech service could not be reached (blocked by browser/VPN/firewall). Try Google Chrome or Microsoft Edge, or type/paste text below."
      );
    } else {
      showVoiceError(mode, `Browser voice recognition error (${code || "unknown"}). Try Google Chrome or Microsoft Edge, or type/paste text below.`);
    }
  };

  rec.onend = () => {
    const finishedMode = activeVoiceMode || mode;
    const shouldDiscard = discardRecordingOnStop;
    const finalTxt = (finishedMode === "studio" ? voiceTranscript.value : browserFinalTranscript).trim();
    clearRecordTimer();
    browserRecognition = null;
    usingBrowserSpeech = false;
    discardRecordingOnStop = false;
    setRecordingUI(false, finishedMode);
    activeVoiceMode = null;

    if (shouldDiscard) {
      if (finishedMode === "studio") {
        setVoiceStatus("ready", "Ready to record");
        voiceInterimText.classList.add("hidden");
      }
      return;
    }
    if (!finalTxt) {
      if (finishedMode === "studio") {
        setVoiceStatus("ready", "Ready to record");
        voiceInterimText.classList.add("hidden");
      }
      return;
    }
    if (finishedMode === "inline") {
      const existing = textInput.value.trim();
      textInput.value = existing ? `${existing} ${finalTxt}` : finalTxt;
      updateWordCount(textInput, wordCountEl, true);
      showVoiceSuccess("inline", `Transcribed (${selLang}) — ready to analyze.`);
    } else {
      voiceTranscript.value = finalTxt;
      updateWordCount(voiceTranscript, voiceWordCount, false);
      voiceInterimText.classList.add("hidden");
      showVoiceSuccess("studio", `Transcription complete (${selLang}) — running sentiment analysis...`);
      if (analyzeVoiceBtn && !analyzeVoiceBtn.disabled) analyzeVoiceBtn.click();
    }
  };

  try {
    rec.start();
  } catch (err) {
    browserRecognition = null;
    usingBrowserSpeech = false;
    activeVoiceMode = null;
    showVoiceError(mode, `Could not start voice recognition (${err.message || "error"}).`);
  }
}

async function startAudioRecording(mode) {
  if (isStartingSpeech || isProcessingAudio) return;
  if (isRecording) {
    stopAudioRecording(false);
    return;
  }

  hideVoiceAlerts(mode);
  if (!isSecureForMic()) {
    showVoiceError(mode, "Microphone access requires HTTPS or localhost (127.0.0.1). Please open http://127.0.0.1:5000.");
    return;
  }
  if (shouldUseBrowserSpeech()) {
    startBrowserSpeechRecognition(mode);
    return;
  }
  if (!hasMediaRecorderSupport()) {
    showVoiceError(mode, "Your browser does not support MediaRecorder audio capture. Upload a WebM/WAV/MP3 file or type text manually.");
    return;
  }
  if (backendSttInfo && backendSttInfo.available === false) {
    showVoiceError(mode, "Live voice transcription is unavailable in this browser on the cloud deployment. Please try Chrome or Edge, or type text below.");
    return;
  }

  isStartingSpeech = true;
  discardRecordingOnStop = false;
  activeVoiceMode = mode;
  audioChunks = [];
  if (mode === "studio") {
    voiceFallbackBox.classList.add("hidden");
    setVoiceStatus("processing", "Requesting microphone...");
    startRecordBtn.disabled = true;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  } catch (err) {
    isStartingSpeech = false;
    activeVoiceMode = null;
    startRecordBtn.disabled = false;
    showVoiceError(mode, micErrorMessage(err));
    return;
  }

  const chosenMime = pickSupportedAudioMime();
  let recorder;
  try {
    recorder = chosenMime ? new MediaRecorder(mediaStream, { mimeType: chosenMime }) : new MediaRecorder(mediaStream);
  } catch (err) {
    releaseMediaStream();
    isStartingSpeech = false;
    activeVoiceMode = null;
    startRecordBtn.disabled = false;
    showVoiceError(mode, `Could not initialize audio recorder (${err.message || "unsupported format"}). Try Upload Audio or type manually.`);
    return;
  }

  mediaRecorder = recorder;
  recorder.ondataavailable = (event) => {
    if (event.data && event.data.size > 0) {
      audioChunks.push(event.data);
    }
  };

  recorder.onerror = (event) => {
    clearRecordTimer();
    releaseMediaStream();
    const errMsg = (event && event.error && event.error.message) || "Microphone recording error occurred.";
    setRecordingUI(false, mode);
    activeVoiceMode = null;
    mediaRecorder = null;
    showVoiceError(mode, errMsg);
  };

  recorder.onstop = async () => {
    const finishedMode = activeVoiceMode || mode;
    const shouldDiscard = discardRecordingOnStop;
    const recMime = recorder.mimeType || chosenMime || "audio/webm";
    const chunks = audioChunks.slice();

    clearRecordTimer();
    releaseMediaStream();
    mediaRecorder = null;
    audioChunks = [];
    discardRecordingOnStop = false;
    setRecordingUI(false, finishedMode);
    activeVoiceMode = null;

    if (shouldDiscard) {
      if (finishedMode === "studio") setVoiceStatus("ready", "Ready to record");
      return;
    }

    const blob = new Blob(chunks, { type: recMime });
    const ext = mimeToFileExt(recMime);
    if (finishedMode === "studio") setPreviewAudio(blob);
    await uploadAndTranscribeAudio(blob, `recording${ext}`, finishedMode);
  };

  try {
    recorder.start(250);
    isStartingSpeech = false;
    recordStartTime = Date.now();
    if (mode === "studio") voiceTimerEl.textContent = "00:00";
    setRecordingUI(true, mode);
    if (mode === "studio" && mediaStream) startWaveformVisualizer(mediaStream);

    if (mode === "inline") {
      inlineVoiceStatus.textContent = "🎙️ Recording in progress... Speak clearly, then click 'Stop & Transcribe'.";
      inlineVoiceStatus.className = "alert alert-info";
    }

    clearRecordTimer();
    recordTimerHandle = window.setInterval(() => {
      const elapsed = Date.now() - recordStartTime;
      const clock = formatDurationClock(elapsed);
      if (mode === "studio") {
        voiceTimerEl.textContent = clock;
        setVoiceStatus("recording", `Recording in progress (${clock})`);
      } else {
        inlineVoiceStatus.textContent = `🎙️ Recording (${clock})... Click 'Stop & Transcribe' when finished.`;
      }
      // Auto-stop at 2 minutes to keep payload well within 15 MB
      if (elapsed >= 120000) stopAudioRecording(false);
    }, 500);
  } catch (err) {
    clearRecordTimer();
    releaseMediaStream();
    mediaRecorder = null;
    isStartingSpeech = false;
    activeVoiceMode = null;
    setRecordingUI(false, mode);
    showVoiceError(mode, `Could not start recording (${err.message || "error"}).`);
  }
}

function stopAudioRecording(discard = false) {
  discardRecordingOnStop = Boolean(discard);
  clearRecordTimer();
  if (usingBrowserSpeech && browserRecognition) {
    try { browserRecognition.stop(); } catch { usingBrowserSpeech = false; browserRecognition = null; setRecordingUI(false, activeVoiceMode || "studio"); activeVoiceMode = null; }
    return;
  }
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    try { mediaRecorder.stop(); } catch { releaseMediaStream(); }
  } else {
    releaseMediaStream();
    setRecordingUI(false, activeVoiceMode || "studio");
    activeVoiceMode = null;
  }
}

startRecordBtn.addEventListener("click", () => startAudioRecording("studio"));
stopRecordBtn.addEventListener("click", () => stopAudioRecording(false));
voiceHeroMicBtn.addEventListener("click", () => {
  if (isRecording) stopAudioRecording(false);
  else startAudioRecording("studio");
});
retryRecordBtn.addEventListener("click", () => {
  if (isRecording) stopAudioRecording(true);
  hideVoiceAlerts("studio");
  voiceInterimText.classList.add("hidden");
  setPreviewAudio(null);
  voiceTimerEl.textContent = "00:00";
  setVoiceStatus("ready", "Ready to record");
  window.setTimeout(() => startAudioRecording("studio"), 120);
});

inlineMicBtn.addEventListener("click", () => {
  if (isRecording && activeVoiceMode === "inline") stopAudioRecording(false);
  else startAudioRecording("inline");
});

voiceAudioFileInput.addEventListener("click", () => { voiceAudioFileInput.value = ""; });
voiceAudioFileInput.addEventListener("change", async () => {
  const file = voiceAudioFileInput.files && voiceAudioFileInput.files[0];
  if (!file) return;
  const idx = file.name.lastIndexOf(".");
  const ext = idx >= 0 ? file.name.slice(idx).toLowerCase() : "";
  if (!ALLOWED_AUDIO_EXTS.has(ext)) {
    showVoiceError("studio", `Unsupported audio format "${ext || "unknown"}". Please upload WebM, WAV, MP3, OGG, M4A, MP4, or FLAC.`);
    return;
  }
  setPreviewAudio(file);
  voiceTimerEl.textContent = "FILE";
  await uploadAndTranscribeAudio(file, file.name, "studio");
});

voiceTranscript.addEventListener("input", () => updateWordCount(voiceTranscript, voiceWordCount, false));

function renderVoiceResult(data) {
  const banner = document.getElementById("voiceResultBanner");
  banner.classList.remove("sentiment-positive", "sentiment-neutral", "sentiment-negative");
  banner.classList.add(`sentiment-${data.sentiment}`);
  document.getElementById("voiceResultEmoji").textContent = data.emoji || "🔎";
  document.getElementById("voiceResultLabel").textContent = data.label || data.sentiment;
  document.getElementById("voiceConfidencePill").textContent = `${fmtPct(data.confidence)} confidence`;
  document.getElementById("voiceDetectedLangPill").textContent = `🌐 ${data.language_label || "English"}${data.is_mixed ? " • Mixed" : ""}`;

  const emoPill = document.getElementById("voiceEmotionPill");
  if (data.emotion) {
    const em = EMOTION_META[data.emotion] || { label: data.emotion, emoji: "🙂" };
    emoPill.textContent = `${data.emotion_emoji || em.emoji} ${data.emotion_label || em.label} (${fmtPct(data.emotion_confidence)})`;
    emoPill.classList.remove("hidden");
  } else emoPill.classList.add("hidden");

  const offPill = document.getElementById("voiceOffensivePill");
  if (data.offensive_status) {
    const isOff = data.offensive_status === "offensive";
    offPill.classList.remove("hidden", "offensive", "non-offensive");
    offPill.classList.add(isOff ? "offensive" : "non-offensive");
    offPill.textContent = isOff ? `⚠️ Offensive (${fmtPct(data.offensive_confidence)})` : `✅ Non-Offensive`;
  } else offPill.classList.add("hidden");

  document.getElementById("voiceResultExcerpt").textContent = `"${data.text}"`;
  const expBox = document.getElementById("voiceExplanationBox");
  if (data.explanation) {
    document.getElementById("voiceExplanationText").textContent = data.explanation;
    expBox.classList.remove("hidden");
  } else expBox.classList.add("hidden");

  const sc = data.scores || { positive: 0, neutral: 0, negative: 0 };
  document.getElementById("voiceSentBars").innerHTML = ["positive", "neutral", "negative"]
    .map((k) => {
      const emoji = k === "positive" ? "😊" : k === "neutral" ? "😐" : "😞";
      return `<div class="bar-item"><div class="bar-meta"><span class="bar-name">${emoji} ${k[0].toUpperCase() + k.slice(1)}</span><span class="bar-value">${fmtPct(sc[k])}</span></div>
        <div class="bar-track"><div class="bar-fill fill-${k}" style="width:${Math.min(100, (sc[k] || 0) * 100).toFixed(1)}%"></div></div></div>`;
    }).join("");

  document.getElementById("voiceResultCard").classList.remove("hidden");
  voiceResetBtn.classList.remove("hidden");
  if (typeof window.onVoiceResultRendered === "function") window.onVoiceResultRendered(data);
}

analyzeVoiceBtn.addEventListener("click", async () => {
  hideVoiceAlerts("studio");
  const text = voiceTranscript.value.trim();
  if (!text) {
    showVoiceError("studio", "Please record audio, upload an audio file, or type a sentence before analyzing.");
    voiceTranscript.focus();
    return;
  }
  if (isRecording) stopAudioRecording(true);
  analyzeVoiceBtn.disabled = true;
  voiceSpinner.classList.remove("hidden");
  analyzeVoiceBtnText.textContent = "Analyzing...";
  try {
    const data = await callPredictApi(text, "auto");
    renderVoiceResult(data);
    addToHistory(data);
    showVoiceSuccess("studio", "Sentiment analysis complete!");
  } catch (err) {
    showVoiceError("studio", err instanceof TypeError ? "Backend offline. Start Flask (python app.py)." : err.message);
  } finally {
    analyzeVoiceBtn.disabled = false;
    voiceSpinner.classList.add("hidden");
    analyzeVoiceBtnText.textContent = "Analyze Sentiment";
  }
});

function resetVoiceStudio() {
  if (isRecording) stopAudioRecording(true);
  voiceTranscript.value = "";
  updateWordCount(voiceTranscript, voiceWordCount, false);
  hideVoiceAlerts("studio");
  voiceInterimText.classList.add("hidden");
  voiceFallbackBox.classList.add("hidden");
  setPreviewAudio(null);
  voiceTimerEl.textContent = "00:00";
  document.getElementById("voiceResultCard").classList.add("hidden");
  voiceResetBtn.classList.add("hidden");
  syncVoiceSupportUI();
}
clearVoiceBtn.addEventListener("click", resetVoiceStudio);
voiceResetBtn.addEventListener("click", resetVoiceStudio);

// ==================== QUICK HISTORY ====================
function renderQuickHistory() {
  const items = loadHistory().slice(0, 5);
  const list = document.getElementById("historyQuickList");
  const clearB = document.getElementById("clearHistoryQuickBtn");
  const viewAll = document.getElementById("viewAllHistoryBtn");
  clearB.classList.toggle("hidden", items.length === 0);
  viewAll.classList.toggle("hidden", items.length === 0);
  if (!items.length) {
    list.innerHTML = '<p class="empty-state">Your recent predictions with timestamps will appear here.</p>';
    return;
  }
  list.innerHTML = "";
  items.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item";
    btn.innerHTML = `<div class="history-item-top"><span class="history-badge ${item.sentiment}">${item.emoji} ${item.label}</span><span class="history-conf">${SHORT_LANG[item.language] || "EN"} • ${fmtPct(item.confidence)}</span></div>`;
    const preview = document.createElement("div");
    preview.className = "history-text";
    preview.textContent = item.text;
    const time = document.createElement("div");
    time.className = "history-time";
    time.textContent = fmtTime(item.timestamp);
    btn.append(preview, time);
    btn.addEventListener("click", () => {
      textInput.value = item.text;
      updateWordCount(textInput, wordCountEl, true);
      hideError();
      renderResult(item);
      switchTab("analyze");
    });
    list.appendChild(btn);
  });
}
document.getElementById("clearHistoryQuickBtn").addEventListener("click", () => {
  saveHistory([]);
  renderQuickHistory();
  renderFullHistory();
  renderDashboard();
});

// ==================== SVG DONUT, BARS & WORD CLOUD ====================
function renderDonut(containerId, legendId, counts) {
  const container = document.getElementById(containerId);
  const legend = document.getElementById(legendId);
  const entries = [
    { label: "Positive", color: "#10b981", val: counts.positive || 0 },
    { label: "Neutral", color: "#3b82f6", val: counts.neutral || 0 },
    { label: "Negative", color: "#ef4444", val: counts.negative || 0 },
  ];
  const total = entries.reduce((acc, x) => acc + x.val, 0);
  if (!total) { container.innerHTML = '<p class="empty-state">No data</p>'; legend.innerHTML = ""; return; }
  const r = 60, c = 2 * Math.PI * r;
  let offset = 0, circles = "";
  entries.forEach((e) => {
    if (!e.val) return;
    const frac = e.val / total, dash = frac * c;
    circles += `<circle class="donut-seg" cx="85" cy="85" r="${r}" fill="none" stroke="${e.color}" stroke-width="24"
      stroke-dasharray="${dash} ${c}" stroke-dashoffset="${-offset}" transform="rotate(-90 85 85)"
      data-tip="${e.label}: ${e.val} (${(frac * 100).toFixed(1)}%)" />`;
    offset += dash;
  });
  container.innerHTML = `<svg class="donut-svg" viewBox="0 0 170 170" role="img" aria-label="Sentiment distribution chart">
    <circle cx="85" cy="85" r="${r}" fill="none" stroke="rgba(148,163,184,0.2)" stroke-width="24" />
    ${circles}
    <text x="85" y="81" text-anchor="middle" fill="var(--text)" font-size="22" font-weight="800">${total}</text>
    <text x="85" y="99" text-anchor="middle" fill="var(--text-muted)" font-size="11" font-weight="600">total</text>
  </svg>`;
  container.querySelectorAll(".donut-seg").forEach((seg) => {
    seg.addEventListener("mousemove", (ev) => showTooltip(seg.getAttribute("data-tip"), ev.clientX, ev.clientY));
    seg.addEventListener("mouseleave", hideTooltip);
  });
  legend.innerHTML = entries.map((e) => `<div class="legend-item"><span class="legend-left"><span class="legend-dot" style="background:${e.color}"></span>${e.label}</span><span class="legend-val">${e.val} (${((e.val / total) * 100).toFixed(1)}%)</span></div>`).join("");
}

function renderDistBars(containerId, items, total) {
  const el = document.getElementById(containerId);
  if (!items.length || !total) { el.innerHTML = '<p class="empty-state">No data yet.</p>'; return; }
  el.innerHTML = items.map((it) => {
    const pct = (it.value / total) * 100;
    return `<div class="bar-item"><div class="bar-meta"><span class="bar-name">${it.label}</span><span class="bar-value">${it.display || `${it.value} (${pct.toFixed(1)}%)`}</span></div>
      <div class="bar-track"><div class="bar-fill ${it.fillClass}" style="width:${Math.min(100, pct).toFixed(1)}%"></div></div></div>`;
  }).join("");
}

function renderWordCloud(containerId, words) {
  const el = document.getElementById(containerId);
  if (!words || !words.length) { el.innerHTML = '<p class="empty-state">Not enough meaningful words yet.</p>'; return; }
  const counts = words.map((w) => w.count);
  const maxC = Math.max(...counts), minC = Math.min(...counts);
  el.innerHTML = "";
  words.forEach((w) => {
    const span = document.createElement("span");
    span.className = `wc-word ${w.sentiment}`;
    const ratio = maxC === minC ? 0.5 : (w.count - minC) / (maxC - minC);
    span.style.fontSize = `${(0.84 + ratio * 1.4).toFixed(2)}rem`;
    span.textContent = w.word;
    const b = w.breakdown || {};
    span.addEventListener("mousemove", (ev) => showTooltip(`${w.word} — ${w.count}x (Pos: ${b.positive || 0}, Neu: ${b.neutral || 0}, Neg: ${b.negative || 0})`, ev.clientX, ev.clientY));
    span.addEventListener("mouseleave", hideTooltip);
    el.appendChild(span);
  });
}

// ==================== ANALYTICS ====================
document.getElementById("analyticsSourceSwitch").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-source]");
  if (!btn) return;
  analyticsSource = btn.getAttribute("data-source");
  document.querySelectorAll("#analyticsSourceSwitch .lang-pill").forEach((b) => b.classList.toggle("active", b === btn));
  renderAnalyticsDashboard();
});

function renderVerticalBarChart(containerId, counts) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const items = [
    { label: "Positive", val: counts.positive || 0, color: "#10b981" },
    { label: "Neutral", val: counts.neutral || 0, color: "#3b82f6" },
    { label: "Negative", val: counts.negative || 0, color: "#ef4444" },
  ];
  const maxVal = Math.max(1, ...items.map((x) => x.val));
  const total = items.reduce((a, b) => a + b.val, 0);
  if (!total) { el.innerHTML = '<p class="empty-state">No data yet.</p>'; return; }

  const barW = 64, chartH = 140, baseY = 165, gap = 46, startX = 62;
  const rects = items.map((it, idx) => {
    const h = Math.max(it.val > 0 ? 10 : 2, (it.val / maxVal) * chartH);
    const x = startX + idx * (barW + gap);
    const y = baseY - h;
    const pct = ((it.val / total) * 100).toFixed(1);
    return `<g>
      <rect class="vbar-rect" x="${x}" y="${y}" width="${barW}" height="${h}" rx="10" fill="${it.color}"
        data-tip="${it.label}: ${it.val} (${pct}%)" />
      <text x="${x + barW / 2}" y="${y - 8}" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="800">${it.val}</text>
      <text x="${x + barW / 2}" y="${baseY + 22}" text-anchor="middle" fill="var(--text-secondary)" font-size="12" font-weight="600">${it.label}</text>
    </g>`;
  }).join("");

  el.innerHTML = `<svg class="vbar-svg" viewBox="0 0 390 205" role="img" aria-label="Sentiment counts bar chart">
    <line x1="28" y1="${baseY}" x2="362" y2="${baseY}" stroke="var(--border-strong)" stroke-width="1.5" />
    <line x1="28" y1="${baseY - chartH * 0.5}" x2="362" y2="${baseY - chartH * 0.5}" stroke="var(--border)" stroke-dasharray="4 4" />
    <line x1="28" y1="${baseY - chartH}" x2="362" y2="${baseY - chartH}" stroke="var(--border)" stroke-dasharray="4 4" />
    ${rects}
  </svg>`;
  el.querySelectorAll(".vbar-rect").forEach((rect) => {
    rect.addEventListener("mousemove", (ev) => showTooltip(rect.getAttribute("data-tip"), ev.clientX, ev.clientY));
    rect.addEventListener("mouseleave", hideTooltip);
  });
}

function renderTrendChart(containerId, items) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!items || items.length < 2) {
    el.innerHTML = '<p class="empty-state">Add at least 2 timestamped analyses to see sentiment trends over time.</p>';
    return;
  }

  // Group chronologically by date (or keep ordered buckets if all from same day)
  const sorted = [...items].sort((a, b) => new Date(a.timestamp || 0) - new Date(b.timestamp || 0));
  const uniqueDates = new Set(sorted.map((it) => (it.timestamp ? String(it.timestamp).slice(0, 10) : "Now")));
  const buckets = [];

  if (uniqueDates.size >= 2) {
    const map = new Map();
    sorted.forEach((it) => {
      const key = it.timestamp ? String(it.timestamp).slice(5, 10) : "Now";
      if (!map.has(key)) map.set(key, { label: key, positive: 0, neutral: 0, negative: 0 });
      const b = map.get(key);
      if (b[it.sentiment] !== undefined) b[it.sentiment]++;
    });
    map.forEach((v) => buckets.push(v));
  } else {
    // Cumulative progression across recent sequence (real points, zero fake dates!)
    let p = 0, u = 0, n = 0;
    const step = Math.max(1, Math.ceil(sorted.length / 8));
    sorted.forEach((it, idx) => {
      if (it.sentiment === "positive") p++;
      else if (it.sentiment === "negative") n++;
      else u++;
      if ((idx + 1) % step === 0 || idx === sorted.length - 1) {
        buckets.push({ label: `#${idx + 1}`, positive: p, neutral: u, negative: n });
      }
    });
  }

  const maxY = Math.max(1, ...buckets.map((b) => Math.max(b.positive, b.neutral, b.negative)));
  const W = 720, H = 190, padL = 36, padR = 24, padT = 18, padB = 34;
  const innerW = W - padL - padR, innerH = H - padT - padB;
  const xPos = (i) => buckets.length === 1 ? padL + innerW / 2 : padL + (i / (buckets.length - 1)) * innerW;
  const yPos = (v) => padT + innerH - (v / maxY) * innerH;

  const mkLine = (key, color) => {
    const pts = buckets.map((b, i) => `${xPos(i).toFixed(1)},${yPos(b[key]).toFixed(1)}`).join(" ");
    const dots = buckets.map((b, i) =>
      `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(b[key]).toFixed(1)}" r="4" fill="${color}" stroke="var(--surface)" stroke-width="1.5" class="vbar-rect" data-tip="${b.label} — ${key}: ${b[key]}" />`
    ).join("");
    return `<polyline fill="none" stroke="${color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" points="${pts}" />${dots}`;
  };

  const xLabels = buckets.map((b, i) =>
    `<text x="${xPos(i).toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="var(--text-muted)" font-size="11" font-weight="600">${b.label}</text>`
  ).join("");

  el.innerHTML = `<svg class="vbar-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Sentiment trends over time">
    <line x1="${padL}" y1="${padT + innerH}" x2="${W - padR}" y2="${padT + innerH}" stroke="var(--border-strong)" stroke-width="1.2" />
    <line x1="${padL}" y1="${padT + innerH * 0.5}" x2="${W - padR}" y2="${padT + innerH * 0.5}" stroke="var(--border)" stroke-dasharray="4 4" />
    <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT}" stroke="var(--border)" stroke-dasharray="4 4" />
    <text x="${padL - 8}" y="${padT + 4}" text-anchor="end" fill="var(--text-muted)" font-size="10" font-weight="600">${maxY}</text>
    <text x="${padL - 8}" y="${padT + innerH + 3}" text-anchor="end" fill="var(--text-muted)" font-size="10" font-weight="600">0</text>
    ${mkLine("positive", "#10b981")}
    ${mkLine("neutral", "#3b82f6")}
    ${mkLine("negative", "#ef4444")}
    ${xLabels}
  </svg>`;
  el.querySelectorAll("[data-tip]").forEach((node) => {
    node.addEventListener("mousemove", (ev) => showTooltip(node.getAttribute("data-tip"), ev.clientX, ev.clientY));
    node.addEventListener("mouseleave", hideTooltip);
  });
}

function renderTopTerms(words) {
  const posEl = document.getElementById("topPositiveTerms");
  const negEl = document.getElementById("topNegativeTerms");
  if (!posEl || !negEl) return;
  const list = Array.isArray(words) ? words : [];
  const topPos = list
    .map((w) => ({ word: w.word, count: (w.breakdown && w.breakdown.positive) || 0 }))
    .filter((w) => w.count > 0)
    .sort((a, b) => b.count - a.count)
    .slice(0, 6);
  const topNeg = list
    .map((w) => ({ word: w.word, count: (w.breakdown && w.breakdown.negative) || 0 }))
    .filter((w) => w.count > 0)
    .sort((a, b) => b.count - a.count)
    .slice(0, 6);

  posEl.innerHTML = topPos.length
    ? topPos.map((t) => `<div class="term-row"><span class="term-word">${t.word}</span><span class="term-count pos">${t.count}x</span></div>`).join("")
    : '<p class="empty-state">No positive terms yet.</p>';
  negEl.innerHTML = topNeg.length
    ? topNeg.map((t) => `<div class="term-row"><span class="term-word">${t.word}</span><span class="term-count neg">${t.count}x</span></div>`).join("")
    : '<p class="empty-state">No negative terms yet.</p>';
}

async function downloadPdfReport(items, title, sourceLabel, triggerBtn) {
  if (!items || !items.length) return;
  const origHtml = triggerBtn ? triggerBtn.innerHTML : "";
  if (triggerBtn) { triggerBtn.disabled = true; triggerBtn.textContent = "Generating PDF..."; }
  try {
    const res = await fetch(`${API_BASE}/api/export-pdf`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items, title, source_label: sourceLabel }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || "Failed to generate PDF report.");
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "sentiment_analyzer_report.pdf";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  } catch (err) {
    alert(err.message || "PDF export failed.");
  } finally {
    if (triggerBtn) { triggerBtn.disabled = false; triggerBtn.innerHTML = origHtml; }
  }
}

function renderDashboard() {
  const items = loadHistory();
  const total = items.length;
  const sent = { positive: 0, neutral: 0, negative: 0 };
  items.forEach((it) => { if (sent[it.sentiment] !== undefined) sent[it.sentiment]++; });

  document.getElementById("dashTotal").textContent = total.toLocaleString();
  document.getElementById("dashTotalSub").textContent = total ? "Real analyses saved in session" : "Run an analysis to populate stats";
  document.getElementById("dashPosPct").textContent = total ? `${((sent.positive / total) * 100).toFixed(1)}%` : "0%";
  document.getElementById("dashPosCount").textContent = `${sent.positive} ${sent.positive === 1 ? "analysis" : "analyses"}`;
  document.getElementById("dashNegPct").textContent = total ? `${((sent.negative / total) * 100).toFixed(1)}%` : "0%";
  document.getElementById("dashNegCount").textContent = `${sent.negative} ${sent.negative === 1 ? "analysis" : "analyses"}`;
  document.getElementById("dashNeuPct").textContent = total ? `${((sent.neutral / total) * 100).toFixed(1)}%` : "0%";
  document.getElementById("dashNeuCount").textContent = `${sent.neutral} ${sent.neutral === 1 ? "analysis" : "analyses"}`;

  const chartWrap = document.getElementById("dashChartWrap");
  const chartEmpty = document.getElementById("dashChartEmpty");
  if (total === 0) {
    chartWrap.classList.add("hidden");
    chartEmpty.classList.remove("hidden");
  } else {
    chartWrap.classList.remove("hidden");
    chartEmpty.classList.add("hidden");
    renderDonut("dashDonut", "dashDonutLegend", sent);
  }

  const recentEl = document.getElementById("dashRecentList");
  if (!total) {
    recentEl.innerHTML = `<div class="empty-state-box">
      <svg class="lucide lucide-lg"><use href="#ic-history"/></svg>
      <strong>No history yet</strong>
      <p>Your latest Text and Voice sentiment analyses will appear here automatically.</p>
    </div>`;
    return;
  }
  recentEl.innerHTML = "";
  items.slice(0, 5).forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item";
    btn.innerHTML = `<div class="history-item-top"><span class="history-badge ${item.sentiment}">${item.emoji} ${item.label}</span><span class="history-conf">${SHORT_LANG[item.language] || "EN"} • ${fmtPct(item.confidence)}</span></div>`;
    const preview = document.createElement("div");
    preview.className = "history-text";
    preview.textContent = item.text;
    const time = document.createElement("div");
    time.className = "history-time";
    time.textContent = fmtTime(item.timestamp);
    btn.append(preview, time);
    btn.addEventListener("click", () => {
      textInput.value = item.text;
      updateWordCount(textInput, wordCountEl, true);
      renderResult(item);
      switchTab("analyze");
    });
    recentEl.appendChild(btn);
  });
}

async function renderAnalyticsDashboard() {
  const items = analyticsSource === "csv" && latestCsvData ? latestCsvData.results : loadHistory();
  const empty = document.getElementById("analyticsEmpty");
  const content = document.getElementById("analyticsContent");
  if (!items || !items.length) { empty.classList.remove("hidden"); content.classList.add("hidden"); return; }
  empty.classList.add("hidden"); content.classList.remove("hidden");

  const total = items.length;
  const sent = { positive: 0, neutral: 0, negative: 0 };
  const langs = { english: 0, hindi: 0, hinglish: 0 };
  const emos = {};
  let off = 0, confSum = 0;
  items.forEach((it) => {
    if (sent[it.sentiment] !== undefined) sent[it.sentiment]++;
    if (langs[it.language] !== undefined) langs[it.language]++;
    if (it.emotion) emos[it.emotion] = (emos[it.emotion] || 0) + 1;
    if (it.offensive_status === "offensive") off++;
    confSum += Number(it.confidence || 0);
  });

  document.getElementById("kpiTotal").textContent = total.toLocaleString();
  document.getElementById("kpiSourceLabel").textContent = analyticsSource === "csv" ? "From latest CSV batch" : "From session history";
  document.getElementById("kpiPosPct").textContent = `${((sent.positive / total) * 100).toFixed(1)}%`;
  document.getElementById("kpiPosCount").textContent = `${sent.positive} ${sent.positive === 1 ? "item" : "items"}`;
  document.getElementById("kpiNeuPct").textContent = `${((sent.neutral / total) * 100).toFixed(1)}%`;
  document.getElementById("kpiNeuCount").textContent = `${sent.neutral} ${sent.neutral === 1 ? "item" : "items"}`;
  document.getElementById("kpiNegPct").textContent = `${((sent.negative / total) * 100).toFixed(1)}%`;
  document.getElementById("kpiNegCount").textContent = `${sent.negative} ${sent.negative === 1 ? "item" : "items"}`;
  document.getElementById("kpiAvgConf").textContent = `${((confSum / total) * 100).toFixed(1)}%`;
  document.getElementById("kpiOffCount").textContent = `${off} offensive flagged`;

  renderDonut("analyticsDonut", "analyticsDonutLegend", sent);
  renderVerticalBarChart("analyticsVerticalBars", sent);
  const recTbl = document.getElementById("analyticsRecentTable");
  if (recTbl) {
    const topRows = items.slice(0, 8);
    let tbl = '<table class="data-table compact-table"><thead><tr><th>Text</th><th>Lang</th><th>Sentiment</th><th>Confidence</th><th>Emotion</th></tr></thead><tbody>';
    topRows.forEach((r) => {
      const safe = String(r.text || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
      const shortTxt = safe.length > 90 ? safe.slice(0, 90) + "…" : safe;
      tbl += `<tr><td class="cell-text">${shortTxt}</td><td>${SHORT_LANG[r.language] || r.language || "EN"}</td><td><span class="mini-badge ${r.sentiment}">${r.emoji || ""} ${r.label || r.sentiment}</span></td><td>${fmtPct(r.confidence)}</td><td>${r.emotion_emoji || ""} ${r.emotion_label || r.emotion || "—"}</td></tr>`;
    });
    recTbl.innerHTML = tbl + "</tbody></table>";
  }
  renderDistBars("analyticsLangBars", [
    { label: "English", value: langs.english, fillClass: "fill-english" },
    { label: "हिंदी Hindi", value: langs.hindi, fillClass: "fill-hindi" },
    { label: "Hinglish", value: langs.hinglish, fillClass: "fill-hinglish" },
  ], total);
  renderDistBars("analyticsEmotionBars", EMOTION_ORDER.map((e) => ({
    label: `${EMOTION_META[e].emoji} ${EMOTION_META[e].label}`, value: emos[e] || 0, fillClass: `fill-${e}`,
  })).sort((a, b) => b.value - a.value), total);

  renderTrendChart("analyticsTrendChart", items);
  if (typeof window.renderEnhancedTimeline === "function") window.renderEnhancedTimeline(items);
  if (analyticsSource === "csv" && latestCsvData && latestCsvData.word_cloud) {
    renderWordCloud("analyticsWordCloud", latestCsvData.word_cloud);
    renderTopTerms(latestCsvData.word_cloud);
  } else {
    try {
      const res = await fetch(`${API_BASE}/api/wordcloud`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items: items.map((i) => ({ text: i.text, sentiment: i.sentiment })) }),
      });
      const d = await res.json();
      if (res.ok) { renderWordCloud("analyticsWordCloud", d.word_cloud || []); renderTopTerms(d.word_cloud || []); }
    } catch { renderWordCloud("analyticsWordCloud", []); }
  }
}

// ==================== BULK CSV (FILE + FOLDER PICKER, PREVIEW & EXPORT) ====================
const MAX_CSV_SIZE_BYTES = 5 * 1024 * 1024; // 5 MB
const csvDropzone = document.getElementById("csvDropzone");
const csvFileInput = document.getElementById("csvFileInput");
const csvFolderInput = document.getElementById("csvFolderInput");
const folderFilesBox = document.getElementById("folderFilesBox");
const folderFilesTitle = document.getElementById("folderFilesTitle");
const folderFileList = document.getElementById("folderFileList");
const clearFolderListBtn = document.getElementById("clearFolderListBtn");
const selectedFileBar = document.getElementById("selectedFileBar");
const selectedFileName = document.getElementById("selectedFileName");
const selectedFileSize = document.getElementById("selectedFileSize");
const removeCsvBtn = document.getElementById("removeCsvBtn");
const csvPreviewCard = document.getElementById("csvPreviewCard");
const csvPreviewMeta = document.getElementById("csvPreviewMeta");
const csvColumnWarn = document.getElementById("csvColumnWarn");
const csvColumnSelect = document.getElementById("csvColumnSelect");
const csvPreviewHead = document.getElementById("csvPreviewHead");
const csvPreviewBody = document.getElementById("csvPreviewBody");
const csvProgressWrap = document.getElementById("csvProgressWrap");
const csvProgressBar = document.getElementById("csvProgressBar");
const csvProgressLabel = document.getElementById("csvProgressLabel");
const analyzeCsvBtn = document.getElementById("analyzeCsvBtn");
const csvErrorAlert = document.getElementById("csvErrorAlert");

let currentPreviewData = null;

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function showCsvError(msg) {
  document.getElementById("csvErrorMessage").textContent = msg;
  csvErrorAlert.classList.remove("hidden");
}

function hideCsvError() {
  csvErrorAlert.classList.add("hidden");
  document.getElementById("csvErrorMessage").textContent = "";
}

function clearCsvSelection() {
  selectedCsvFile = null;
  currentPreviewData = null;
  csvFileInput.value = "";
  csvFolderInput.value = "";
  selectedFileBar.classList.add("hidden");
  csvPreviewCard.classList.add("hidden");
  csvProgressWrap.classList.add("hidden");
  csvColumnWarn.classList.add("hidden");
  analyzeCsvBtn.disabled = true;
  hideCsvError();
  document.getElementById("dropzoneTitle").textContent =
    "Drag & drop a CSV file here, or choose from File Explorer";
}

function renderCsvPreviewTable(preview, activeCol) {
  const cols = preview.columns || [];
  csvPreviewHead.innerHTML = "";
  const htr = document.createElement("tr");
  cols.forEach((c) => {
    const th = document.createElement("th");
    th.textContent = c;
    if (c === activeCol) th.classList.add("preview-col-highlight");
    htr.appendChild(th);
  });
  csvPreviewHead.appendChild(htr);

  csvPreviewBody.innerHTML = "";
  (preview.preview_rows || []).forEach((row) => {
    const tr = document.createElement("tr");
    cols.forEach((c) => {
      const td = document.createElement("td");
      td.className = "cell-text";
      const val = String(row[c] ?? "");
      td.textContent = val.length > 90 ? `${val.slice(0, 90)}…` : val;
      if (c === activeCol) td.classList.add("preview-col-highlight");
      tr.appendChild(td);
    });
    csvPreviewBody.appendChild(tr);
  });
}

async function setCsvFile(file) {
  hideCsvError();
  csvPreviewCard.classList.add("hidden");
  document.getElementById("csvResultsWrap").classList.add("hidden");
  analyzeCsvBtn.disabled = true;

  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".csv")) {
    showCsvError(
      `Unsupported file "${file.name}". Please choose a .csv file (if you have an Excel .xlsx file, save it as CSV first).`
    );
    csvFileInput.value = "";
    return;
  }
  if (file.size === 0) {
    showCsvError(`"${file.name}" is empty (0 bytes). Please choose a CSV file with data.`);
    csvFileInput.value = "";
    return;
  }
  if (file.size > MAX_CSV_SIZE_BYTES) {
    showCsvError(
      `"${file.name}" is ${formatBytes(file.size)}, which exceeds the 5 MB upload limit.`
    );
    csvFileInput.value = "";
    return;
  }

  selectedCsvFile = file;
  window._activeCsvFile = file;
  selectedFileName.textContent = file.name;
  selectedFileSize.textContent = formatBytes(file.size);
  selectedFileBar.classList.remove("hidden");
  document.getElementById("dropzoneTitle").textContent = `Ready to preview: ${file.name}`;

  // Fetch server-side CSV validation & first-5-rows preview
  const form = new FormData();
  form.append("file", file);
  try {
    csvPreviewMeta.textContent = "Validating CSV and loading preview...";
    const res = await fetch(`${API_BASE}/api/preview-csv`, { method: "POST", body: form });
    const preview = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(preview.error || "Unable to read this CSV file.");
    }
    currentPreviewData = preview;

    const truncNote = preview.will_truncate
      ? ` • First ${preview.max_rows_limit.toLocaleString()} rows will be analyzed`
      : "";
    csvPreviewMeta.textContent =
      `${preview.total_rows.toLocaleString()} rows • ${preview.columns.length} columns • ` +
      `Encoding: ${preview.encoding} • Delimiter: "${preview.delimiter}"${truncNote}`;

    csvColumnSelect.innerHTML = "";
    preview.columns.forEach((col) => {
      const opt = document.createElement("option");
      opt.value = col;
      opt.textContent = col;
      if (col === preview.suggested_column) opt.selected = true;
      csvColumnSelect.appendChild(opt);
    });

    csvColumnWarn.classList.toggle("hidden", Boolean(preview.column_confident));
    renderCsvPreviewTable(preview, preview.suggested_column);
    csvPreviewCard.classList.remove("hidden");
    analyzeCsvBtn.disabled = false;
    if (typeof window.inspectSelectedCsv === "function") window.inspectSelectedCsv();
  } catch (err) {
    showCsvError(err.message);
    selectedCsvFile = null;
    selectedFileBar.classList.add("hidden");
    csvPreviewCard.classList.add("hidden");
    analyzeCsvBtn.disabled = true;
  }
}

csvColumnSelect.addEventListener("change", () => {
  if (currentPreviewData) {
    renderCsvPreviewTable(currentPreviewData, csvColumnSelect.value);
    csvColumnWarn.classList.add("hidden");
    if (typeof window.inspectSelectedCsv === "function") window.inspectSelectedCsv();
  }
});

// Reset input value on click so selecting the exact same file again triggers change
csvFileInput.addEventListener("click", () => { csvFileInput.value = ""; });
csvFolderInput.addEventListener("click", () => { csvFolderInput.value = ""; });

csvFileInput.addEventListener("change", () => {
  folderFilesBox.classList.add("hidden");
  const file = csvFileInput.files && csvFileInput.files[0];
  if (file) setCsvFile(file);
});

csvFolderInput.addEventListener("change", () => {
  hideCsvError();
  const allFiles = Array.from(csvFolderInput.files || []);
  const csvFiles = allFiles.filter((f) => f.name.toLowerCase().endsWith(".csv"));
  if (!allFiles.length) return;
  if (!csvFiles.length) {
    folderFilesBox.classList.add("hidden");
    showCsvError(
      `No .csv files were found inside the selected folder (${allFiles.length} total files checked). Please pick a folder containing CSV files or export Excel files as .csv.`
    );
    return;
  }

  folderFilesTitle.textContent = `Found ${csvFiles.length} CSV ${csvFiles.length === 1 ? "file" : "files"} in folder (click one to preview):`;
  folderFileList.innerHTML = "";
  csvFiles.forEach((file) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "folder-file-item";
    const pathSpan = document.createElement("span");
    pathSpan.className = "folder-file-path";
    pathSpan.textContent = file.webkitRelativePath || file.name;
    const sizeSpan = document.createElement("span");
    sizeSpan.className = "file-size-tag";
    sizeSpan.textContent = formatBytes(file.size);
    btn.append(pathSpan, sizeSpan);
    btn.addEventListener("click", () => {
      folderFilesBox.classList.add("hidden");
      setCsvFile(file);
    });
    folderFileList.appendChild(btn);
  });
  folderFilesBox.classList.remove("hidden");

  // Auto-preview immediately if there is exactly 1 CSV in the folder!
  if (csvFiles.length === 1) {
    setCsvFile(csvFiles[0]);
  }
});

clearFolderListBtn.addEventListener("click", () => {
  folderFilesBox.classList.add("hidden");
});
removeCsvBtn.addEventListener("click", clearCsvSelection);

csvDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  csvDropzone.classList.add("dragover");
});
csvDropzone.addEventListener("dragleave", (e) => {
  if (!csvDropzone.contains(e.relatedTarget)) {
    csvDropzone.classList.remove("dragover");
  }
});
csvDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  csvDropzone.classList.remove("dragover");
  folderFilesBox.classList.add("hidden");
  const dropped = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (dropped) setCsvFile(dropped);
});

analyzeCsvBtn.addEventListener("click", async () => {
  if (!selectedCsvFile) return;
  hideCsvError();
  analyzeCsvBtn.disabled = true;
  document.getElementById("csvSpinner").classList.remove("hidden");
  document.getElementById("analyzeCsvText").textContent = "Analyzing...";
  csvProgressWrap.classList.remove("hidden");
  csvProgressBar.style.width = "35%";
  csvProgressLabel.textContent = `Uploading "${selectedCsvFile.name}" and running sentiment, emotion & offensive models...`;

  const form = new FormData();
  form.append("file", selectedCsvFile);
  form.append("language", document.getElementById("csvLangSelect").value);
  const selectedCol = csvColumnSelect.value.trim();
  if (selectedCol) form.append("column", selectedCol);

  try {
    const res = await fetch(`${API_BASE}/api/analyze-csv`, { method: "POST", body: form });
    csvProgressBar.style.width = "85%";
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "CSV analysis failed.");
    csvProgressBar.style.width = "100%";
    csvProgressLabel.textContent = `Done! Processed ${data.summary.total_analyzed} rows (skipped ${data.summary.skipped_rows}).`;

    latestCsvData = data;
    window.getLatestCsvResults = () => (latestCsvData && latestCsvData.results) || [];
    const s = data.summary;
    document.getElementById("csvResultsWrap").classList.remove("hidden");
    document.getElementById("csvTotal").textContent = s.total_analyzed.toLocaleString();
    document.getElementById("csvMetaInfo").textContent = `Col: ${data.text_column} • Skipped: ${s.skipped_rows}`;
    document.getElementById("csvPosPct").textContent = `${s.positive_pct}%`;
    document.getElementById("csvPosCount").textContent = `${s.positive} ${s.positive === 1 ? "row" : "rows"}`;
    document.getElementById("csvNeuPct").textContent = `${s.neutral_pct}%`;
    document.getElementById("csvNeuCount").textContent = `${s.neutral} ${s.neutral === 1 ? "row" : "rows"}`;
    document.getElementById("csvNegPct").textContent = `${s.negative_pct}%`;
    document.getElementById("csvNegCount").textContent = `${s.negative} ${s.negative === 1 ? "row" : "rows"}`;
    document.getElementById("csvAvgConf").textContent = `${s.avg_confidence_pct}%`;
    document.getElementById("csvOffCount").textContent = `${s.offensive} offensive (${s.offensive_pct}%)`;
    renderDonut("csvDonut", "csvDonutLegend", { positive: s.positive, neutral: s.neutral, negative: s.negative });
    renderWordCloud("csvWordCloud", data.word_cloud || []);
    renderCsvTable();
    if (typeof window.runSpamCheck === "function" && data.results && data.results.length) {
      window.runSpamCheck(data.results, "csvSpamPanel");
    }
  } catch (err) {
    csvProgressWrap.classList.add("hidden");
    showCsvError(err.message);
  } finally {
    analyzeCsvBtn.disabled = false;
    document.getElementById("csvSpinner").classList.add("hidden");
    document.getElementById("analyzeCsvText").textContent = "Analyze CSV";
  }
});

function renderCsvTable() {
  if (!latestCsvData) return;
  const q = document.getElementById("csvSearchInput").value.trim().toLowerCase();
  const filt = document.getElementById("csvFilterSelect").value;
  const body = document.getElementById("csvTableBody");
  const rows = latestCsvData.results.filter((r) => {
    if (filt === "offensive" && r.offensive_status !== "offensive") return false;
    if (["positive", "neutral", "negative"].includes(filt) && r.sentiment !== filt) return false;
    if (q && !r.text.toLowerCase().includes(q)) return false;
    return true;
  });
  if (!rows.length) { body.innerHTML = '<tr><td colspan="7" style="text-align:center;padding:18px;">No matching rows.</td></tr>'; return; }
  body.innerHTML = "";
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    const tdTxt = document.createElement("td"); tdTxt.className = "cell-text"; tdTxt.textContent = r.text;
    tr.innerHTML = `<td>${r.row}</td>`;
    tr.appendChild(tdTxt);
    tr.insertAdjacentHTML("beforeend", `<td>${SHORT_LANG[r.language] || r.language}</td>
      <td><span class="mini-badge ${r.sentiment}">${r.emoji} ${r.label}</span></td>
      <td>${fmtPct(r.confidence)}</td><td>${r.emotion_emoji || ""} ${r.emotion_label || r.emotion}</td>
      <td><span class="mini-badge ${r.offensive_status}">${r.offensive_status === "offensive" ? "⚠️ Offensive" : "OK"}</span></td>`);
    body.appendChild(tr);
  });
}
document.getElementById("csvSearchInput").addEventListener("input", renderCsvTable);
document.getElementById("csvFilterSelect").addEventListener("change", renderCsvTable);
document.getElementById("exportCsvBtn").addEventListener("click", () => {
  if (!latestCsvData) return;
  const origCols = latestCsvData.original_columns || [];
  const addedCols = ["predicted_sentiment", "confidence_score", "language", "emotion", "emotion_confidence_pct", "offensive_status"];
  const header = [...origCols, ...addedCols];
  const rows = latestCsvData.results.map((r) => {
    const orig = r.original_row || {};
    return [
      ...origCols.map((c) => orig[c] ?? ""),
      r.predicted_sentiment || r.label,
      r.confidence_score ?? Number((r.confidence * 100).toFixed(1)),
      r.language,
      r.emotion,
      (Number(r.emotion_confidence || 0) * 100).toFixed(1),
      r.offensive_status,
    ];
  });
  downloadCsv(`sentiment_analyzer_results_${latestCsvData.filename || "batch.csv"}`, header, rows);
});

// ==================== MULTI-FORMAT UPLOAD (CSV / TXT / PDF / DOCX) & FOLDER MODE ====================
const ALLOWED_MULTI_EXTS = new Set([".csv", ".txt", ".pdf", ".docx"]);
const MAX_MULTI_FILES = 20;
const MAX_MULTI_FILE_BYTES = 10 * 1024 * 1024;  // 10 MB per file
const MAX_MULTI_BATCH_BYTES = 25 * 1024 * 1024; // 25 MB total batch

const uploadModeTabs = document.getElementById("uploadModeTabs");
const multiDropzone = document.getElementById("multiDropzone");
const multiFileInput = document.getElementById("multiFileInput");
const multiFolderInput = document.getElementById("multiFolderInput");
const folderUnsupportedBanner = document.getElementById("folderUnsupportedBanner");
const fallbackToFilesBtn = document.getElementById("fallbackToFilesBtn");

const multiQueueSection = document.getElementById("multiQueueSection");
const multiQueueSummary = document.getElementById("multiQueueSummary");
const multiQueueSize = document.getElementById("multiQueueSize");
const multiQueueList = document.getElementById("multiQueueList");
const multiClientSkippedBox = document.getElementById("multiClientSkippedBox");
const multiClientSkippedTitle = document.getElementById("multiClientSkippedTitle");
const multiClientSkippedList = document.getElementById("multiClientSkippedList");
const previewMultiBtn = document.getElementById("previewMultiBtn");
const clearMultiQueueBtn = document.getElementById("clearMultiQueueBtn");
const multiPreviewCard = document.getElementById("multiPreviewCard");
const multiPreviewMeta = document.getElementById("multiPreviewMeta");
const multiPreviewList = document.getElementById("multiPreviewList");
const multiLangSelect = document.getElementById("multiLangSelect");
const analyzeMultiBtn = document.getElementById("analyzeMultiBtn");
const multiProgressWrap = document.getElementById("multiProgressWrap");
const multiProgressBar = document.getElementById("multiProgressBar");
const multiProgressLabel = document.getElementById("multiProgressLabel");
const multiErrorAlert = document.getElementById("multiErrorAlert");
const multiErrorMessage = document.getElementById("multiErrorMessage");
const multiSuccessAlert = document.getElementById("multiSuccessAlert");
const multiSuccessMessage = document.getElementById("multiSuccessMessage");
const multiResultsWrap = document.getElementById("multiResultsWrap");

let currentUploadMode = "csv";
let multiQueuedFiles = [];   // Array<{ id, file, displayName, ext, relativePath }>
let multiSkippedClient = []; // Array<{ name, reason }>
let multiColumnMap = {};     // { file_key: chosen_col }
let latestMultiData = null;

function getFileExt(name) {
  const idx = (name || "").lastIndexOf(".");
  return idx >= 0 ? name.slice(idx).toLowerCase() : "";
}

function getFormatBadgeClass(extOrType) {
  const clean = String(extOrType || "").replace(".", "").toLowerCase();
  if (clean === "txt") return "fmt-txt";
  if (clean === "pdf") return "fmt-pdf";
  if (clean === "docx") return "fmt-docx";
  return "fmt-csv";
}

function showMultiError(msg) {
  multiErrorMessage.textContent = msg;
  multiErrorAlert.classList.remove("hidden");
  multiSuccessAlert.classList.add("hidden");
}
function showMultiSuccess(msg) {
  multiSuccessMessage.textContent = msg;
  multiSuccessAlert.classList.remove("hidden");
  multiErrorAlert.classList.add("hidden");
}
function hideMultiAlerts() {
  multiErrorAlert.classList.add("hidden");
  multiSuccessAlert.classList.add("hidden");
}

function switchUploadMode(mode) {
  currentUploadMode = mode;
  uploadModeTabs.querySelectorAll(".upload-mode-tab").forEach((tab) => {
    const active = tab.getAttribute("data-upload-mode") === mode;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.getElementById("mode-pane-csv").classList.toggle("active", mode === "csv");
  document.getElementById("mode-pane-files").classList.toggle("active", mode === "files");
  document.getElementById("mode-pane-folder").classList.toggle("active", mode === "folder");

  if (mode === "csv") {
    multiQueueSection.classList.add("hidden");
    multiResultsWrap.classList.add("hidden");
    if (latestCsvData && latestCsvData.original_columns) {
      document.getElementById("csvResultsWrap").classList.remove("hidden");
    }
  } else {
    document.getElementById("csvResultsWrap").classList.add("hidden");
    if (multiQueuedFiles.length || multiSkippedClient.length) {
      multiQueueSection.classList.remove("hidden");
    }
    if (latestMultiData) {
      multiResultsWrap.classList.remove("hidden");
    }
  }
}

uploadModeTabs.addEventListener("click", (e) => {
  const tab = e.target.closest("[data-upload-mode]");
  if (tab) switchUploadMode(tab.getAttribute("data-upload-mode"));
});
fallbackToFilesBtn.addEventListener("click", () => switchUploadMode("files"));

// Check browser support for folder upload (`webkitdirectory`)
(function checkFolderSupport() {
  const testInput = document.createElement("input");
  const supported = "webkitdirectory" in testInput;
  if (!supported) {
    folderUnsupportedBanner.classList.remove("hidden");
  }
})();

function renderMultiQueue() {
  const hasContent = multiQueuedFiles.length > 0 || multiSkippedClient.length > 0;
  multiQueueSection.classList.toggle("hidden", !hasContent || currentUploadMode === "csv");

  const totalBytes = multiQueuedFiles.reduce((acc, item) => acc + (item.file.size || 0), 0);
  multiQueueSummary.textContent = `${multiQueuedFiles.length} supported ${multiQueuedFiles.length === 1 ? "file" : "files"} queued`;
  multiQueueSize.textContent = `Total: ${formatBytes(totalBytes)} / 25 MB`;

  previewMultiBtn.disabled = multiQueuedFiles.length === 0;
  analyzeMultiBtn.disabled = multiQueuedFiles.length === 0;

  multiQueueList.innerHTML = "";
  multiQueuedFiles.forEach((item) => {
    const row = document.createElement("div");
    row.className = "queue-item";

    const left = document.createElement("div");
    left.className = "queue-item-left";

    const badge = document.createElement("span");
    badge.className = `format-badge ${getFormatBadgeClass(item.ext)}`;
    badge.textContent = item.ext.replace(".", "").toUpperCase();

    const nameSpan = document.createElement("span");
    nameSpan.className = "queue-item-name";
    nameSpan.title = item.relativePath || item.file.name;
    nameSpan.textContent = item.relativePath || item.file.name;

    const sizeSpan = document.createElement("span");
    sizeSpan.className = "file-size-tag";
    sizeSpan.textContent = formatBytes(item.file.size);

    left.append(badge, nameSpan, sizeSpan);

    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "queue-remove-btn";
    rm.textContent = "✕";
    rm.title = `Remove ${item.file.name}`;
    rm.setAttribute("aria-label", `Remove ${item.file.name}`);
    rm.addEventListener("click", () => {
      multiQueuedFiles = multiQueuedFiles.filter((x) => x.id !== item.id);
      multiPreviewCard.classList.add("hidden");
      hideMultiAlerts();
      renderMultiQueue();
    });

    row.append(left, rm);
    multiQueueList.appendChild(row);
  });

  if (multiSkippedClient.length > 0) {
    multiClientSkippedTitle.textContent = `Skipped ${multiSkippedClient.length} unsupported/invalid ${multiSkippedClient.length === 1 ? "file" : "files"}:`;
    multiClientSkippedList.innerHTML = "";
    multiSkippedClient.forEach((s) => {
      const div = document.createElement("div");
      div.className = "skipped-file-row";
      const left = document.createElement("strong");
      left.textContent = s.name;
      const right = document.createElement("span");
      right.textContent = s.reason;
      div.append(left, right);
      multiClientSkippedList.appendChild(div);
    });
    multiClientSkippedBox.classList.remove("hidden");
  } else {
    multiClientSkippedBox.classList.add("hidden");
  }
}

function addFilesToMultiQueue(fileList, replaceQueue = false) {
  hideMultiAlerts();
  multiPreviewCard.classList.add("hidden");
  if (replaceQueue) {
    multiQueuedFiles = [];
    multiSkippedClient = [];
    multiColumnMap = {};
  }

  const incoming = Array.from(fileList || []);
  if (!incoming.length) return;

  let currentTotalBytes = multiQueuedFiles.reduce((acc, x) => acc + (x.file.size || 0), 0);
  const existingKeys = new Set(multiQueuedFiles.map((x) => `${x.relativePath || x.file.name}::${x.file.size}`));

  incoming.forEach((file) => {
    const rel = file.webkitRelativePath || file.name;
    const ext = getFileExt(file.name);
    if (!ALLOWED_MULTI_EXTS.has(ext)) {
      multiSkippedClient.push({ name: rel, reason: `Unsupported format (${ext || "no extension"})` });
      return;
    }
    if (file.size === 0) {
      multiSkippedClient.push({ name: rel, reason: "Empty file (0 bytes)" });
      return;
    }
    if (file.size > MAX_MULTI_FILE_BYTES) {
      multiSkippedClient.push({ name: rel, reason: `Exceeds 10 MB per-file limit (${formatBytes(file.size)})` });
      return;
    }
    const dedupKey = `${rel}::${file.size}`;
    if (existingKeys.has(dedupKey)) return;
    if (multiQueuedFiles.length >= MAX_MULTI_FILES) {
      multiSkippedClient.push({ name: rel, reason: `Max ${MAX_MULTI_FILES} files per batch reached` });
      return;
    }
    if (currentTotalBytes + file.size > MAX_MULTI_BATCH_BYTES) {
      multiSkippedClient.push({ name: rel, reason: "Total batch limit (25 MB) exceeded" });
      return;
    }

    existingKeys.add(dedupKey);
    currentTotalBytes += file.size;
    multiQueuedFiles.push({
      id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      file,
      ext,
      relativePath: rel,
    });
  });

  renderMultiQueue();
  if (multiQueuedFiles.length === 0 && multiSkippedClient.length > 0) {
    showMultiError("No supported CSV, TXT, PDF, or DOCX files were found in your selection.");
  }
}

multiFileInput.addEventListener("click", () => { multiFileInput.value = ""; });
multiFolderInput.addEventListener("click", () => { multiFolderInput.value = ""; });
multiFileInput.addEventListener("change", () => addFilesToMultiQueue(multiFileInput.files, false));
multiFolderInput.addEventListener("change", () => {
  addFilesToMultiQueue(multiFolderInput.files, true);
  if (multiQueuedFiles.length > 0) {
    showMultiSuccess(
      `Found ${multiQueuedFiles.length} supported ${multiQueuedFiles.length === 1 ? "file" : "files"} in folder` +
      (multiSkippedClient.length ? ` (${multiSkippedClient.length} unsupported skipped).` : ".") +
      " Review the list, preview text, or click Analyze Selected Files."
    );
  }
});

multiDropzone.addEventListener("dragover", (e) => { e.preventDefault(); multiDropzone.classList.add("dragover"); });
multiDropzone.addEventListener("dragleave", (e) => {
  if (!multiDropzone.contains(e.relatedTarget)) multiDropzone.classList.remove("dragover");
});
multiDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  multiDropzone.classList.remove("dragover");
  if (e.dataTransfer && e.dataTransfer.files) {
    addFilesToMultiQueue(e.dataTransfer.files, false);
  }
});

clearMultiQueueBtn.addEventListener("click", () => {
  multiQueuedFiles = [];
  multiSkippedClient = [];
  multiColumnMap = {};
  latestMultiData = null;
  multiFileInput.value = "";
  multiFolderInput.value = "";
  multiPreviewCard.classList.add("hidden");
  multiProgressWrap.classList.add("hidden");
  multiResultsWrap.classList.add("hidden");
  hideMultiAlerts();
  renderMultiQueue();
});

previewMultiBtn.addEventListener("click", async () => {
  if (!multiQueuedFiles.length) return;
  hideMultiAlerts();
  previewMultiBtn.disabled = true;
  previewMultiBtn.textContent = "⏳ Extracting preview...";

  const form = new FormData();
  multiQueuedFiles.forEach((item) => form.append("files", item.file, item.file.name));

  try {
    const res = await fetch(`${API_BASE}/api/preview-files`, { method: "POST", body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      if (data.skipped_files && data.skipped_files.length) {
        renderMultiPreviewErrors(data.skipped_files);
      }
      throw new Error(data.error || "Could not preview uploaded files.");
    }

    const truncNote = data.will_truncate ? ` • First ${data.max_segments_limit.toLocaleString()} segments will be analyzed` : "";
    multiPreviewMeta.textContent =
      `${data.valid_files} readable ${data.valid_files === 1 ? "file" : "files"} • ` +
      `${data.total_segments.toLocaleString()} total text segments/rows` +
      (data.skipped_files.length ? ` • ${data.skipped_files.length} unreadable skipped` : "") +
      truncNote;

    multiPreviewList.innerHTML = "";
    (data.files || []).forEach((f) => {
      const card = document.createElement("div");
      card.className = "multi-preview-item";

      const top = document.createElement("div");
      top.className = "multi-preview-top";
      const titleWrap = document.createElement("div");
      titleWrap.className = "multi-preview-title";
      const badge = document.createElement("span");
      badge.className = `format-badge ${getFormatBadgeClass(f.file_type)}`;
      badge.textContent = f.file_type.toUpperCase();
      const nameEl = document.createElement("span");
      nameEl.textContent = f.filename;
      titleWrap.append(badge, nameEl);

      const meta = document.createElement("span");
      meta.className = "file-size-tag";
      const extraMeta = f.page_count ? ` • ${f.page_count} pg` : "";
      meta.textContent = `${f.total_segments} seg${extraMeta}`;
      top.append(titleWrap, meta);
      card.appendChild(top);

      if (f.file_type === "csv" && Array.isArray(f.columns)) {
        const lbl = document.createElement("label");
        lbl.className = "field-inline";
        const span = document.createElement("span");
        span.textContent = f.column_confident ? "CSV Text Column" : "Select CSV Text Column (uncertain)";
        const sel = document.createElement("select");
        sel.className = "select-input";
        f.columns.forEach((col) => {
          const opt = document.createElement("option");
          opt.value = col;
          opt.textContent = col;
          const chosen = multiColumnMap[f.file_key] || f.suggested_column;
          if (col === chosen) opt.selected = true;
          sel.appendChild(opt);
        });
        multiColumnMap[f.file_key] = sel.value;
        sel.addEventListener("change", () => { multiColumnMap[f.file_key] = sel.value; });
        lbl.append(span, sel);
        card.appendChild(lbl);
      }

      const ul = document.createElement("ul");
      ul.className = "multi-snippet-list";
      (f.preview_snippets || []).slice(0, 3).forEach((sn) => {
        const li = document.createElement("li");
        li.textContent = sn.length > 130 ? `${sn.slice(0, 130)}…` : sn;
        ul.appendChild(li);
      });
      card.appendChild(ul);
      multiPreviewList.appendChild(card);
    });

    if (data.skipped_files && data.skipped_files.length) {
      data.skipped_files.forEach((sf) => {
        const card = document.createElement("div");
        card.className = "multi-preview-item";
        const strong = document.createElement("strong");
        strong.style.color = "var(--negative)";
        strong.textContent = `Skipped: ${sf.filename}`;
        const p = document.createElement("span");
        p.style.fontSize = "0.79rem";
        p.style.color = "var(--text-secondary)";
        p.textContent = sf.reason;
        card.append(strong, p);
        multiPreviewList.appendChild(card);
      });
    }

    multiPreviewCard.classList.remove("hidden");
  } catch (err) {
    showMultiError(err.message);
  } finally {
    previewMultiBtn.disabled = multiQueuedFiles.length === 0;
    previewMultiBtn.textContent = "👁️ Preview Extracted Text";
  }
});

function renderMultiPreviewErrors(skippedArr) {
  multiPreviewList.innerHTML = "";
  skippedArr.forEach((sf) => {
    const card = document.createElement("div");
    card.className = "multi-preview-item";
    const strong = document.createElement("strong");
    strong.style.color = "var(--negative)";
    strong.textContent = `Skipped: ${sf.filename}`;
    const p = document.createElement("span");
    p.style.fontSize = "0.79rem";
    p.textContent = sf.reason;
    card.append(strong, p);
    multiPreviewList.appendChild(card);
  });
  multiPreviewMeta.textContent = `${skippedArr.length} unreadable file(s) reported below.`;
  multiPreviewCard.classList.remove("hidden");
}

analyzeMultiBtn.addEventListener("click", async () => {
  if (!multiQueuedFiles.length) return;
  hideMultiAlerts();
  analyzeMultiBtn.disabled = true;
  document.getElementById("multiSpinner").classList.remove("hidden");
  document.getElementById("analyzeMultiText").textContent = "Analyzing...";
  multiProgressWrap.classList.remove("hidden");
  multiProgressBar.style.width = "30%";
  multiProgressLabel.textContent = `Extracting text from ${multiQueuedFiles.length} file(s) and running ML models...`;

  const form = new FormData();
  multiQueuedFiles.forEach((item) => form.append("files", item.file, item.file.name));
  form.append("language", multiLangSelect.value);
  if (Object.keys(multiColumnMap).length > 0) {
    form.append("column_map", JSON.stringify(multiColumnMap));
  }

  try {
    const res = await fetch(`${API_BASE}/api/analyze-files`, { method: "POST", body: form });
    multiProgressBar.style.width = "85%";
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      if (data.skipped_files && data.skipped_files.length) {
        renderMultiPreviewErrors(data.skipped_files);
      }
      throw new Error(data.error || "Multi-file analysis failed.");
    }
    multiProgressBar.style.width = "100%";
    const s = data.summary;
    multiProgressLabel.textContent = `Done! Analyzed ${s.total_analyzed} segments across ${s.files_analyzed} file(s).`;
    showMultiSuccess(
      `Successfully analyzed ${s.total_analyzed.toLocaleString()} segments across ${s.files_analyzed} ` +
      `${s.files_analyzed === 1 ? "file" : "files"}` +
      (s.files_skipped ? ` (${s.files_skipped} skipped).` : ".")
    );

    latestMultiData = data;
    latestCsvData = data;
    window.getLatestCsvResults = () => (latestCsvData && latestCsvData.results) || []; // Makes Analytics Dashboard "Latest File Batch" work automatically

    // Server skipped warning banner
    const srvSkipBox = document.getElementById("multiServerSkippedBox");
    const srvSkipContent = document.getElementById("multiServerSkippedContent");
    if (data.skipped_files && data.skipped_files.length) {
      srvSkipContent.innerHTML = "";
      const head = document.createElement("strong");
      head.textContent = `${data.skipped_files.length} file(s) could not be analyzed:`;
      srvSkipContent.appendChild(head);
      const ul = document.createElement("ul");
      ul.style.margin = "4px 0 0";
      ul.style.paddingLeft = "18px";
      data.skipped_files.forEach((sf) => {
        const li = document.createElement("li");
        li.textContent = `${sf.filename}: ${sf.reason}`;
        ul.appendChild(li);
      });
      srvSkipContent.appendChild(ul);
      srvSkipBox.classList.remove("hidden");
    } else {
      srvSkipBox.classList.add("hidden");
    }

    document.getElementById("multiTotal").textContent = s.total_analyzed.toLocaleString();
    document.getElementById("multiMetaInfo").textContent = `${s.files_analyzed} ${s.files_analyzed === 1 ? "file" : "files"} • Skipped: ${s.skipped_rows}`;
    document.getElementById("multiPosPct").textContent = `${s.positive_pct}%`;
    document.getElementById("multiPosCount").textContent = `${s.positive} ${s.positive === 1 ? "item" : "items"}`;
    document.getElementById("multiNeuPct").textContent = `${s.neutral_pct}%`;
    document.getElementById("multiNeuCount").textContent = `${s.neutral} ${s.neutral === 1 ? "item" : "items"}`;
    document.getElementById("multiNegPct").textContent = `${s.negative_pct}%`;
    document.getElementById("multiNegCount").textContent = `${s.negative} ${s.negative === 1 ? "item" : "items"}`;
    document.getElementById("multiAvgConf").textContent = `${s.avg_confidence_pct}%`;
    document.getElementById("multiOffCount").textContent = `${s.offensive} offensive (${s.offensive_pct}%)`;

    // Per-file summary cards
    const perGrid = document.getElementById("multiPerFileGrid");
    perGrid.innerHTML = "";
    (data.per_file_summary || []).forEach((pf) => {
      const card = document.createElement("div");
      card.className = "per-file-card";
      const top = document.createElement("div");
      top.style.display = "flex";
      top.style.alignItems = "center";
      top.style.justifyContent = "space-between";
      top.style.gap = "6px";
      const badge = document.createElement("span");
      badge.className = `format-badge ${getFormatBadgeClass(pf.file_type)}`;
      badge.textContent = pf.file_type.toUpperCase();
      const conf = document.createElement("span");
      conf.className = "file-size-tag";
      conf.textContent = `${pf.avg_confidence_pct}% avg`;
      top.append(badge, conf);

      const nm = document.createElement("div");
      nm.className = "per-file-name";
      nm.textContent = pf.filename;

      const stats = document.createElement("div");
      stats.className = "per-file-stats";
      stats.textContent = `${pf.total_analyzed} seg • 😊 ${pf.positive} • 😐 ${pf.neutral} • 😞 ${pf.negative}` +
        (pf.offensive ? ` • ⚠️ ${pf.offensive}` : "");
      card.append(top, nm, stats);
      perGrid.appendChild(card);
    });

    // Populate source filename filter dropdown
    const srcSel = document.getElementById("multiSourceFilter");
    srcSel.innerHTML = '<option value="all">All Source Files</option>';
    (data.per_file_summary || []).forEach((pf) => {
      const opt = document.createElement("option");
      opt.value = pf.filename;
      opt.textContent = pf.filename;
      srcSel.appendChild(opt);
    });

    renderDonut("multiDonut", "multiDonutLegend", { positive: s.positive, neutral: s.neutral, negative: s.negative });
    renderWordCloud("multiWordCloud", data.word_cloud || []);
    renderMultiTable();
    multiResultsWrap.classList.remove("hidden");
  } catch (err) {
    multiProgressWrap.classList.add("hidden");
    showMultiError(err.message);
  } finally {
    analyzeMultiBtn.disabled = multiQueuedFiles.length === 0;
    document.getElementById("multiSpinner").classList.add("hidden");
    document.getElementById("analyzeMultiText").textContent = "Analyze Selected Files";
  }
});

function renderMultiTable() {
  if (!latestMultiData) return;
  const q = document.getElementById("multiSearchInput").value.trim().toLowerCase();
  const srcFilt = document.getElementById("multiSourceFilter").value;
  const sentFilt = document.getElementById("multiSentFilter").value;
  const body = document.getElementById("multiTableBody");

  const rows = latestMultiData.results.filter((r) => {
    if (srcFilt !== "all" && r.source_filename !== srcFilt) return false;
    if (sentFilt === "offensive" && r.offensive_status !== "offensive") return false;
    if (["positive", "neutral", "negative"].includes(sentFilt) && r.sentiment !== sentFilt) return false;
    if (q && !r.text.toLowerCase().includes(q) && !String(r.source_filename || "").toLowerCase().includes(q)) return false;
    return true;
  });

  if (!rows.length) {
    body.innerHTML = '<tr><td colspan="9" style="text-align:center;padding:18px;">No matching segments.</td></tr>';
    return;
  }
  body.innerHTML = "";
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    const tdIdx = document.createElement("td"); tdIdx.textContent = r.row;
    const tdSrc = document.createElement("td"); tdSrc.style.fontWeight = "600"; tdSrc.style.wordBreak = "break-word"; tdSrc.textContent = r.source_filename;
    const tdType = document.createElement("td");
    tdType.innerHTML = `<span class="format-badge ${getFormatBadgeClass(r.file_type)}">${String(r.file_type || "").toUpperCase()}</span>`;
    const tdTxt = document.createElement("td"); tdTxt.className = "cell-text"; tdTxt.textContent = r.text;
    tr.append(tdIdx, tdSrc, tdType, tdTxt);
    tr.insertAdjacentHTML("beforeend", `<td>${SHORT_LANG[r.language] || r.language}</td>
      <td><span class="mini-badge ${r.sentiment}">${r.emoji} ${r.label}</span></td>
      <td>${fmtPct(r.confidence)}</td><td>${r.emotion_emoji || ""} ${r.emotion_label || r.emotion}</td>
      <td><span class="mini-badge ${r.offensive_status}">${r.offensive_status === "offensive" ? "⚠️ Offensive" : "OK"}</span></td>`);
    body.appendChild(tr);
  });
}

document.getElementById("multiSearchInput").addEventListener("input", renderMultiTable);
document.getElementById("multiSourceFilter").addEventListener("change", renderMultiTable);
document.getElementById("multiSentFilter").addEventListener("change", renderMultiTable);
document.getElementById("exportMultiBtn").addEventListener("click", () => {
  if (!latestMultiData) return;
  const header = [
    "source_filename",
    "file_type",
    "segment_index",
    "text",
    "language",
    "predicted_sentiment",
    "confidence_score",
    "emotion",
    "emotion_confidence_pct",
    "offensive_status",
  ];
  const rows = latestMultiData.results.map((r) => [
    r.source_filename,
    r.file_type,
    r.segment_index,
    r.text,
    r.language,
    r.predicted_sentiment || r.label,
    r.confidence_score ?? Number((r.confidence * 100).toFixed(1)),
    r.emotion,
    (Number(r.emotion_confidence || 0) * 100).toFixed(1),
    r.offensive_status,
  ]);
  downloadCsv("combined_multiformat_sentiment_results.csv", header, rows);
});

// ==================== FULL HISTORY ====================
function renderFullHistory() {
  const q = document.getElementById("historySearchInput").value.trim().toLowerCase();
  const sFilt = document.getElementById("historySentFilter").value;
  const lFilt = document.getElementById("historyLangFilter").value;
  const list = document.getElementById("fullHistoryList");
  const items = loadHistory().filter((it) => {
    if (sFilt === "offensive" && it.offensive_status !== "offensive") return false;
    if (["positive", "neutral", "negative"].includes(sFilt) && it.sentiment !== sFilt) return false;
    if (lFilt !== "all" && it.language !== lFilt) return false;
    if (q && !it.text.toLowerCase().includes(q)) return false;
    return true;
  });
  if (!items.length) { list.innerHTML = '<p class="empty-state" style="padding:14px;">No matching history entries found.</p>'; return; }
  list.innerHTML = "";
  items.forEach((it) => {
    const row = document.createElement("div"); row.className = "history-full-row";
    const main = document.createElement("div"); main.className = "history-full-main";
    main.innerHTML = `<div class="history-full-badges">
      <span class="mini-badge ${it.sentiment}">${it.emoji} ${it.label} (${fmtPct(it.confidence)})</span>
      <span class="lang-detected-pill">${SHORT_LANG[it.language] || "EN"}</span>
      ${it.emotion ? `<span class="emotion-pill">${it.emotion_emoji || ""} ${it.emotion_label || it.emotion}</span>` : ""}
      ${it.offensive_status === "offensive" ? '<span class="mini-badge offensive">⚠️ Offensive</span>' : ""}
    </div>`;
    const p = document.createElement("p"); p.className = "history-full-text"; p.textContent = it.text;
    const meta = document.createElement("div"); meta.className = "history-full-meta"; meta.textContent = fmtTime(it.timestamp);
    main.append(p, meta);
    main.addEventListener("click", () => { textInput.value = it.text; updateWordCount(textInput, wordCountEl, true); renderResult(it); switchTab("analyze"); });
    const del = document.createElement("button"); del.type = "button"; del.className = "text-btn"; del.textContent = "✕"; del.title = "Remove entry";
    del.addEventListener("click", () => {
      saveHistory(loadHistory().filter((x) => x.id !== it.id && !(x.timestamp === it.timestamp && x.text === it.text)));
      renderQuickHistory(); renderFullHistory();
    });
    row.append(main, del);
    list.appendChild(row);
  });
}
document.getElementById("historySearchInput").addEventListener("input", renderFullHistory);
document.getElementById("historySentFilter").addEventListener("change", renderFullHistory);
document.getElementById("historyLangFilter").addEventListener("change", renderFullHistory);
document.getElementById("clearAllHistoryBtn").addEventListener("click", () => { saveHistory([]); renderQuickHistory(); renderFullHistory(); });
document.getElementById("exportHistoryBtn").addEventListener("click", () => {
  const items = loadHistory(); if (!items.length) return;
  downloadCsv("sentiment_history.csv", ["timestamp", "text", "language", "sentiment", "confidence_pct", "emotion", "offensive_status"],
    items.map((r) => [r.timestamp || "", r.text, r.language, r.sentiment, (Number(r.confidence || 0) * 100).toFixed(1), r.emotion || "", r.offensive_status || ""]));
});

// ==================== MODEL EVALUATION ====================
function renderConfusionMatrix(wrapId, cmObj) {
  const wrap = document.getElementById(wrapId);
  if (!cmObj || !cmObj.matrix || !cmObj.labels) { wrap.innerHTML = '<p class="empty-state">No matrix available.</p>'; return; }
  let html = '<table class="matrix-table"><thead><tr><th>Actual \\ Pred</th>';
  cmObj.labels.forEach((l) => { html += `<th>${l.slice(0, 4)}</th>`; });
  html += "</tr></thead><tbody>";
  cmObj.matrix.forEach((row, rIdx) => {
    const sum = row.reduce((a, b) => a + b, 0) || 1;
    html += `<tr><th class="matrix-row-label">${cmObj.labels[rIdx]}</th>`;
    row.forEach((val, cIdx) => {
      const ratio = val / sum;
      const bg = rIdx === cIdx ? `rgba(16,185,129,${(0.12 + ratio * 0.65).toFixed(2)})` : val > 0 ? `rgba(239,68,68,${(0.08 + ratio * 0.55).toFixed(2)})` : "var(--surface-muted)";
      html += `<td style="background:${bg}">${val}<span class="matrix-cell-sub">${(ratio * 100).toFixed(0)}%</span></td>`;
    });
    html += "</tr>";
  });
  wrap.innerHTML = `${html}</tbody></table>`;
}

function renderEvaluation(m) {
  if (!m) return;
  document.getElementById("evalAcc").textContent = fmtPct(m.accuracy);
  document.getElementById("evalTestMeta").textContent = `${m.test_size || 0} unseen rows • ${m.dataset_size || 0} train`;
  document.getElementById("evalPrec").textContent = fmtPct(m.precision_macro);
  document.getElementById("evalRec").textContent = fmtPct(m.recall_macro);
  document.getElementById("evalF1").textContent = fmtPct(m.f1_macro);
  if (m.negative_class_test) document.getElementById("evalNegF1").textContent = `Negative F1: ${fmtPct(m.negative_class_test.f1)}`;
  const emo = m.emotion_test_metrics;
  if (emo) {
    document.getElementById("evalEmoAcc").textContent = fmtPct(emo.accuracy);
    document.getElementById("evalEmoF1").textContent = `Macro F1: ${fmtPct(emo.f1_macro)}`;
    document.getElementById("evalEmoBoxAcc").textContent = fmtPct(emo.accuracy);
    document.getElementById("evalEmoDetail").textContent = `F1: ${fmtPct(emo.f1_macro)} • n=${m.emotion_test_size || 90}`;
    renderConfusionMatrix("emotionMatrixWrap", emo.confusion_matrix);
  }
  const off = m.offensive_test_metrics;
  if (off) {
    document.getElementById("evalOffAcc").textContent = fmtPct(off.accuracy);
    document.getElementById("evalOffDetail").textContent = `Prec: ${fmtPct(off.offensive_precision)} • F1: ${fmtPct(off.offensive_f1)}`;
  }
  renderConfusionMatrix("sentimentMatrixWrap", m.confusion_matrix);
  const pl = m.per_language_test || {};
  renderDistBars("evalLangBars", [
    { label: `English (n=${pl.english?.samples || 0})`, value: (pl.english?.accuracy || 0) * 100, display: `${fmtPct(pl.english?.accuracy)} (F1: ${fmtPct(pl.english?.f1_macro)})`, fillClass: "fill-english" },
    { label: `हिंदी Hindi (n=${pl.hindi?.samples || 0})`, value: (pl.hindi?.accuracy || 0) * 100, display: `${fmtPct(pl.hindi?.accuracy)} (F1: ${fmtPct(pl.hindi?.f1_macro)})`, fillClass: "fill-hindi" },
    { label: `Hinglish (n=${pl.hinglish?.samples || 0})`, value: (pl.hinglish?.accuracy || 0) * 100, display: `${fmtPct(pl.hinglish?.accuracy)} (F1: ${fmtPct(pl.hinglish?.f1_macro)})`, fillClass: "fill-hinglish" },
  ], 100);
  const base = m.comparison && m.comparison.baseline_old_model;
  const banner = document.getElementById("improvementBanner");
  if (base && base.multilingual_test_overall) {
    const oldAcc = base.multilingual_test_overall.accuracy;
    banner.textContent = `vs Old English-Only Model: ${fmtPct(oldAcc)} → ${fmtPct(m.accuracy)} (+${((m.accuracy - oldAcc) * 100).toFixed(1)} pts)`;
    banner.classList.remove("hidden");
  }
  const cands = (m.comparison && m.comparison.candidates) || [];
  document.getElementById("comparisonTableBody").innerHTML = cands.map((c) => `
    <tr class="${c.id === m.selected_model_id ? "winner-row" : ""}">
      <td>${c.id === m.selected_model_id ? "✅ " : ""}${c.name}</td>
      <td>${fmtPct(c.cv_accuracy_mean)}</td><td>${fmtPct(c.cv_f1_macro)}</td><td>${fmtPct(c.val_f1_macro)}</td>
    </tr>`).join("");
}

// ==================== PDF REPORT EXPORT LISTENERS ====================
const pdfAnBtn = document.getElementById("exportAnalyticsPdfBtn");
if (pdfAnBtn) {
  pdfAnBtn.addEventListener("click", () => {
    const items = analyticsSource === "csv" && latestCsvData ? latestCsvData.results : loadHistory();
    downloadPdfReport(items, "Sentiment Analyzer — Analytics Report", analyticsSource === "csv" ? "Latest File Batch" : "Session History", pdfAnBtn);
  });
}
const pdfHiBtn = document.getElementById("exportHistoryPdfBtn");
if (pdfHiBtn) {
  pdfHiBtn.addEventListener("click", () => {
    downloadPdfReport(loadHistory(), "Sentiment Analyzer — Analysis History Report", "Browser Session History", pdfHiBtn);
  });
}
const pdfCsvBtn = document.getElementById("exportCsvPdfBtn");
if (pdfCsvBtn) {
  pdfCsvBtn.addEventListener("click", () => {
    if (latestCsvData && latestCsvData.results) {
      downloadPdfReport(latestCsvData.results, "Sentiment Analyzer — CSV Analysis Report", latestCsvData.filename || "CSV Batch", pdfCsvBtn);
    }
  });
}
const pdfMultiBtn = document.getElementById("exportMultiPdfBtn");
if (pdfMultiBtn) {
  pdfMultiBtn.addEventListener("click", () => {
    if (latestMultiData && latestMultiData.results) {
      downloadPdfReport(latestMultiData.results, "Sentiment Analyzer — Multi-Format Batch Report", "Multiple Files / Folder", pdfMultiBtn);
    }
  });
}

window.getHistoryItems = () => loadHistory();
window.getLatestCsvResults = () => (latestCsvData && latestCsvData.results) || [];
window.getAnalyticsItems = () => (analyticsSource === "csv" && latestCsvData ? latestCsvData.results : loadHistory());

// ==================== INIT ====================
updateWordCount(textInput, wordCountEl, true);
updateWordCount(voiceTranscript, voiceWordCount, false);
document.getElementById("historyCountBadge").textContent = String(loadHistory().length);
renderQuickHistory();
renderDashboard();
syncVoiceSupportUI();
fetchModelHealth();

const initialHash = window.location.hash.replace("#", "");
if (VALID_TABS.has(initialHash)) switchTab(initialHash, false);
