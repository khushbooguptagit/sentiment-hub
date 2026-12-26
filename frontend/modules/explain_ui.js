// explain_ui.js — Sarcasm Detection, Unsupported Language Warning, LIME XAI, Inline Feedback, and Calibration Curve
(function () {
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  let lastAnalyzedResult = null;
  let lastVoiceResult = null;

  function renderUnsupportedLangWarning(data) {
    const box = document.getElementById("langWarningBanner");
    if (!box) return;
    if (data && data.language_supported === false && data.language_warning) {
      box.innerHTML = `<span aria-hidden="true">🌐</span><div><strong>Unsupported Language Detected</strong> — ${esc(data.language_warning)}</div>`;
      box.classList.remove("hidden");
    } else {
      box.classList.add("hidden");
      box.innerHTML = "";
    }
  }

  function renderSarcasmPanel(data) {
    const wrap = document.getElementById("sarcasmPanel");
    const badge = document.getElementById("headlineSarcasmPill");
    if (!wrap) return;
    const s = data && data.sarcasm;
    if (!s) {
      wrap.classList.add("hidden");
      if (badge) badge.classList.add("hidden");
      return;
    }
    if (badge) {
      if (s.status === "likely_sarcastic") {
        badge.textContent = "⚠️ Possible Sarcasm";
        badge.classList.remove("hidden");
      } else if (s.status === "uncertain") {
        badge.textContent = "⚠️ Check Sarcasm";
        badge.classList.remove("hidden");
      } else {
        badge.classList.add("hidden");
      }
    }
    wrap.classList.remove("hidden");
    const statusCls =
      s.status === "likely_sarcastic"
        ? "sarc-likely"
        : s.status === "uncertain"
        ? "sarc-uncertain"
        : "sarc-unlikely";
    const intendedHtml = s.possible_intended_sentiment
      ? `<span class="sarc-chip">Possible intended: <strong>${esc(s.possible_intended_sentiment)}</strong></span>`
      : "";
    const signalsHtml =
      Array.isArray(s.signals) && s.signals.length
        ? `<ul class="sarc-signals">${s.signals.map((sig) => `<li>${esc(sig)}</li>`).join("")}</ul>`
        : `<p class="sarc-empty">No strong irony markers found in this text.</p>`;

    wrap.className = `sarcasm-panel ${statusCls}`;
    wrap.innerHTML = `
      <div class="sarc-head">
        <div>
          <span class="sarc-eyebrow">Sarcasm Detection</span>
          <strong class="sarc-title">${esc(s.label)}</strong>
        </div>
        <div class="sarc-badges">
          <span class="sarc-chip">Signal score: <strong>${esc(s.score_percent)}%</strong></span>
          <span class="sarc-chip">Uncertainty: <strong>${esc(s.uncertainty)}</strong></span>
        </div>
      </div>
      <div class="sarc-polarity-row">
        <span class="sarc-chip">Literal ML prediction: <strong>${esc(s.literal_sentiment)}</strong></span>
        ${intendedHtml}
      </div>
      ${signalsHtml}
      <p class="sarc-note">${esc(s.note)}</p>
    `;
  }

  function renderLimeResult(xai) {
    const out = document.getElementById("limeOutput");
    if (!out) return;
    const segs = Array.isArray(xai.highlighted_segments) ? xai.highlighted_segments : [];
    const highlightedHtml = segs
      .map((seg) => {
        if (seg.direction === "plain" || seg.direction === "neutral") {
          return esc(seg.text);
        }
        const alpha = Math.max(0.14, Math.min(0.55, seg.intensity * 0.55)).toFixed(2);
        const cls = seg.direction === "supports" ? "xai-tok-pos" : "xai-tok-neg";
        const tip = `${seg.text}: ${seg.weight > 0 ? "+" : ""}${seg.weight} (${seg.direction})`;
        return `<span class="xai-tok ${cls}" style="--xai-a:${alpha}" title="${esc(tip)}">${esc(seg.text)}</span>`;
      })
      .join("");

    const weights = Array.isArray(xai.token_weights) ? xai.token_weights : [];
    const maxAbs = Math.max(0.05, ...weights.map((w) => w.abs_weight || 0));
    const barsHtml = weights
      .slice(0, 10)
      .map((w) => {
        const pct = Math.min(100, (w.abs_weight / maxAbs) * 100).toFixed(1);
        const cls = w.weight >= 0 ? "xai-bar-pos" : "xai-bar-neg";
        const sign = w.weight >= 0 ? "+" : "";
        return `
          <div class="xai-bar-row">
            <span class="xai-term">${esc(w.term)}</span>
            <div class="xai-bar-track"><div class="xai-bar-fill ${cls}" style="width:${pct}%"></div></div>
            <span class="xai-val">${sign}${w.weight.toFixed(3)}</span>
          </div>`;
      })
      .join("");

    out.innerHTML = `
      <div class="xai-meta-row">
        <span class="xai-pill">${esc(xai.method)}</span>
        <span class="xai-pill">Target: <strong>${esc(xai.target_sentiment)}</strong> (${(xai.predicted_probability * 100).toFixed(1)}%)</span>
        <span class="xai-pill">Local Fidelity R²: <strong>${xai.local_fidelity_r2.toFixed(2)}</strong></span>
        <span class="xai-pill">Perturbations: <strong>${xai.num_samples}</strong></span>
      </div>
      <div class="xai-highlight-box">${highlightedHtml}</div>
      <div class="xai-legend">
        <span><i class="xai-swatch pos"></i> Supports ${esc(xai.target_sentiment)}</span>
        <span><i class="xai-swatch neg"></i> Opposes ${esc(xai.target_sentiment)}</span>
      </div>
      <div class="xai-bars">${barsHtml}</div>
      <p class="xai-summary">${esc(xai.summary)}</p>
    `;
    out.classList.remove("hidden");
  }

  async function runLimeExplain() {
    if (!lastAnalyzedResult || !lastAnalyzedResult.text) return;
    const btn = document.getElementById("runLimeBtn");
    const out = document.getElementById("limeOutput");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Computing LIME...";
    }
    try {
      const res = await fetch(`${window.API_BASE || ""}/api/explain`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: lastAnalyzedResult.text,
          target_sentiment: lastAnalyzedResult.sentiment,
          num_samples: 200,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "LIME explanation failed.");
      renderLimeResult(data);
    } catch (err) {
      if (out) {
        out.innerHTML = `<div class="alert alert-error"><span>⚠️</span><span>${esc(err.message)}</span></div>`;
        out.classList.remove("hidden");
      }
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Explain with LIME";
      }
    }
  }

  function wireInlineFeedback(cfg) {
    const toggleBtn = document.getElementById(cfg.toggleId);
    const form = document.getElementById(cfg.formId);
    const submitBtn = document.getElementById(cfg.submitId);
    const msgEl = document.getElementById(cfg.msgId);
    if (!toggleBtn || !form || !submitBtn) return;

    toggleBtn.addEventListener("click", () => {
      form.classList.toggle("hidden");
      if (msgEl) msgEl.classList.add("hidden");
    });

    submitBtn.addEventListener("click", async () => {
      const targetResult = cfg.getResult();
      if (!targetResult) return;
      const sel = document.getElementById(cfg.sentimentId);
      const emoSel = document.getElementById(cfg.emotionId);
      const notesEl = document.getElementById(cfg.notesId);
      submitBtn.disabled = true;
      try {
        const res = await fetch(`${window.API_BASE || ""}/api/feedback`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: targetResult.text,
            predicted_sentiment: targetResult.sentiment,
            predicted_confidence: targetResult.confidence,
            predicted_emotion: targetResult.emotion || "",
            predicted_emotion_confidence: targetResult.emotion_confidence || 0,
            corrected_sentiment: sel ? sel.value : "neutral",
            corrected_emotion: emoSel ? emoSel.value : "",
            language: targetResult.language || "english",
            notes: notesEl ? notesEl.value : "",
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Failed to save feedback.");
        if (msgEl) {
          msgEl.className = "alert alert-success";
          msgEl.innerHTML = `<span>✅</span><span>${esc(data.message)}</span>`;
          msgEl.classList.remove("hidden");
        }
        if (notesEl) notesEl.value = "";
        if (emoSel) emoSel.value = "";
        if (typeof window.refreshFeedbackBadge === "function") window.refreshFeedbackBadge();
      } catch (err) {
        if (msgEl) {
          msgEl.className = "alert alert-error";
          msgEl.innerHTML = `<span>⚠️</span><span>${esc(err.message)}</span>`;
          msgEl.classList.remove("hidden");
        }
      } finally {
        submitBtn.disabled = false;
      }
    });
  }

  function setupInlineFeedback() {
    wireInlineFeedback({
      toggleId: "reportWrongBtn",
      formId: "inlineFeedbackForm",
      submitId: "submitFeedbackBtn",
      msgId: "inlineFeedbackMsg",
      sentimentId: "feedbackCorrectedSelect",
      emotionId: "feedbackCorrectedEmotionSelect",
      notesId: "feedbackNotesInput",
      getResult: () => lastAnalyzedResult,
    });
    wireInlineFeedback({
      toggleId: "voiceReportWrongBtn",
      formId: "voiceFeedbackForm",
      submitId: "voiceSubmitFeedbackBtn",
      msgId: "voiceFeedbackMsg",
      sentimentId: "voiceFeedbackCorrectedSelect",
      emotionId: "voiceFeedbackCorrectedEmotionSelect",
      notesId: "voiceFeedbackNotesInput",
      getResult: () => lastVoiceResult,
    });
  }

  function renderReliabilityCurveSvg(methods) {
    const W = 420, H = 250, pL = 44, pR = 20, pT = 18, pB = 38;
    const iW = W - pL - pR, iH = H - pT - pB;
    const x = (v) => pL + v * iW;
    const y = (v) => pT + iH - v * iH;
    const colors = { uncalibrated_svm: "#94a3b8", platt_sigmoid: "#0d9488", isotonic: "#2d7bb6" };

    const gridLines = [0, 0.25, 0.5, 0.75, 1]
      .map(
        (t) =>
          `<line x1="${pL}" y1="${y(t)}" x2="${W - pR}" y2="${y(t)}" stroke="var(--border)" stroke-dasharray="3 3"/>` +
          `<text x="${pL - 6}" y="${y(t) + 3}" text-anchor="end" font-size="10" fill="var(--text-muted)">${Math.round(t * 100)}%</text>` +
          `<text x="${x(t)}" y="${H - 18}" text-anchor="middle" font-size="10" fill="var(--text-muted)">${Math.round(t * 100)}%</text>`
      )
      .join("");

    const curves = methods
      .map((m) => {
        const pts = (m.reliability_curve || [])
          .filter((pt) => pt.count >= 2)
          .sort((a, b) => a.mean_confidence - b.mean_confidence);
        if (pts.length < 2) return "";
        const col = colors[m.id] || "#0f3d6e";
        const poly = pts.map((pt) => `${x(pt.mean_confidence).toFixed(1)},${y(pt.empirical_accuracy).toFixed(1)}`).join(" ");
        const dots = pts
          .map(
            (pt) =>
              `<circle cx="${x(pt.mean_confidence).toFixed(1)}" cy="${y(pt.empirical_accuracy).toFixed(1)}" r="3.6" fill="${col}"><title>${esc(m.name)} (${esc(pt.bin_label)}): Conf ${(pt.mean_confidence * 100).toFixed(1)}%, Acc ${(pt.empirical_accuracy * 100).toFixed(1)}% (n=${pt.count})</title></circle>`
          )
          .join("");
        return `<polyline fill="none" stroke="${col}" stroke-width="${m.is_production ? 2.6 : 1.9}" points="${poly}"/>${dots}`;
      })
      .join("");

    return `<svg class="vbar-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Calibration reliability curve">
      ${gridLines}
      <line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="var(--text-muted)" stroke-dasharray="5 4" stroke-width="1.3"/>
      ${curves}
      <text x="${(pL + W - pR) / 2}" y="${H - 4}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--text-secondary)">Mean Predicted Confidence</text>
      <text x="12" y="${(pT + H - pB) / 2}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--text-secondary)" transform="rotate(-90 12 ${(pT + H - pB) / 2})">Empirical Accuracy</text>
    </svg>`;
  }

  let calibrationLoaded = false;
  async function loadCalibrationReport(force = false) {
    const body = document.getElementById("calibrationTableBody");
    const svgWrap = document.getElementById("calibrationCurveWrap");
    const noteEl = document.getElementById("calibrationGuidance");
    const statusEl = document.getElementById("calibrationStatus");
    if (!body || !svgWrap) return;
    if (calibrationLoaded && !force) return;
    if (statusEl) statusEl.textContent = "Computing real calibration curves on held-out test set...";
    try {
      const res = await fetch(`${window.API_BASE || ""}/api/calibration${force ? "?refresh=true" : ""}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to load calibration report.");
      calibrationLoaded = true;
      if (statusEl) statusEl.textContent = `Evaluated on ${data.test_samples} unseen test rows • Production: ${data.production_method}`;
      if (noteEl) noteEl.textContent = data.guidance;
      body.innerHTML = (data.methods || [])
        .map(
          (m) => `<tr>
            <td><strong>${esc(m.name)}</strong>${m.is_production ? ' <span class="mini-badge">Production</span>' : ""}</td>
            <td>${(m.accuracy * 100).toFixed(2)}%</td>
            <td>${m.brier_score.toFixed(4)}</td>
            <td>${m.log_loss.toFixed(4)}</td>
            <td>${(m.ece * 100).toFixed(2)}%</td>
          </tr>`
        )
        .join("");
      svgWrap.innerHTML = renderReliabilityCurveSvg(data.methods || []);
    } catch (err) {
      if (statusEl) statusEl.textContent = err.message;
    }
  }

  // Public hook invoked by script.js when a prediction finishes
  window.onSentimentResultRendered = function (data) {
    lastAnalyzedResult = data;
    renderUnsupportedLangWarning(data);
    renderSarcasmPanel(data);
    const out = document.getElementById("limeOutput");
    if (out) {
      out.classList.add("hidden");
      out.innerHTML = "";
    }
    const form = document.getElementById("inlineFeedbackForm");
    if (form) form.classList.add("hidden");
    const msgEl = document.getElementById("inlineFeedbackMsg");
    if (msgEl) msgEl.classList.add("hidden");
  };

  window.onVoiceResultRendered = function (data) {
    lastVoiceResult = data;
    const form = document.getElementById("voiceFeedbackForm");
    if (form) form.classList.add("hidden");
    const msgEl = document.getElementById("voiceFeedbackMsg");
    if (msgEl) msgEl.classList.add("hidden");
  };

  window.loadCalibrationReport = loadCalibrationReport;

  document.addEventListener("DOMContentLoaded", () => {
    const limeBtn = document.getElementById("runLimeBtn");
    if (limeBtn) limeBtn.addEventListener("click", runLimeExplain);
    const calBtn = document.getElementById("refreshCalibrationBtn");
    if (calBtn) calBtn.addEventListener("click", () => loadCalibrationReport(true));
    const sarcBadge = document.getElementById("headlineSarcasmPill");
    if (sarcBadge) {
      sarcBadge.addEventListener("click", () => {
        const panel = document.getElementById("sarcasmPanel");
        if (panel) panel.scrollIntoView({ behavior: "smooth", block: "center" });
      });
    }
    setupInlineFeedback();
  });
})();
