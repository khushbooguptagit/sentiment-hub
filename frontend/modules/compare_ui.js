// compare_ui.js — Sentiment Comparison Mode (Text vs Text, Reviews A vs B, CSV A vs CSV B)
(function () {
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  let currentMode = "text";

  function renderComparisonBarsSvg(a, b) {
    const cats = [
      { key: "positive", label: "Positive" },
      { key: "neutral", label: "Neutral" },
      { key: "negative", label: "Negative" },
    ];
    const getPct = (side, k) =>
      side.sample_scores ? side.sample_scores[k] * 100 : side.percentages[k];

    const W = 520, H = 220, pL = 42, pR = 20, pT = 22, pB = 42;
    const iW = W - pL - pR, iH = H - pT - pB;
    const baseY = pT + iH;
    const groupW = iW / 3;
    const barW = 36;

    const groups = cats
      .map((c, i) => {
        const va = getPct(a, c.key);
        const vb = getPct(b, c.key);
        const gx = pL + i * groupW + groupW / 2;
        const ha = Math.max(2, (va / 100) * iH);
        const hb = Math.max(2, (vb / 100) * iH);
        return `
          <rect x="${gx - barW - 4}" y="${baseY - ha}" width="${barW}" height="${ha}" rx="6" fill="#0f3d6e"/>
          <text x="${gx - barW / 2 - 4}" y="${baseY - ha - 5}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text)">${va.toFixed(1)}%</text>
          <rect x="${gx + 4}" y="${baseY - hb}" width="${barW}" height="${hb}" rx="6" fill="#0d9488"/>
          <text x="${gx + barW / 2 + 4}" y="${baseY - hb - 5}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text)">${vb.toFixed(1)}%</text>
          <text x="${gx}" y="${baseY + 22}" text-anchor="middle" font-size="12" font-weight="600" fill="var(--text-secondary)">${c.label}</text>
        `;
      })
      .join("");

    return `<svg class="vbar-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Comparison bar chart">
      <line x1="${pL}" y1="${baseY}" x2="${W - pR}" y2="${baseY}" stroke="var(--border-strong)" stroke-width="1.3"/>
      <line x1="${pL}" y1="${baseY - iH * 0.5}" x2="${W - pR}" y2="${baseY - iH * 0.5}" stroke="var(--border)" stroke-dasharray="4 4"/>
      <line x1="${pL}" y1="${baseY - iH}" x2="${W - pR}" y2="${baseY - iH}" stroke="var(--border)" stroke-dasharray="4 4"/>
      ${groups}
    </svg>
    <div class="xai-legend" style="justify-content:center;margin-top:4px;">
      <span><i class="xai-swatch" style="background:#0f3d6e"></i> ${esc(a.label)}</span>
      <span><i class="xai-swatch" style="background:#0d9488"></i> ${esc(b.label)}</span>
    </div>`;
  }

  function renderSideCard(side, accent) {
    const pcts = side.sample_scores
      ? {
          positive: (side.sample_scores.positive * 100).toFixed(1),
          neutral: (side.sample_scores.neutral * 100).toFixed(1),
          negative: (side.sample_scores.negative * 100).toFixed(1),
        }
      : side.percentages;
    const emoList = Object.entries(side.emotions || {})
      .map(([k, v]) => `<span class="sarc-chip">${esc(k)}: <strong>${v}</strong></span>`)
      .join("");
    const sarcHtml =
      side.sarcasm && side.sarcasm.status !== "unlikely"
        ? `<div class="sarc-chip" style="margin-top:6px;">Sarcasm signal: <strong>${esc(side.sarcasm.label)}</strong></div>`
        : "";
    return `
      <div class="card cmp-side-card" style="border-top:3px solid ${accent};">
        <div class="card-header-row">
          <h3 class="card-heading">${esc(side.label)}</h3>
          <span class="mini-badge">${esc(side.dominant_sentiment.toUpperCase())}</span>
        </div>
        <div class="cmp-stat-grid">
          <div><span>Items</span><strong>${side.total}</strong></div>
          <div><span>Positive</span><strong class="txt-pos">${pcts.positive}%</strong></div>
          <div><span>Neutral</span><strong class="txt-neu">${pcts.neutral}%</strong></div>
          <div><span>Negative</span><strong class="txt-neg">${pcts.negative}%</strong></div>
          <div><span>Avg Conf.</span><strong>${side.avg_confidence_pct}%</strong></div>
          <div><span>Net Score</span><strong>${side.net_sentiment_score > 0 ? "+" : ""}${side.net_sentiment_score}</strong></div>
        </div>
        <div class="sarc-polarity-row" style="margin-top:10px;">${emoList}</div>
        ${sarcHtml}
      </div>`;
  }

  function renderCompareOutput(data) {
    const wrap = document.getElementById("compareResultsWrap");
    if (!wrap) return;
    const a = data.side_a;
    const b = data.side_b;
    const highlights = (data.highlights || []).map((h) => `<li>${esc(h)}</li>`).join("");

    wrap.innerHTML = `
      <div class="charts-grid" style="margin-top:18px;">
        ${renderSideCard(a, "#0f3d6e")}
        ${renderSideCard(b, "#0d9488")}
      </div>
      <div class="charts-grid" style="margin-top:18px;">
        <div class="card chart-card">
          <h3 class="card-heading">Sentiment Distribution Comparison</h3>
          ${renderComparisonBarsSvg(a, b)}
        </div>
        <div class="card info-card">
          <h3 class="card-heading">Key Differences</h3>
          <ul class="clean-list">${highlights}</ul>
          <div class="sub-eval-grid" style="margin-top:14px;">
            <div class="sub-eval-box"><span class="sub-eval-label">Positive Delta</span><strong>${data.differences.positive_delta_pct > 0 ? "+" : ""}${data.differences.positive_delta_pct} pp</strong></div>
            <div class="sub-eval-box"><span class="sub-eval-label">Negative Delta</span><strong>${data.differences.negative_delta_pct > 0 ? "+" : ""}${data.differences.negative_delta_pct} pp</strong></div>
          </div>
        </div>
      </div>
    `;
    wrap.classList.remove("hidden");
  }

  async function runComparison() {
    const errEl = document.getElementById("compareErrorAlert");
    const btn = document.getElementById("runCompareBtn");
    if (errEl) errEl.classList.add("hidden");
    const lang = (document.getElementById("compareLangSelect") || {}).value || "auto";
    const labelA = (document.getElementById("cmpLabelA") || {}).value || "";
    const labelB = (document.getElementById("cmpLabelB") || {}).value || "";

    if (btn) {
      btn.disabled = true;
      btn.textContent = "Comparing...";
    }
    try {
      let res;
      if (currentMode === "csv") {
        const fA = document.getElementById("cmpFileA").files[0];
        const fB = document.getElementById("cmpFileB").files[0];
        if (!fA || !fB) throw new Error("Please select both CSV files (Side A and Side B).");
        const fd = new FormData();
        fd.append("file_a", fA);
        fd.append("file_b", fB);
        fd.append("label_a", labelA || fA.name);
        fd.append("label_b", labelB || fB.name);
        fd.append("language", lang);
        res = await fetch(`${window.API_BASE || ""}/api/compare`, { method: "POST", body: fd });
      } else {
        const textA = (document.getElementById("cmpTextA") || {}).value || "";
        const textB = (document.getElementById("cmpTextB") || {}).value || "";
        res = await fetch(`${window.API_BASE || ""}/api/compare`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mode: currentMode,
            text_a: textA,
            text_b: textB,
            label_a: labelA,
            label_b: labelB,
            language: lang,
          }),
        });
      }
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Comparison failed.");
      renderCompareOutput(data);
    } catch (err) {
      if (errEl) {
        errEl.innerHTML = `<span>⚠️</span><span>${esc(err.message)}</span>`;
        errEl.classList.remove("hidden");
      }
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Compare Sentiments";
      }
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const modeTabs = document.getElementById("compareModeTabs");
    const textPane = document.getElementById("cmpTextPane");
    const csvPane = document.getElementById("cmpCsvPane");
    if (modeTabs) {
      modeTabs.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-cmp-mode]");
        if (!btn) return;
        currentMode = btn.getAttribute("data-cmp-mode");
        modeTabs.querySelectorAll(".upload-mode-tab").forEach((b) => b.classList.toggle("active", b === btn));
        if (textPane) textPane.classList.toggle("hidden", currentMode === "csv");
        if (csvPane) csvPane.classList.toggle("hidden", currentMode !== "csv");
        const tA = document.getElementById("cmpTextA");
        const tB = document.getElementById("cmpTextB");
        if (currentMode === "reviews") {
          if (tA) tA.placeholder = "Paste one review per line for Product A...";
          if (tB) tB.placeholder = "Paste one review per line for Product B...";
        } else {
          if (tA) tA.placeholder = "Enter text or review A...";
          if (tB) tB.placeholder = "Enter text or review B...";
        }
      });
    }
    const runBtn = document.getElementById("runCompareBtn");
    if (runBtn) runBtn.addEventListener("click", runComparison);
  });
})();
