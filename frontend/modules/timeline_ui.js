// timeline_ui.js — Enhanced Daily / Weekly / Monthly Sentiment Timeline with Date Range Filtering
(function () {
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");

  let granularity = "daily";

  function parseItemDate(item) {
    const orig = item.original_row || {};
    const candidates = [item.timestamp, orig.date, orig.timestamp, orig.created_at, orig.review_date, orig.datetime];
    for (const c of candidates) {
      if (!c) continue;
      const d = new Date(c);
      if (!isNaN(d.getTime())) return d;
    }
    return null;
  }

  function bucketKey(dateObj, gran) {
    const y = dateObj.getUTCFullYear();
    const m = String(dateObj.getUTCMonth() + 1).padStart(2, "0");
    const day = String(dateObj.getUTCDate()).padStart(2, "0");
    if (gran === "monthly") return `${y}-${m}`;
    if (gran === "weekly") {
      const start = new Date(Date.UTC(y, dateObj.getUTCMonth(), dateObj.getUTCDate()));
      const dow = (start.getUTCDay() + 6) % 7;
      start.setUTCDate(start.getUTCDate() - dow);
      return `${start.getUTCFullYear()}-${String(start.getUTCMonth() + 1).padStart(2, "0")}-${String(start.getUTCDate()).padStart(2, "0")}`;
    }
    return `${y}-${m}-${day}`;
  }

  function renderEnhancedTimeline(items) {
    const chartEl = document.getElementById("enhancedTimelineChart");
    const deltaEl = document.getElementById("timelineDeltaSummary");
    if (!chartEl) return;

    const fromVal = (document.getElementById("timelineDateFrom") || {}).value || "";
    const toVal = (document.getElementById("timelineDateTo") || {}).value || "";
    const fromDt = fromVal ? new Date(`${fromVal}T00:00:00Z`) : null;
    const toDt = toVal ? new Date(`${toVal}T23:59:59Z`) : null;

    const dated = [];
    for (const it of items || []) {
      const d = parseItemDate(it);
      if (!d) continue;
      if (fromDt && d < fromDt) continue;
      if (toDt && d > toDt) continue;
      dated.push({ date: d, sentiment: String(it.sentiment || "neutral").toLowerCase() });
    }

    if (dated.length < 2) {
      chartEl.innerHTML = `<p class="empty-state">Not enough timestamped entries in this date range. Try clearing the date filter or analyzing more items.</p>`;
      if (deltaEl) deltaEl.textContent = "";
      return;
    }

    dated.sort((a, b) => a.date - b.date);
    const map = new Map();
    for (const row of dated) {
      const k = bucketKey(row.date, granularity);
      if (!map.has(k)) map.set(k, { label: k, positive: 0, neutral: 0, negative: 0 });
      const b = map.get(k);
      if (b[row.sentiment] !== undefined) b[row.sentiment]++;
    }
    const buckets = Array.from(map.values());

    // Summary delta (first half vs second half)
    const mid = Math.max(1, Math.floor(dated.length / 2));
    const early = dated.slice(0, mid);
    const recent = dated.slice(mid);
    const pctPos = (arr) => (arr.filter((r) => r.sentiment === "positive").length / Math.max(1, arr.length)) * 100;
    const delta = pctPos(recent) - pctPos(early);
    if (deltaEl) {
      deltaEl.textContent = `${dated.length} records across ${buckets.length} ${granularity} bucket(s) • Positive share shift: ${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pp`;
    }

    const maxY = Math.max(1, ...buckets.map((b) => Math.max(b.positive, b.neutral, b.negative)));
    const W = 740, H = 210, pL = 38, pR = 24, pT = 18, pB = 38;
    const iW = W - pL - pR, iH = H - pT - pB;
    const xPos = (i) => (buckets.length === 1 ? pL + iW / 2 : pL + (i / (buckets.length - 1)) * iW);
    const yPos = (v) => pT + iH - (v / maxY) * iH;

    const drawLine = (key, color) => {
      const pts = buckets.map((b, i) => `${xPos(i).toFixed(1)},${yPos(b[key]).toFixed(1)}`).join(" ");
      const dots = buckets
        .map(
          (b, i) =>
            `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(b[key]).toFixed(1)}" r="4" fill="${color}" stroke="var(--surface)" stroke-width="1.5"><title>${esc(b.label)} — ${key}: ${b[key]}</title></circle>`
        )
        .join("");
      return (buckets.length > 1 ? `<polyline fill="none" stroke="${color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" points="${pts}"/>` : "") + dots;
    };

    const step = Math.max(1, Math.ceil(buckets.length / 8));
    const labels = buckets
      .map((b, i) =>
        i % step === 0 || i === buckets.length - 1
          ? `<text x="${xPos(i).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="var(--text-muted)" font-size="10.5" font-weight="600">${esc(b.label)}</text>`
          : ""
      )
      .join("");

    chartEl.innerHTML = `<svg class="vbar-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Sentiment timeline chart">
      <line x1="${pL}" y1="${pT + iH}" x2="${W - pR}" y2="${pT + iH}" stroke="var(--border-strong)" stroke-width="1.2"/>
      <line x1="${pL}" y1="${pT + iH * 0.5}" x2="${W - pR}" y2="${pT + iH * 0.5}" stroke="var(--border)" stroke-dasharray="4 4"/>
      <line x1="${pL}" y1="${pT}" x2="${W - pR}" y2="${pT}" stroke="var(--border)" stroke-dasharray="4 4"/>
      <text x="${pL - 8}" y="${pT + 4}" text-anchor="end" fill="var(--text-muted)" font-size="10">${maxY}</text>
      <text x="${pL - 8}" y="${pT + iH + 3}" text-anchor="end" fill="var(--text-muted)" font-size="10">0</text>
      ${drawLine("positive", "#0d9488")}
      ${drawLine("neutral", "#2d7bb6")}
      ${drawLine("negative", "#ef4444")}
      ${labels}
    </svg>`;
  }

  window.renderEnhancedTimeline = renderEnhancedTimeline;

  document.addEventListener("DOMContentLoaded", () => {
    const grp = document.getElementById("timelineGranularity");
    const refresh = () => {
      const items = typeof window.getAnalyticsItems === "function" ? window.getAnalyticsItems() : [];
      renderEnhancedTimeline(items);
    };
    if (grp) {
      grp.addEventListener("click", (e) => {
        const b = e.target.closest("[data-gran]");
        if (!b) return;
        granularity = b.getAttribute("data-gran");
        grp.querySelectorAll(".lang-pill").forEach((x) => x.classList.toggle("active", x === b));
        refresh();
      });
    }
    const fEl = document.getElementById("timelineDateFrom");
    const tEl = document.getElementById("timelineDateTo");
    const clearEl = document.getElementById("timelineClearDates");
    if (fEl) fEl.addEventListener("change", refresh);
    if (tEl) tEl.addEventListener("change", refresh);
    if (clearEl) {
      clearEl.addEventListener("click", () => {
        if (fEl) fEl.value = "";
        if (tEl) tEl.value = "";
        refresh();
      });
    }
  });
})();
