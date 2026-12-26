// batch_intel_ui.js — Dataset Quality Inspector, Review Spam Detection, and Topic & Trend Discovery
(function () {
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  // ==================== 1. DATASET QUALITY INSPECTOR ====================
  async function inspectSelectedCsv() {
    const fileInput = document.getElementById("csvFileInput");
    const colSel = document.getElementById("csvColumnSelect");
    const box = document.getElementById("csvQualityPanel");
    if (!box) return;
    const file = (window._activeCsvFile) || (fileInput && fileInput.files && fileInput.files[0]);
    if (!file) return;

    box.classList.remove("hidden");
    box.innerHTML = `<p class="panel-subtitle-sm">Inspecting dataset quality...</p>`;

    const fd = new FormData();
    fd.append("file", file);
    if (colSel && colSel.value) fd.append("column", colSel.value);

    try {
      const res = await fetch(`${window.API_BASE || ""}/api/inspect-csv`, { method: "POST", body: fd });
      const q = await res.json();
      if (!res.ok) throw new Error(q.error || "Quality inspection failed.");
      const c = q.summary_counts || {};
      const statusCls = q.status === "good" ? "qual-good" : q.status === "fair" ? "qual-fair" : "qual-bad";
      const issuesHtml = (q.issues || []).length
        ? q.issues
            .map(
              (it) =>
                `<li class="qual-issue sev-${esc(it.severity)}"><strong>${esc(it.category)} (${it.count}):</strong> ${esc(it.message)}</li>`
            )
            .join("")
        : `<li class="qual-issue sev-ok">No major quality issues detected.</li>`;
      const recHtml = (q.recommendations || []).map((r) => `<li>${esc(r)}</li>`).join("");
      const labelHtml = q.label_analysis
        ? `<p class="panel-subtitle-sm" style="margin-top:8px;">Detected label column: <code>${esc(q.label_analysis.column)}</code>${q.label_analysis.imbalance_ratio ? ` • Imbalance ratio: <strong>${q.label_analysis.imbalance_ratio}:1</strong>` : ""}</p>`
        : "";
      const dateHtml = q.date_column
        ? `<p class="panel-subtitle-sm" style="margin-top:4px;">Detected date column for timeline: <code>${esc(q.date_column)}</code></p>`
        : "";

      box.innerHTML = `
        <div class="qual-header">
          <div>
            <h4 class="card-heading" style="margin:0;">Dataset Quality Inspector</h4>
            <p class="panel-subtitle-sm" style="margin:2px 0 0;">Pre-analysis check on <strong>${esc(q.filename)}</strong> (${q.total_rows} rows, ${q.total_columns} cols, ${esc(q.encoding)})</p>
          </div>
          <div class="qual-score-badge ${statusCls}">
            <strong>${q.quality_score}</strong><span>/100</span>
          </div>
        </div>
        <div class="qual-kpi-row">
          <div><span>Empty Texts</span><strong>${c.empty_texts || 0}</strong></div>
          <div><span>Dup Rows</span><strong>${c.duplicate_rows || 0}</strong></div>
          <div><span>Dup Texts</span><strong>${c.duplicate_texts || 0}</strong></div>
          <div><span>Invalid</span><strong>${c.invalid_texts || 0}</strong></div>
          <div><span>Short (&lt;4ch)</span><strong>${c.short_texts || 0}</strong></div>
          <div><span>Long (&gt;1k)</span><strong>${c.long_texts || 0}</strong></div>
          <div><span>Missing Cells</span><strong>${c.missing_cells || 0}</strong></div>
        </div>
        ${labelHtml}${dateHtml}
        <div class="qual-two-col">
          <div><strong class="card-label">Detected Issues</strong><ul class="qual-list">${issuesHtml}</ul></div>
          <div><strong class="card-label">Recommendations</strong><ul class="clean-list">${recHtml}</ul></div>
        </div>
      `;
    } catch (err) {
      box.innerHTML = `<div class="alert alert-error"><span>⚠️</span><span>${esc(err.message)}</span></div>`;
    }
  }

  // ==================== 2. SPAM DETECTION ====================
  async function runSpamCheck(items, targetId) {
    const wrap = document.getElementById(targetId || "csvSpamPanel");
    if (!wrap || !items || !items.length) return;
    wrap.classList.remove("hidden");
    wrap.innerHTML = `<p class="panel-subtitle-sm">Scanning reviews for duplicates and spam patterns...</p>`;
    try {
      const res = await fetch(`${window.API_BASE || ""}/api/spam-check`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Spam check failed.");
      const rowsHtml = (data.flagged_reviews || [])
        .map(
          (r) => `
          <tr>
            <td>#${r.row}</td>
            <td><span class="spam-pill ${esc(r.status)}">${r.status === "suspicious" ? "Suspicious" : "Needs Review"}</span></td>
            <td>${r.spam_score_percent}%</td>
            <td style="max-width:260px;word-break:break-word;">${esc(r.text)}</td>
            <td>${r.reasons.map((rs) => `<div class="spam-reason">• ${esc(rs)}</div>`).join("")}</td>
          </tr>`
        )
        .join("");

      wrap.innerHTML = `
        <div class="card-header-row">
          <div>
            <h3 class="card-heading">Review Spam &amp; Duplicate Check</h3>
            <p class="panel-subtitle-sm" style="margin:2px 0 0;">${esc(data.note)}</p>
          </div>
        </div>
        <div class="qual-kpi-row" style="margin-top:10px;">
          <div><span>Reviewed</span><strong>${data.total_reviewed}</strong></div>
          <div><span>Suspicious</span><strong class="txt-neg">${data.suspicious_count}</strong></div>
          <div><span>Needs Review</span><strong class="txt-warn">${data.needs_review_count}</strong></div>
          <div><span>Clean</span><strong class="txt-pos">${data.clean_count}</strong></div>
          <div><span>Exact Dup Groups</span><strong>${data.exact_duplicate_groups}</strong></div>
          <div><span>Near-Dup Pairs</span><strong>${data.near_duplicate_pairs}</strong></div>
        </div>
        ${
          rowsHtml
            ? `<div class="table-scroll" style="margin-top:12px;"><table class="data-table compact-table"><thead><tr><th>Row</th><th>Status</th><th>Score</th><th>Review</th><th>Evidence</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>`
            : `<p class="empty-state" style="margin-top:10px;">No suspicious or repetitive reviews flagged in this batch.</p>`
        }
      `;
    } catch (err) {
      wrap.innerHTML = `<div class="alert alert-error"><span>⚠️</span><span>${esc(err.message)}</span></div>`;
    }
  }

  // ==================== 3. TOPIC & TREND DISCOVERY ====================
  async function runTopicDiscovery(items, targetId, nTopics) {
    const wrap = document.getElementById(targetId || "topicsOutput");
    if (!wrap) return;
    if (!items || items.length < 4) {
      wrap.innerHTML = `<p class="empty-state">Analyze at least 4 texts, reviews, or a CSV batch to discover topics.</p>`;
      return;
    }
    wrap.innerHTML = `<p class="panel-subtitle-sm">Discovering recurring topics with TF-IDF + NMF...</p>`;
    try {
      const res = await fetch(`${window.API_BASE || ""}/api/topics`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items, n_topics: nTopics || null }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Topic discovery failed.");
      if (!data.topics || !data.topics.length) {
        wrap.innerHTML = `<p class="empty-state">${esc(data.note || "No distinct topics discovered.")}</p>`;
        return;
      }

      const cardsHtml = data.topics
        .map(
          (t) => `
          <div class="card topic-card">
            <div class="card-header-row">
              <strong>${esc(t.label)}</strong>
              <span class="mini-badge">${t.count} items (${t.share_percent}%)</span>
            </div>
            <div class="topic-keywords">${t.keywords.map((kw) => `<span class="sarc-chip">${esc(kw)}</span>`).join("")}</div>
            <div class="stacked-bar" title="Pos ${t.sentiment_pcts.positive}% / Neu ${t.sentiment_pcts.neutral}% / Neg ${t.sentiment_pcts.negative}%">
              <span class="sb-pos" style="width:${t.sentiment_pcts.positive}%"></span>
              <span class="sb-neu" style="width:${t.sentiment_pcts.neutral}%"></span>
              <span class="sb-neg" style="width:${t.sentiment_pcts.negative}%"></span>
            </div>
            <div class="topic-meta-row">
              <span>Pos ${t.sentiment_pcts.positive}% • Neu ${t.sentiment_pcts.neutral}% • Neg ${t.sentiment_pcts.negative}%</span>
              <span class="${t.trend_delta_pct > 0 ? "txt-pos" : t.trend_delta_pct < 0 ? "txt-neg" : ""}">${t.trend_delta_pct > 0 ? "+" : ""}${t.trend_delta_pct}% trend</span>
            </div>
            ${t.examples && t.examples[0] ? `<p class="topic-sample">“${esc(t.examples[0])}”</p>` : ""}
          </div>`
        )
        .join("");

      const complaintsHtml = (data.top_complaints || []).length
        ? data.top_complaints.map((c) => `<li><strong>${esc(c.topic)}</strong> (${c.negative_count} negative, ${c.negative_pct}%)</li>`).join("")
        : `<li>No negative complaint topics in this set.</li>`;
      const praiseHtml = (data.top_praise || []).length
        ? data.top_praise.map((p) => `<li><strong>${esc(p.topic)}</strong> (${p.positive_count} positive, ${p.positive_pct}%)</li>`).join("")
        : `<li>No positive praise topics in this set.</li>`;

      wrap.innerHTML = `
        <p class="panel-subtitle-sm" style="margin-bottom:12px;">${esc(data.method)} • ${data.total_documents} documents • ${esc(data.note)}</p>
        <div class="topics-grid">${cardsHtml}</div>
        <div class="charts-grid" style="margin-top:16px;">
          <div class="card info-card"><h4 class="card-heading">Top Customer Praise</h4><ul class="clean-list">${praiseHtml}</ul></div>
          <div class="card info-card"><h4 class="card-heading">Top Customer Complaints</h4><ul class="clean-list">${complaintsHtml}</ul></div>
        </div>
      `;
    } catch (err) {
      wrap.innerHTML = `<div class="alert alert-error"><span>⚠️</span><span>${esc(err.message)}</span></div>`;
    }
  }

  window.inspectSelectedCsv = inspectSelectedCsv;
  window.runSpamCheck = runSpamCheck;
  window.runTopicDiscovery = runTopicDiscovery;

  document.addEventListener("DOMContentLoaded", () => {
    const inspectBtn = document.getElementById("inspectCsvQualityBtn");
    if (inspectBtn) inspectBtn.addEventListener("click", inspectSelectedCsv);

    const runTopicsBtn = document.getElementById("runTopicsBtn");
    if (runTopicsBtn) {
      runTopicsBtn.addEventListener("click", () => {
        const src = (document.getElementById("topicsSourceSelect") || {}).value || "history";
        const k = (document.getElementById("topicsCountSelect") || {}).value || "";
        const items =
          src === "csv" && typeof window.getLatestCsvResults === "function" && window.getLatestCsvResults()
            ? window.getLatestCsvResults()
            : typeof window.getHistoryItems === "function"
            ? window.getHistoryItems()
            : [];
        runTopicDiscovery(items, "topicsOutput", k ? Number(k) : null);
      });
    }

    const csvSpamBtn = document.getElementById("runCsvSpamBtn");
    if (csvSpamBtn) {
      csvSpamBtn.addEventListener("click", () => {
        const items = typeof window.getLatestCsvResults === "function" ? window.getLatestCsvResults() : [];
        if (items && items.length) runSpamCheck(items, "csvSpamPanel");
      });
    }
  });
})();
