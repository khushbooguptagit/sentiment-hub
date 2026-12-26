// lab_ui.js — Interactive Model Comparison Lab
(function () {
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");

  let catalogLoaded = false;

  async function initModelLab() {
    const listEl = document.getElementById("labModelCheckboxes");
    if (!listEl) return;
    if (!catalogLoaded) {
      try {
        const res = await fetch(`${window.API_BASE || ""}/api/model-lab/catalog`);
        const data = await res.json();
        catalogLoaded = true;
        listEl.innerHTML = (data.models || [])
          .map(
            (m) => `
            <label class="lab-model-opt">
              <input type="checkbox" name="labModel" value="${esc(m.id)}" ${["logreg", "mnb", "linear_svm", "cnb"].includes(m.id) ? "checked" : ""}/>
              <span><strong>${esc(m.name)}</strong><small>${esc(m.description)}</small></span>
            </label>`
          )
          .join("");
      } catch {
        listEl.innerHTML = `<p class="empty-state">Unable to load model catalog.</p>`;
      }
    }
    loadSavedRuns();
  }

  function renderMatrixTable(cmObj) {
    if (!cmObj || !cmObj.labels || !cmObj.matrix) return "";
    const head = `<tr><th></th>${cmObj.labels.map((l) => `<th>Pred ${esc(l.slice(0, 3))}</th>`).join("")}</tr>`;
    const rows = cmObj.matrix
      .map((row, ri) => {
        const rowSum = Math.max(1, row.reduce((a, b) => a + b, 0));
        return `<tr><th class="matrix-row-label">${esc(cmObj.labels[ri])}</th>${row
          .map((v, ci) => {
            const ratio = v / rowSum;
            const bg =
              ri === ci
                ? `rgba(13, 148, 136, ${(0.12 + ratio * 0.42).toFixed(2)})`
                : v > 0
                ? `rgba(239, 68, 68, ${(0.08 + ratio * 0.34).toFixed(2)})`
                : "var(--surface-muted)";
            return `<td style="background:${bg}">${v}<span class="matrix-cell-sub">${(ratio * 100).toFixed(0)}%</span></td>`;
          })
          .join("")}</tr>`;
      })
      .join("");
    return `<table class="matrix-table"><thead>${head}</thead><tbody>${rows}</tbody></table>`;
  }

  function renderLabResults(data) {
    const out = document.getElementById("labResultsWrap");
    if (!out) return;
    const rows = (data.models || [])
      .map(
        (m) => `<tr>
          <td><strong>${esc(m.name)}</strong>${m.id === data.winner_id ? ' <span class="mini-badge">Best F1</span>' : ""}</td>
          <td>${(m.cv_accuracy * 100).toFixed(2)}%</td>
          <td>${(m.cv_f1_macro * 100).toFixed(2)}%</td>
          <td>${(m.test_accuracy * 100).toFixed(2)}%</td>
          <td>${(m.test_precision_macro * 100).toFixed(2)}%</td>
          <td>${(m.test_recall_macro * 100).toFixed(2)}%</td>
          <td><strong>${(m.test_f1_macro * 100).toFixed(2)}%</strong></td>
          <td>${m.train_time_sec.toFixed(2)}s</td>
        </tr>`
      )
      .join("");

    const cmCards = (data.models || [])
      .slice(0, 4)
      .map(
        (m) => `<div class="card chart-card"><h4 class="card-heading">${esc(m.name)} — Matrix</h4>${renderMatrixTable(m.confusion_matrix)}</div>`
      )
      .join("");

    out.innerHTML = `
      <div class="alert alert-info" style="margin-bottom:14px;">
        <span>ℹ️</span><span>${esc(data.methodology_note)} (Features: ${data.feature_count.toLocaleString()}, vectorize: ${data.vectorize_time_sec}s)</span>
      </div>
      <div class="card table-card">
        <div class="table-scroll">
          <table class="data-table">
            <thead><tr><th>Algorithm</th><th>CV Acc</th><th>CV Macro F1</th><th>Test Acc</th><th>Precision</th><th>Recall</th><th>Test Macro F1</th><th>Train Time</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </div>
      <div class="charts-grid" style="margin-top:16px;">${cmCards}</div>
    `;
    out.classList.remove("hidden");
  }

  async function runLabBenchmark() {
    const btn = document.getElementById("runLabBtn");
    const errEl = document.getElementById("labErrorAlert");
    if (errEl) errEl.classList.add("hidden");
    const selected = Array.from(document.querySelectorAll('input[name="labModel"]:checked')).map((el) => el.value);
    if (!selected.length) {
      if (errEl) {
        errEl.innerHTML = `<span>⚠️</span><span>Select at least one algorithm to compare.</span>`;
        errEl.classList.remove("hidden");
      }
      return;
    }
    const cvFolds = Number((document.getElementById("labCvSelect") || {}).value || 5);
    const featureMode = (document.getElementById("labFeatureSelect") || {}).value || "hybrid";
    const runName = (document.getElementById("labRunNameInput") || {}).value || "Benchmark Experiment";

    let elapsedSec = 0;
    let timerId = null;
    if (btn) {
      btn.disabled = true;
      btn.innerHTML = `<span class="btn-spinner" aria-hidden="true"></span> Running benchmarks… (0s)`;
      timerId = setInterval(() => {
        elapsedSec += 1;
        btn.innerHTML = `<span class="btn-spinner" aria-hidden="true"></span> Running benchmarks… (${elapsedSec}s)`;
      }, 1000);
    }
    try {
      const res = await fetch(`${window.API_BASE || ""}/api/model-lab/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ models: selected, cv_folds: cvFolds, feature_mode: featureMode, run_name: runName }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Benchmark failed.");
      renderLabResults(data);
      loadSavedRuns();
    } catch (err) {
      if (errEl) {
        errEl.innerHTML = `<span>⚠️</span><span>${esc(err.message)}</span>`;
        errEl.classList.remove("hidden");
      }
    } finally {
      if (timerId) clearInterval(timerId);
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Run Fair Comparison";
      }
    }
  }

  async function loadSavedRuns() {
    const el = document.getElementById("labSavedRunsList");
    if (!el) return;
    try {
      const res = await fetch(`${window.API_BASE || ""}/api/model-lab/runs`);
      const data = await res.json();
      const runs = data.runs || [];
      if (!runs.length) {
        el.innerHTML = `<p class="empty-state">No saved experiments yet. Run a comparison above.</p>`;
        return;
      }
      el.innerHTML = runs
        .map((r) => {
          const w = r.results && r.results.winner_name ? r.results.winner_name : "—";
          return `<div class="history-full-row"><div class="history-full-main"><strong>${esc(r.run_name)}</strong><div class="history-full-meta">${r.cv_folds}-fold CV • Winner: ${esc(w)} • ${esc(r.created_at)}</div></div></div>`;
        })
        .join("");
    } catch {
      el.innerHTML = `<p class="empty-state">Could not load saved runs.</p>`;
    }
  }

  window.initModelLab = initModelLab;
  document.addEventListener("DOMContentLoaded", () => {
    const btn = document.getElementById("runLabBtn");
    if (btn) btn.addEventListener("click", runLabBenchmark);
  });
})();
