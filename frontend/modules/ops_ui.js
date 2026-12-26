// ops_ui.js — Human Feedback Loop (Admin Auth, Needs Further Review Workflow, Audit History) & Drift Monitoring
(function () {
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const ADMIN_TOKEN_KEY = "sa_admin_token_session";
  const ADMIN_NAME_KEY = "sa_admin_name_session";
  const DEFAULT_PRESETS = [
    "Ambiguous input text.",
    "Mixed sentiment or emotions.",
    "Insufficient context.",
    "Uncertain correct label.",
    "Conflicting feedback.",
  ];
  const STATUS_LABELS = {
    pending: "PENDING REVIEW",
    needs_further_review: "NEEDS FURTHER REVIEW",
    approved: "APPROVED",
    rejected: "REJECTED",
  };

  let feedbackFilter = "all";
  let cachedItemsById = new Map();
  let presetReasons = DEFAULT_PRESETS.slice();
  let pendingAction = null; // { id, targetStatus }

  function getAdminSession() {
    try {
      const token = sessionStorage.getItem(ADMIN_TOKEN_KEY) || "";
      const name = sessionStorage.getItem(ADMIN_NAME_KEY) || "Admin";
      return token ? { token, name } : null;
    } catch {
      return null;
    }
  }
  function setAdminSession(token, name) {
    try {
      sessionStorage.setItem(ADMIN_TOKEN_KEY, token);
      sessionStorage.setItem(ADMIN_NAME_KEY, name || "Admin");
    } catch {}
  }
  function clearAdminSession() {
    try {
      sessionStorage.removeItem(ADMIN_TOKEN_KEY);
      sessionStorage.removeItem(ADMIN_NAME_KEY);
    } catch {}
  }

  function openModal(id) {
    const el = document.getElementById(id);
    if (el) el.classList.remove("hidden");
  }
  function closeModal(id) {
    const el = document.getElementById(id);
    if (el) el.classList.add("hidden");
  }
  function fmtTs(iso) {
    if (!iso) return "";
    try {
      return new Date(iso).toLocaleString(undefined, {
        year: "numeric",
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return iso;
    }
  }
  function showFeedbackAlert(msg, kind = "success") {
    const el = document.getElementById("feedbackActionAlert");
    if (!el) return;
    el.className = `alert alert-${kind}`;
    el.innerHTML = `<span>${kind === "error" ? "⚠️" : kind === "success" ? "✅" : "ℹ️"}</span><span>${esc(msg)}</span>`;
    el.classList.remove("hidden");
    setTimeout(() => el.classList.add("hidden"), 5000);
  }

  function renderAdminBar() {
    const bar = document.getElementById("adminAuthStatusBar");
    if (!bar) return;
    const sess = getAdminSession();
    if (sess) {
      bar.innerHTML = `
        <span class="admin-pill unlocked">🔓 Admin: <strong>${esc(sess.name)}</strong></span>
        <button type="button" class="btn btn-secondary btn-sm" id="adminLogoutBtn">Sign Out</button>
      `;
      const outBtn = document.getElementById("adminLogoutBtn");
      if (outBtn) {
        outBtn.addEventListener("click", () => {
          clearAdminSession();
          renderAdminBar();
          loadFeedbackQueue();
          showFeedbackAlert("Signed out of Admin mode. Review status changes are now locked.", "info");
        });
      }
    } else {
      bar.innerHTML = `
        <span class="admin-pill locked">🔒 Viewer Mode (Read-only)</span>
        <button type="button" class="btn btn-secondary btn-sm" id="adminLoginOpenBtn">Admin Sign In</button>
      `;
      const inBtn = document.getElementById("adminLoginOpenBtn");
      if (inBtn) {
        inBtn.addEventListener("click", () => {
          const err = document.getElementById("adminLoginError");
          if (err) err.classList.add("hidden");
          openModal("adminLoginModal");
          const nameIn = document.getElementById("adminNameInput");
          if (nameIn) nameIn.focus();
        });
      }
    }
  }

  function renderFeedbackCard(it, isAdmin) {
    const confPct =
      typeof it.predicted_confidence === "number"
        ? `${(it.predicted_confidence * 100).toFixed(1)}%`
        : "—";
    const statusLabel = STATUS_LABELS[it.status] || it.status.toUpperCase();
    const lockAttr = isAdmin ? "" : 'disabled title="Admin sign-in required to change review status"';
    const showReopen = it.status === "needs_further_review" || it.status === "approved" || it.status === "rejected";
    const reasonHtml = it.review_reason
      ? `<div class="fb-reason-box"><strong>Latest review note${it.reviewed_by ? ` (${esc(it.reviewed_by)})` : ""}:</strong> ${esc(it.review_reason)}</div>`
      : "";
    const userNoteHtml = it.notes
      ? `<div class="history-full-meta"><strong>User note:</strong> ${esc(it.notes)}</div>`
      : "";

    const origEmo = it.predicted_emotion ? ` / ${esc(it.predicted_emotion)}` : "";
    const corrEmo = it.corrected_emotion ? ` / ${esc(it.corrected_emotion)}` : "";
    return `
      <div class="history-full-row fb-card-row ${it.status === "needs_further_review" ? "fb-nfr-card" : ""}">
        <div class="history-full-main">
          <div class="fb-compare-grid">
            <div><span>Original Prediction</span><strong>${esc(it.predicted_sentiment)}${origEmo}</strong></div>
            <div><span>User Suggested</span><strong>${esc(it.corrected_sentiment)}${corrEmo}</strong></div>
            <div><span>Confidence</span><strong>${confPct}</strong></div>
            <div><span>Review Status</span><span class="spam-pill st-${esc(it.status)}">${esc(statusLabel)}</span></div>
          </div>
          <p class="history-full-text" style="margin-top:8px;">${esc(it.text)}</p>
          ${userNoteHtml}
          ${reasonHtml}
          <div class="history-full-meta">
            ID #${it.id} • ${esc(it.language)} • Submitted: ${esc(fmtTs(it.created_at))}${it.reviewed_at ? ` • Reviewed: ${esc(fmtTs(it.reviewed_at))}` : ""}
          </div>
        </div>
        <div class="fb-actions-col">
          <button type="button" class="btn btn-secondary btn-sm" data-fb-action="approved" data-fb-id="${it.id}" ${it.status === "approved" ? "disabled" : lockAttr}>Approve</button>
          <button type="button" class="btn btn-secondary btn-sm btn-nfr-outline" data-fb-action="needs_further_review" data-fb-id="${it.id}" ${it.status === "needs_further_review" ? "disabled" : lockAttr}>Needs Further Review</button>
          <button type="button" class="btn btn-secondary btn-sm btn-danger-outline" data-fb-action="rejected" data-fb-id="${it.id}" ${it.status === "rejected" ? "disabled" : lockAttr}>Reject</button>
          ${showReopen ? `<button type="button" class="btn btn-secondary btn-sm" data-fb-action="pending" data-fb-id="${it.id}" ${lockAttr}>Reopen</button>` : ""}
          <button type="button" class="text-btn fb-audit-btn" data-fb-audit="${it.id}">Audit History (${it.audit_count || 1})</button>
        </div>
      </div>`;
  }

  function wireFeedbackCardButtons(container) {
    if (!container) return;
    container.querySelectorAll("[data-fb-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sess = getAdminSession();
        if (!sess) {
          openModal("adminLoginModal");
          return;
        }
        const id = Number(btn.getAttribute("data-fb-id"));
        const targetStatus = btn.getAttribute("data-fb-action");
        const item = cachedItemsById.get(id);
        if (!item) return;
        openActionModal(item, targetStatus);
      });
    });
    container.querySelectorAll("[data-fb-audit]").forEach((btn) => {
      btn.addEventListener("click", () => openAuditModal(Number(btn.getAttribute("data-fb-audit"))));
    });
  }

  function openActionModal(item, targetStatus) {
    pendingAction = { id: item.id, targetStatus };
    const titleEl = document.getElementById("fbActionTitle");
    const sumEl = document.getElementById("fbActionSummary");
    const chipsEl = document.getElementById("fbPresetChips");
    const lblEl = document.getElementById("fbReasonLabel");
    const ta = document.getElementById("fbReasonTextarea");
    const errEl = document.getElementById("fbActionError");
    const confirmBtn = document.getElementById("fbActionConfirmBtn");

    if (errEl) errEl.classList.add("hidden");
    if (ta) ta.value = "";

    const targetLabel = STATUS_LABELS[targetStatus] || targetStatus;
    if (titleEl) {
      titleEl.textContent =
        targetStatus === "needs_further_review"
          ? "Move to Needs Further Review"
          : targetStatus === "pending"
          ? "Reopen Feedback Record"
          : targetStatus === "approved"
          ? "Confirm Approval"
          : "Confirm Rejection";
    }
    const confPct =
      typeof item.predicted_confidence === "number"
        ? `${(item.predicted_confidence * 100).toFixed(1)}%`
        : "—";
    if (sumEl) {
      const extraNote =
        targetStatus === "approved"
          ? `<div class="modal-note">Approved records become eligible for the manual retraining CSV export (the production model is never automatically retrained).</div>`
          : targetStatus === "needs_further_review"
          ? `<div class="modal-note">This record will be excluded from training/retraining exports until an admin later approves or rejects it.</div>`
          : "";
      sumEl.innerHTML = `
        <div><strong>Feedback #${item.id}</strong>: ${esc(item.status.replace(/_/g, " "))} → <strong>${esc(targetLabel)}</strong></div>
        <div class="modal-excerpt">“${esc(item.text.slice(0, 180))}”</div>
        <div class="history-full-meta">Model: <strong>${esc(item.predicted_sentiment)}</strong> (${confPct}) • User suggested: <strong>${esc(item.corrected_sentiment)}</strong></div>
        ${extraNote}
      `;
    }
    if (targetStatus === "needs_further_review") {
      if (lblEl) lblEl.textContent = "Reason (required)";
      if (chipsEl) {
        chipsEl.innerHTML = presetReasons
          .map((r) => `<button type="button" class="chip chip-neutral fb-preset-chip" data-preset="${esc(r)}">${esc(r)}</button>`)
          .join("");
        chipsEl.classList.remove("hidden");
        chipsEl.querySelectorAll("[data-preset]").forEach((c) => {
          c.addEventListener("click", () => {
            if (ta) ta.value = c.getAttribute("data-preset");
          });
        });
      }
      if (confirmBtn) confirmBtn.textContent = "Move to Needs Further Review";
    } else {
      if (lblEl) lblEl.textContent = "Review note (optional)";
      if (chipsEl) {
        chipsEl.classList.add("hidden");
        chipsEl.innerHTML = "";
      }
      if (confirmBtn) {
        confirmBtn.textContent =
          targetStatus === "approved"
            ? "Confirm Approve"
            : targetStatus === "rejected"
            ? "Confirm Reject"
            : "Confirm Reopen";
      }
    }
    openModal("feedbackActionModal");
  }

  async function submitActionModal() {
    if (!pendingAction) return;
    const sess = getAdminSession();
    const errEl = document.getElementById("fbActionError");
    const ta = document.getElementById("fbReasonTextarea");
    const confirmBtn = document.getElementById("fbActionConfirmBtn");
    const reason = ta ? ta.value.trim() : "";

    if (!sess) {
      closeModal("feedbackActionModal");
      openModal("adminLoginModal");
      return;
    }
    if (pendingAction.targetStatus === "needs_further_review" && !reason) {
      if (errEl) {
        errEl.innerHTML = `<span>⚠️</span><span>Please select or enter a reason for Needs Further Review.</span>`;
        errEl.classList.remove("hidden");
      }
      return;
    }

    if (confirmBtn) confirmBtn.disabled = true;
    try {
      const res = await fetch(`${window.API_BASE || ""}/api/feedback/${pendingAction.id}`, {
        method: "PATCH",
        headers: {
          "Content-Type": "application/json",
          "X-Admin-Token": sess.token,
          "X-Admin-Name": sess.name,
        },
        body: JSON.stringify({
          status: pendingAction.targetStatus,
          reason,
          admin_name: sess.name,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.status === 401) {
        clearAdminSession();
        renderAdminBar();
        throw new Error(data.error || "Admin session expired or invalid.");
      }
      if (!res.ok) throw new Error(data.error || "Failed to update feedback status.");
      closeModal("feedbackActionModal");
      pendingAction = null;
      showFeedbackAlert(
        `Feedback #${data.item.id} updated to ${STATUS_LABELS[data.item.status] || data.item.status}. Audit log recorded.`
      );
      loadFeedbackQueue();
    } catch (err) {
      if (errEl) {
        errEl.innerHTML = `<span>⚠️</span><span>${esc(err.message)}</span>`;
        errEl.classList.remove("hidden");
      }
    } finally {
      if (confirmBtn) confirmBtn.disabled = false;
    }
  }

  async function openAuditModal(feedbackId) {
    const content = document.getElementById("fbAuditContent");
    if (!content) return;
    content.innerHTML = `<p class="panel-subtitle-sm">Loading audit trail...</p>`;
    openModal("feedbackAuditModal");
    try {
      const res = await fetch(`${window.API_BASE || ""}/api/feedback/${feedbackId}/audit`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Unable to load audit log.");
      const f = data.feedback;
      const confPct =
        typeof f.predicted_confidence === "number"
          ? `${(f.predicted_confidence * 100).toFixed(1)}%`
          : "—";
      const timelineHtml = (data.audit_log || [])
        .map(
          (entry) => `
          <div class="audit-entry">
            <div class="audit-top">
              <span class="spam-pill st-${esc(entry.new_status)}">${entry.old_status ? `${esc(entry.old_status.replace(/_/g, " "))} → ` : ""}${esc(entry.new_status.replace(/_/g, " "))}</span>
              <span class="audit-who">By <strong>${esc(entry.changed_by)}</strong></span>
              <span class="audit-when">${esc(fmtTs(entry.changed_at))}</span>
            </div>
            <div class="audit-reason">${esc(entry.reason || "No reason provided.")}</div>
          </div>`
        )
        .join("");

      content.innerHTML = `
        <div class="modal-summary-box" style="margin-bottom:14px;">
          <div><strong>Record #${f.id}</strong> • Current status: <span class="spam-pill st-${esc(f.status)}">${esc(STATUS_LABELS[f.status] || f.status)}</span></div>
          <div class="modal-excerpt">“${esc(f.text)}”</div>
          <div class="history-full-meta">
            Language: <strong>${esc(f.language)}</strong> •
            Original ML prediction: <strong>${esc(f.predicted_sentiment)}</strong> (${confPct}) •
            User suggestion: <strong>${esc(f.corrected_sentiment)}</strong>
          </div>
          ${f.notes ? `<div class="history-full-meta">Original user note: ${esc(f.notes)}</div>` : ""}
        </div>
        <h4 class="card-label" style="margin-bottom:8px;">Complete Status Change History</h4>
        <div class="audit-timeline">${timelineHtml}</div>
      `;
    } catch (err) {
      content.innerHTML = `<div class="alert alert-error"><span>⚠️</span><span>${esc(err.message)}</span></div>`;
    }
  }

  async function refreshFeedbackBadge() {
    try {
      const res = await fetch(`${window.API_BASE || ""}/api/feedback`);
      const data = await res.json();
      const badge = document.getElementById("feedbackCountBadge");
      if (badge && data.counts) {
        const activeCount = (data.counts.pending || 0) + (data.counts.needs_further_review || 0);
        badge.textContent = String(activeCount);
      }
    } catch {}
  }

  async function loadFeedbackQueue() {
    renderAdminBar();
    const listEl = document.getElementById("feedbackQueueList");
    const countsEl = document.getElementById("feedbackCountsRow");
    const nfrSec = document.getElementById("needsReviewSection");
    const nfrList = document.getElementById("needsReviewList");
    const nfrBadge = document.getElementById("nfrSectionBadge");
    if (!listEl) return;

    const isAdmin = Boolean(getAdminSession());
    try {
      // Always fetch full list so KPI counts & dedicated Needs Further Review section stay accurate
      const res = await fetch(`${window.API_BASE || ""}/api/feedback`);
      const data = await res.json();
      if (Array.isArray(data.preset_reasons) && data.preset_reasons.length) {
        presetReasons = data.preset_reasons;
      }
      const c = data.counts || {
        total: 0,
        pending: 0,
        needs_further_review: 0,
        approved: 0,
        rejected: 0,
      };
      if (countsEl) {
        countsEl.innerHTML = `
          <div class="card kpi-card"><span class="kpi-label">Total Feedback</span><strong class="kpi-value">${c.total}</strong></div>
          <div class="card kpi-card"><span class="kpi-label">Pending Review</span><strong class="kpi-value txt-neu">${c.pending}</strong></div>
          <div class="card kpi-card kpi-nfr"><span class="kpi-label">Needs Further Review</span><strong class="kpi-value txt-warn">${c.needs_further_review}</strong></div>
          <div class="card kpi-card kpi-pos"><span class="kpi-label">Approved</span><strong class="kpi-value">${c.approved}</strong></div>
          <div class="card kpi-card kpi-neg"><span class="kpi-label">Rejected</span><strong class="kpi-value">${c.rejected}</strong></div>
        `;
      }
      const badge = document.getElementById("feedbackCountBadge");
      if (badge) badge.textContent = String((c.pending || 0) + (c.needs_further_review || 0));

      const allItems = data.items || [];
      cachedItemsById = new Map(allItems.map((it) => [it.id, it]));

      // Dedicated Needs Further Review section (always visible whenever >= 1 record exists)
      const nfrItems = allItems.filter((it) => it.status === "needs_further_review");
      if (nfrSec && nfrList) {
        if (nfrItems.length > 0) {
          nfrSec.classList.remove("hidden");
          if (nfrBadge) nfrBadge.textContent = String(nfrItems.length);
          nfrList.innerHTML = nfrItems.map((it) => renderFeedbackCard(it, isAdmin)).join("");
          wireFeedbackCardButtons(nfrList);
        } else {
          nfrSec.classList.add("hidden");
        }
      }

      const filtered =
        feedbackFilter === "all"
          ? allItems
          : allItems.filter((it) => it.status === feedbackFilter);

      if (!filtered.length) {
        listEl.innerHTML = `<p class="empty-state">No feedback items match this filter.</p>`;
        return;
      }
      listEl.innerHTML = filtered.map((it) => renderFeedbackCard(it, isAdmin)).join("");
      wireFeedbackCardButtons(listEl);
    } catch {
      listEl.innerHTML = `<p class="empty-state">Unable to load feedback queue.</p>`;
    }
  }

  // ==================== MODEL DRIFT MONITORING ====================
  function renderDistCompareBars(obj) {
    return (obj.labels || [])
      .map((lbl, i) => {
        const base = obj.baseline_pcts[i] || 0;
        const rec = obj.recent_pcts[i] || 0;
        return `
          <div class="drift-pair">
            <div class="bar-meta"><span style="text-transform:capitalize;">${esc(lbl)}</span><span class="bar-value">Base ${base}% • Recent ${rec}%</span></div>
            <div class="bar-track" style="margin-bottom:3px;"><div class="bar-fill" style="width:${base}%;background:#94a3b8;"></div></div>
            <div class="bar-track"><div class="bar-fill" style="width:${rec}%;background:#0d9488;"></div></div>
          </div>`;
      })
      .join("");
  }

  async function loadDriftReport() {
    const out = document.getElementById("driftReportWrap");
    if (!out) return;
    const win = Number((document.getElementById("driftWindowSelect") || {}).value || 200);
    try {
      const res = await fetch(`${window.API_BASE || ""}/api/drift?window=${win}`);
      const d = await res.json();
      const m = d.metrics;
      const stMap = {
        healthy: "Healthy",
        watch: "Watch — Moderate Shift",
        drift: "Drift Detected",
        insufficient_data: "Collecting Data",
      };
      const alertsHtml = (d.alerts || [])
        .map(
          (a) =>
            `<div class="alert alert-${a.level === "alert" ? "error" : a.level === "warn" ? "warning" : a.level === "ok" ? "success" : "info"}" style="margin-bottom:10px;"><div><strong>${esc(a.title)}:</strong> ${esc(a.detail)}</div></div>`
        )
        .join("");

      out.innerHTML = `
        <div class="dash-kpi-grid" style="margin-bottom:16px;">
          <div class="card kpi-card"><span class="kpi-label">Overall Status</span><strong class="kpi-value" style="font-size:1.25rem;">${esc(stMap[d.overall_status] || d.overall_status)}</strong><span class="kpi-sub">${d.events_analyzed} recent / ${d.baseline_samples} baseline</span></div>
          <div class="card kpi-card"><span class="kpi-label">Sentiment PSI</span><strong class="kpi-value">${m.sentiment_drift.psi.toFixed(3)}</strong><span class="kpi-sub">JS div: ${m.sentiment_drift.js_divergence.toFixed(3)} • &lt;0.10 healthy</span></div>
          <div class="card kpi-card"><span class="kpi-label">Language PSI</span><strong class="kpi-value">${m.language_drift.psi.toFixed(3)}</strong><span class="kpi-sub">JS div: ${m.language_drift.js_divergence.toFixed(3)} • &lt;0.10 healthy</span></div>
          <div class="card kpi-card"><span class="kpi-label">Unseen Vocab (OOV)</span><strong class="kpi-value">${m.vocabulary_oov.mean_oov_rate_pct}%</strong><span class="kpi-sub">Words unknown to model • Low-conf: ${m.confidence.low_confidence_rate_pct}%</span></div>
        </div>
        <p class="metric-hint" style="margin:-6px 0 14px;">Plain-English guide: <strong>PSI</strong> measures how much incoming traffic shifted vs. training (<em>&lt;0.10 healthy, 0.10–0.25 watch, &gt;0.25 drift</em>). <strong>OOV</strong> is the % of words never seen during training.</p>
        ${alertsHtml}
        <div class="charts-grid">
          <div class="card chart-card">
            <h3 class="card-heading">Sentiment Mix: Baseline vs Recent</h3>
            <p class="panel-subtitle-sm">Gray = Training Baseline • Teal = Recent Live Traffic</p>
            <div class="dist-bars">${renderDistCompareBars(m.sentiment_drift)}</div>
          </div>
          <div class="card chart-card">
            <h3 class="card-heading">Language Mix: Baseline vs Recent</h3>
            <p class="panel-subtitle-sm">Gray = Training Baseline • Teal = Recent Live Traffic</p>
            <div class="dist-bars">${renderDistCompareBars(m.language_drift)}</div>
          </div>
        </div>
        <div class="card info-card" style="margin-top:16px;">
          <h3 class="card-heading">Safety &amp; Sarcasm Signals</h3>
          <div class="qual-kpi-row">
            <div><span>Baseline Offensive</span><strong>${m.safety_and_sarcasm.baseline_offensive_pct}%</strong></div>
            <div><span>Recent Offensive</span><strong>${m.safety_and_sarcasm.recent_offensive_pct}%</strong></div>
            <div><span>Recent Likely Sarcasm</span><strong>${m.safety_and_sarcasm.recent_sarcasm_pct}%</strong></div>
            <div><span>Mean Confidence</span><strong>${m.confidence.mean_confidence_pct}%</strong></div>
          </div>
        </div>
      `;
    } catch {
      out.innerHTML = `<div class="alert alert-error"><span>⚠️</span><span>Unable to load drift monitoring report.</span></div>`;
    }
  }

  window.loadFeedbackQueue = loadFeedbackQueue;
  window.loadDriftReport = loadDriftReport;
  window.refreshFeedbackBadge = refreshFeedbackBadge;

  document.addEventListener("DOMContentLoaded", () => {
    refreshFeedbackBadge();
    renderAdminBar();
    if (window.location.hash === "#feedback") loadFeedbackQueue();
    if (window.location.hash === "#drift") loadDriftReport();

    const filterBar = document.getElementById("feedbackFilterBar");
    if (filterBar) {
      filterBar.addEventListener("click", (e) => {
        const b = e.target.closest("[data-fb-filter]");
        if (!b) return;
        feedbackFilter = b.getAttribute("data-fb-filter");
        filterBar.querySelectorAll(".lang-pill").forEach((x) => x.classList.toggle("active", x === b));
        loadFeedbackQueue();
      });
    }

    // Modal close buttons & backdrop/Escape
    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => closeModal(btn.getAttribute("data-close-modal")));
    });
    document.querySelectorAll(".modal-overlay").forEach((overlay) => {
      overlay.addEventListener("click", (e) => {
        if (e.target === overlay) overlay.classList.add("hidden");
      });
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        document.querySelectorAll(".modal-overlay").forEach((ov) => ov.classList.add("hidden"));
      }
    });

    // Admin login submit
    const adminSubmit = document.getElementById("adminLoginSubmitBtn");
    if (adminSubmit) {
      adminSubmit.addEventListener("click", async () => {
        const name = (document.getElementById("adminNameInput") || {}).value.trim() || "Admin";
        const token = (document.getElementById("adminTokenInput") || {}).value.trim();
        const errEl = document.getElementById("adminLoginError");
        if (errEl) errEl.classList.add("hidden");
        if (!token) {
          if (errEl) {
            errEl.innerHTML = `<span>⚠️</span><span>Please enter the admin token.</span>`;
            errEl.classList.remove("hidden");
          }
          return;
        }
        adminSubmit.disabled = true;
        try {
          const res = await fetch(`${window.API_BASE || ""}/api/admin/verify`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ token, admin_name: name }),
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok || !data.authorized) throw new Error(data.error || "Invalid admin token.");
          setAdminSession(token, data.admin_name || name);
          const tokInput = document.getElementById("adminTokenInput");
          if (tokInput) tokInput.value = "";
          closeModal("adminLoginModal");
          renderAdminBar();
          loadFeedbackQueue();
          showFeedbackAlert(`Signed in as Admin (${data.admin_name || name}). Status controls unlocked.`);
        } catch (err) {
          if (errEl) {
            errEl.innerHTML = `<span>⚠️</span><span>${esc(err.message)}</span>`;
            errEl.classList.remove("hidden");
          }
        } finally {
          adminSubmit.disabled = false;
        }
      });
    }

    const fbConfirm = document.getElementById("fbActionConfirmBtn");
    if (fbConfirm) fbConfirm.addEventListener("click", submitActionModal);

    const exportBtn = document.getElementById("exportApprovedFeedbackBtn");
    if (exportBtn) {
      exportBtn.addEventListener("click", async () => {
        const sess = getAdminSession();
        if (!sess) {
          openModal("adminLoginModal");
          showFeedbackAlert("Admin sign-in is required to export approved retraining data.", "info");
          return;
        }
        try {
          const res = await fetch(`${window.API_BASE || ""}/api/feedback/export`, {
            headers: { "X-Admin-Token": sess.token, "X-Admin-Name": sess.name },
          });
          if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.error || "Export failed.");
          }
          const blob = await res.blob();
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = "approved_feedback_for_retraining.csv";
          document.body.appendChild(a);
          a.click();
          a.remove();
          URL.revokeObjectURL(url);
        } catch (err) {
          showFeedbackAlert(err.message, "error");
        }
      });
    }

    const winSel = document.getElementById("driftWindowSelect");
    if (winSel) winSel.addEventListener("change", loadDriftReport);
    const refDrift = document.getElementById("refreshDriftBtn");
    if (refDrift) refDrift.addEventListener("click", loadDriftReport);
  });
})();
