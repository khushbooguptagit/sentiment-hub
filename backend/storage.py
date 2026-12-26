"""Local SQLite persistence for Human Feedback Loop, Drift Monitoring, and Model Lab.

Uses Python standard library `sqlite3` (zero external dependencies, 100% private & local).
Production models are NEVER automatically retrained from unverified feedback.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Use writable /tmp on Vercel serverless (or custom PLATFORM_DB_PATH) while keeping local backend/platform.db
_CUSTOM_DB_PATH = (os.getenv("PLATFORM_DB_PATH") or "").strip()
if _CUSTOM_DB_PATH:
    DB_PATH = Path(_CUSTOM_DB_PATH)
elif os.getenv("VERCEL") or os.getenv("VERCEL_ENV"):
    DB_PATH = Path("/tmp/platform.db")
else:
    DB_PATH = Path(__file__).resolve().parent / "platform.db"
_DB_LOCK = threading.Lock()
VALID_SENTIMENTS = {"positive", "neutral", "negative"}
VALID_EMOTIONS = {"", "happy", "sad", "angry", "fear", "excited", "disgust", "surprise", "neutral"}
VALID_FEEDBACK_STATUSES = {"pending", "needs_further_review", "approved", "rejected"}
PRESET_REVIEW_REASONS = (
    "Ambiguous input text.",
    "Mixed sentiment or emotions.",
    "Insufficient context.",
    "Uncertain correct label.",
    "Conflicting feedback.",
)


class DuplicateFeedbackError(ValueError):
    """Raised when an identical open feedback entry already exists."""

    def __init__(self, message: str, existing_id: int | None = None) -> None:
        super().__init__(message)
        self.existing_id = existing_id


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'english',
                    predicted_sentiment TEXT NOT NULL,
                    predicted_confidence REAL NOT NULL DEFAULT 0.0,
                    predicted_emotion TEXT NOT NULL DEFAULT '',
                    predicted_emotion_confidence REAL NOT NULL DEFAULT 0.0,
                    corrected_sentiment TEXT NOT NULL,
                    corrected_emotion TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    review_reason TEXT NOT NULL DEFAULT '',
                    reviewed_by TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS feedback_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    feedback_id INTEGER NOT NULL,
                    old_status TEXT,
                    new_status TEXT NOT NULL,
                    changed_by TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    changed_at TEXT NOT NULL,
                    FOREIGN KEY (feedback_id) REFERENCES feedback(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS prediction_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sentiment TEXT NOT NULL,
                    language TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    word_count INTEGER NOT NULL,
                    oov_rate REAL NOT NULL DEFAULT 0.0,
                    is_offensive INTEGER NOT NULL DEFAULT 0,
                    sarcasm_status TEXT NOT NULL DEFAULT 'unlikely',
                    source TEXT NOT NULL DEFAULT 'single',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_lab_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_name TEXT NOT NULL,
                    cv_folds INTEGER NOT NULL,
                    results_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Non-destructive schema migration for existing feedback tables
            existing_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(feedback)").fetchall()
            }
            if "review_reason" not in existing_cols:
                conn.execute("ALTER TABLE feedback ADD COLUMN review_reason TEXT NOT NULL DEFAULT ''")
            if "reviewed_by" not in existing_cols:
                conn.execute("ALTER TABLE feedback ADD COLUMN reviewed_by TEXT NOT NULL DEFAULT ''")
            if "predicted_emotion" not in existing_cols:
                conn.execute("ALTER TABLE feedback ADD COLUMN predicted_emotion TEXT NOT NULL DEFAULT ''")
            if "predicted_emotion_confidence" not in existing_cols:
                conn.execute("ALTER TABLE feedback ADD COLUMN predicted_emotion_confidence REAL NOT NULL DEFAULT 0.0")
            if "corrected_emotion" not in existing_cols:
                conn.execute("ALTER TABLE feedback ADD COLUMN corrected_emotion TEXT NOT NULL DEFAULT ''")

            # Backfill initial audit log rows ONLY for pre-existing records lacking any audit entry
            existing_fb = conn.execute(
                "SELECT id, status, notes, created_at, reviewed_at FROM feedback "
                "WHERE id NOT IN (SELECT DISTINCT feedback_id FROM feedback_audit_log)"
            ).fetchall()
            for r in existing_fb:
                conn.execute(
                    """
                    INSERT INTO feedback_audit_log (feedback_id, old_status, new_status, changed_by, reason, changed_at)
                    VALUES (?, NULL, 'pending', 'user', ?, ?)
                    """,
                    (
                        int(r["id"]),
                        str(r["notes"] or "Initial user submission (pre-audit migration)"),
                        str(r["created_at"]),
                    ),
                )
                st = str(r["status"] or "pending")
                if st != "pending":
                    conn.execute(
                        """
                        INSERT INTO feedback_audit_log (feedback_id, old_status, new_status, changed_by, reason, changed_at)
                        VALUES (?, 'pending', ?, 'legacy_admin', 'Existing status preserved during migration', ?)
                        """,
                        (int(r["id"]), st, str(r["reviewed_at"] or r["created_at"])),
                    )
            conn.commit()
        finally:
            conn.close()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ==================== HUMAN FEEDBACK LOOP ====================
def add_feedback(
    text: str,
    predicted_sentiment: str,
    corrected_sentiment: str,
    language: str = "english",
    predicted_confidence: float = 0.0,
    predicted_emotion: str = "",
    predicted_emotion_confidence: float = 0.0,
    corrected_emotion: str = "",
    notes: str = "",
) -> dict[str, Any]:
    pred = str(predicted_sentiment or "").strip().lower()
    corr = str(corrected_sentiment or "").strip().lower()
    pred_emo = str(predicted_emotion or "").strip().lower()
    corr_emo = str(corrected_emotion or "").strip().lower()

    if corr not in VALID_SENTIMENTS:
        raise ValueError("Suggested sentiment must be 'positive', 'neutral', or 'negative'.")
    if pred not in VALID_SENTIMENTS:
        raise ValueError("Original predicted sentiment must be 'positive', 'neutral', or 'negative'.")
    if pred_emo not in VALID_EMOTIONS:
        pred_emo = ""
    if corr_emo not in VALID_EMOTIONS:
        raise ValueError(
            "Suggested emotion must be one of: happy, sad, angry, fear, excited, disgust, surprise, neutral (or blank)."
        )

    clean_txt = str(text or "").strip()[:5000]
    if not clean_txt:
        raise ValueError("Feedback text cannot be empty.")
    norm_key = " ".join(clean_txt.lower().split())

    now = _utc_now()
    with _DB_LOCK:
        conn = _connect()
        try:
            # Prevent duplicate open feedback submissions for the exact same text & correction
            open_rows = conn.execute(
                """
                SELECT id, text, predicted_sentiment, corrected_sentiment, corrected_emotion
                FROM feedback
                WHERE status IN ('pending', 'needs_further_review')
                """
            ).fetchall()
            for r in open_rows:
                existing_key = " ".join(str(r["text"] or "").lower().split())
                if (
                    existing_key == norm_key
                    and str(r["predicted_sentiment"]).lower() == pred
                    and str(r["corrected_sentiment"]).lower() == corr
                    and str(r["corrected_emotion"] or "").lower() == corr_emo
                ):
                    raise DuplicateFeedbackError(
                        f"Identical feedback is already open for review (Feedback #{r['id']}).",
                        existing_id=int(r["id"]),
                    )

            cur = conn.execute(
                """
                INSERT INTO feedback
                (text, language, predicted_sentiment, predicted_confidence, predicted_emotion, predicted_emotion_confidence,
                 corrected_sentiment, corrected_emotion, notes, status, review_reason, reviewed_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', '', '', ?)
                """,
                (
                    clean_txt,
                    str(language or "english").strip().lower(),
                    pred,
                    float(predicted_confidence or 0.0),
                    pred_emo,
                    float(predicted_emotion_confidence or 0.0),
                    corr,
                    corr_emo,
                    str(notes or "").strip()[:500],
                    now,
                ),
            )
            fb_id = int(cur.lastrowid)
            conn.execute(
                """
                INSERT INTO feedback_audit_log (feedback_id, old_status, new_status, changed_by, reason, changed_at)
                VALUES (?, NULL, 'pending', 'user', ?, ?)
                """,
                (fb_id, str(notes or "").strip()[:500] or "User submitted label correction", now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM feedback WHERE id = ?", (fb_id,)).fetchone()
            out = dict(row) if row else {}
            out["audit_count"] = 1
            return out
        finally:
            conn.close()


def list_feedback(status: str | None = None, limit: int = 200) -> dict[str, Any]:
    lim = max(1, min(int(limit), 500))
    with _DB_LOCK:
        conn = _connect()
        try:
            if status and status.lower() in VALID_FEEDBACK_STATUSES:
                rows = conn.execute(
                    """
                    SELECT f.*,
                           (SELECT COUNT(*) FROM feedback_audit_log a WHERE a.feedback_id = f.id) AS audit_count
                    FROM feedback f
                    WHERE f.status = ?
                    ORDER BY f.id DESC LIMIT ?
                    """,
                    (status.lower(), lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT f.*,
                           (SELECT COUNT(*) FROM feedback_audit_log a WHERE a.feedback_id = f.id) AS audit_count
                    FROM feedback f
                    ORDER BY f.id DESC LIMIT ?
                    """,
                    (lim,),
                ).fetchall()
            counts_rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM feedback GROUP BY status"
            ).fetchall()
            counts = {
                "pending": 0,
                "needs_further_review": 0,
                "approved": 0,
                "rejected": 0,
            }
            for cr in counts_rows:
                key = str(cr["status"])
                if key in counts:
                    counts[key] = int(cr["cnt"])
            counts["total"] = sum(counts.values())
            return {
                "counts": counts,
                "preset_reasons": list(PRESET_REVIEW_REASONS),
                "items": [dict(r) for r in rows],
            }
        finally:
            conn.close()


def update_feedback_status(
    feedback_id: int,
    new_status: str,
    changed_by: str = "Admin",
    reason: str = "",
) -> dict[str, Any] | None:
    st = str(new_status or "").strip().lower()
    if st not in VALID_FEEDBACK_STATUSES:
        raise ValueError(
            "Status must be 'pending', 'needs_further_review', 'approved', or 'rejected'."
        )
    clean_reason = str(reason or "").strip()[:500]
    if st == "needs_further_review" and not clean_reason:
        raise ValueError(
            "A reason is required when marking a record as 'Needs Further Review'."
        )
    actor = str(changed_by or "Admin").strip()[:60] or "Admin"
    now = _utc_now()
    with _DB_LOCK:
        conn = _connect()
        try:
            current = conn.execute("SELECT * FROM feedback WHERE id = ?", (int(feedback_id),)).fetchone()
            if current is None:
                return None
            old_status = str(current["status"])
            audit_reason = clean_reason or (
                "Reopened for review" if st == "pending" else f"Marked as {st.replace('_', ' ')}"
            )
            # Preserve text, predicted_sentiment, predicted_confidence, corrected_sentiment, and original user notes!
            conn.execute(
                """
                UPDATE feedback
                SET status = ?, review_reason = ?, reviewed_by = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (st, audit_reason, actor, now, int(feedback_id)),
            )
            conn.execute(
                """
                INSERT INTO feedback_audit_log (feedback_id, old_status, new_status, changed_by, reason, changed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (int(feedback_id), old_status, st, actor, audit_reason, now),
            )
            conn.commit()
            row = conn.execute(
                """
                SELECT f.*,
                       (SELECT COUNT(*) FROM feedback_audit_log a WHERE a.feedback_id = f.id) AS audit_count
                FROM feedback f WHERE f.id = ?
                """,
                (int(feedback_id),),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()


def get_feedback_audit_log(feedback_id: int) -> dict[str, Any] | None:
    with _DB_LOCK:
        conn = _connect()
        try:
            fb = conn.execute("SELECT * FROM feedback WHERE id = ?", (int(feedback_id),)).fetchone()
            if fb is None:
                return None
            logs = conn.execute(
                """
                SELECT id, feedback_id, old_status, new_status, changed_by, reason, changed_at
                FROM feedback_audit_log
                WHERE feedback_id = ?
                ORDER BY id ASC
                """,
                (int(feedback_id),),
            ).fetchall()
            return {"feedback": dict(fb), "audit_log": [dict(r) for r in logs]}
        finally:
            conn.close()


def get_approved_feedback() -> list[dict[str, Any]]:
    """Return ONLY explicitly approved, validated, deduplicated feedback records."""
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT id, text, language, predicted_sentiment, predicted_confidence,
                       predicted_emotion, corrected_sentiment, corrected_emotion,
                       notes, reviewed_by, created_at, reviewed_at
                FROM feedback
                WHERE status = 'approved'
                ORDER BY id ASC
                """
            ).fetchall()
            validated: list[dict[str, Any]] = []
            seen_texts: set[str] = set()
            for r in rows:
                d = dict(r)
                txt = str(d.get("text") or "").strip()
                corr_s = str(d.get("corrected_sentiment") or "").strip().lower()
                corr_e = str(d.get("corrected_emotion") or "").strip().lower()
                if not txt or corr_s not in VALID_SENTIMENTS or corr_e not in VALID_EMOTIONS:
                    continue
                norm = " ".join(txt.lower().split())
                if norm in seen_texts:
                    continue
                seen_texts.add(norm)
                validated.append(d)
            return validated
        finally:
            conn.close()


# ==================== DRIFT MONITORING EVENTS ====================
def record_prediction_event(
    sentiment: str,
    language: str,
    confidence: float,
    word_count: int,
    oov_rate: float = 0.0,
    is_offensive: bool = False,
    sarcasm_status: str = "unlikely",
    source: str = "single",
) -> None:
    now = _utc_now()
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO prediction_events
                (sentiment, language, confidence, word_count, oov_rate, is_offensive, sarcasm_status, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(sentiment or "neutral").lower(),
                    str(language or "english").lower(),
                    float(confidence or 0.0),
                    int(word_count or 0),
                    float(max(0.0, min(1.0, oov_rate))),
                    1 if is_offensive else 0,
                    str(sarcasm_status or "unlikely"),
                    str(source or "single"),
                    now,
                ),
            )
            # Keep last 5,000 events so SQLite stays tiny
            conn.execute(
                "DELETE FROM prediction_events WHERE id NOT IN "
                "(SELECT id FROM prediction_events ORDER BY id DESC LIMIT 5000)"
            )
            conn.commit()
        finally:
            conn.close()


def get_recent_prediction_events(limit: int = 500) -> list[dict[str, Any]]:
    lim = max(1, min(int(limit), 5000))
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                "SELECT * FROM prediction_events ORDER BY id DESC LIMIT ?", (lim,)
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


# ==================== MODEL LAB HISTORY ====================
def save_model_lab_run(run_name: str, cv_folds: int, results: dict[str, Any]) -> dict[str, Any]:
    now = _utc_now()
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.execute(
                "INSERT INTO model_lab_runs (run_name, cv_folds, results_json, created_at) VALUES (?, ?, ?, ?)",
                (str(run_name or "Experiment").strip()[:80], int(cv_folds), json.dumps(results), now),
            )
            conn.execute(
                "DELETE FROM model_lab_runs WHERE id NOT IN "
                "(SELECT id FROM model_lab_runs ORDER BY id DESC LIMIT 20)"
            )
            conn.commit()
            return {"id": int(cur.lastrowid), "run_name": run_name, "cv_folds": int(cv_folds), "created_at": now}
        finally:
            conn.close()


def list_model_lab_runs(limit: int = 10) -> list[dict[str, Any]]:
    lim = max(1, min(int(limit), 20))
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                "SELECT id, run_name, cv_folds, results_json, created_at FROM model_lab_runs ORDER BY id DESC LIMIT ?",
                (lim,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                try:
                    parsed = json.loads(r["results_json"])
                except Exception:
                    parsed = {}
                out.append(
                    {
                        "id": int(r["id"]),
                        "run_name": r["run_name"],
                        "cv_folds": int(r["cv_folds"]),
                        "created_at": r["created_at"],
                        "results": parsed,
                    }
                )
            return out
        finally:
            conn.close()


init_db()
