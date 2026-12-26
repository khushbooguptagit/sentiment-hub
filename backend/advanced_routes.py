"""Flask Blueprint housing all advanced Sentiment Analyzer platform APIs.

Endpoints:
- POST /api/explain           -> LIME perturbation local surrogate explanation
- POST /api/compare           -> Compare two texts, two review sets, or two CSV datasets
- POST /api/inspect-csv       -> Dataset Quality Inspector pre-analysis audit
- POST /api/topics            -> Topic & trend discovery (NMF)
- POST /api/spam-check        -> Review spam & duplicate detection
- GET  /api/calibration       -> Confidence calibration metrics & reliability curves
- GET  /api/model-lab/catalog -> Available algorithms for fair comparison
- GET  /api/model-lab/runs    -> Recent saved Model Lab runs
- POST /api/model-lab/run     -> Execute live fair model comparison on real dataset
- POST /api/feedback          -> Submit user correction to Human Feedback Loop
- GET  /api/feedback          -> List feedback queue + counts
- PATCH /api/feedback/<id>    -> Approve or reject a feedback record
- GET  /api/feedback/export   -> Export approved feedback CSV for future retraining
- GET  /api/drift             -> Model Drift Monitoring report (PSI / JS / OOV)
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from typing import Any, Callable

from flask import Blueprint, Response, jsonify, request

from admin_auth import require_admin_request, sanitize_admin_name, verify_admin_token
from calibration_report import compute_calibration_report
from csv_utils import CsvValidationError, detect_text_column, parse_csv_rows, validate_filename_and_mime
from drift_monitor import compute_drift_report
from model_lab import get_lab_catalog, run_model_lab
from quality_inspector import inspect_csv_quality
from spam_detector import detect_spam_reviews
from storage import (
    DuplicateFeedbackError,
    add_feedback,
    get_approved_feedback,
    get_feedback_audit_log,
    list_feedback,
    list_model_lab_runs,
    save_model_lab_run,
    update_feedback_status,
)
from topic_discovery import discover_topics
from xai_explainer import explain_with_lime

MAX_COMPARE_CSV_BYTES = 5 * 1024 * 1024
MAX_COMPARE_ROWS = 500


def create_advanced_blueprint(
    get_runtime: Callable[[], dict[str, Any]],
    analyze_fn: Callable[..., dict[str, Any]],
) -> Blueprint:
    bp = Blueprint("advanced_bp", __name__)

    # -------------------- 1. LIME XAI --------------------
    @bp.route("/api/explain", methods=["POST"])
    def explain_text():
        rt = get_runtime()
        if rt["model"] is None or rt["vectorizer"] is None:
            return jsonify({"error": rt["load_error"] or "Models not loaded."}), 503
        if not request.is_json:
            return jsonify({"error": "Request body must be valid JSON."}), 400
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text") or "").strip()
        target = payload.get("target_sentiment")
        try:
            num_samples = int(payload.get("num_samples") or 200)
        except (TypeError, ValueError):
            num_samples = 200
        try:
            result = explain_with_lime(
                text=text,
                vectorizer=rt["vectorizer"],
                model=rt["model"],
                target_class=str(target) if target else None,
                num_samples=num_samples,
            )
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Explanation failed: {exc}"}), 500

    # -------------------- 2. SENTIMENT COMPARISON --------------------
    def _summarize_records(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
        total = len(records)
        sent_c: Counter[str] = Counter(r["sentiment"] for r in records)
        emo_c: Counter[str] = Counter(r.get("emotion", "neutral") for r in records)
        lang_c: Counter[str] = Counter(r.get("language", "english") for r in records)
        pos_n = int(sent_c.get("positive", 0))
        neu_n = int(sent_c.get("neutral", 0))
        neg_n = int(sent_c.get("negative", 0))
        off_n = sum(1 for r in records if r.get("is_offensive"))
        avg_conf = round(sum(float(r.get("confidence", 0.0)) for r in records) / max(1, total) * 100, 1)
        pos_pct = round(pos_n / max(1, total) * 100, 1)
        neu_pct = round(neu_n / max(1, total) * 100, 1)
        neg_pct = round(neg_n / max(1, total) * 100, 1)
        net_score = round(pos_pct - neg_pct, 1)
        dominant = "positive" if pos_n >= max(neu_n, neg_n) else ("negative" if neg_n >= neu_n else "neutral")
        return {
            "label": label,
            "total": total,
            "dominant_sentiment": dominant,
            "avg_confidence_pct": avg_conf,
            "net_sentiment_score": net_score,
            "offensive_count": off_n,
            "counts": {"positive": pos_n, "neutral": neu_n, "negative": neg_n},
            "percentages": {"positive": pos_pct, "neutral": neu_pct, "negative": neg_pct},
            "emotions": dict(emo_c.most_common(5)),
            "languages": dict(lang_c),
            "sample_scores": records[0]["scores"] if total == 1 else None,
        }

    @bp.route("/api/compare", methods=["POST"])
    def compare_sentiments():
        rt = get_runtime()
        if rt["model"] is None or rt["vectorizer"] is None:
            return jsonify({"error": rt["load_error"] or "Models not loaded."}), 503

        # Multipart CSV comparison mode
        if request.content_type and "multipart/form-data" in request.content_type:
            mode = "csv"
            lang_hint = (request.form.get("language") or "auto").strip().lower()
            label_a = (request.form.get("label_a") or "Dataset A").strip()[:60]
            label_b = (request.form.get("label_b") or "Dataset B").strip()[:60]
            if "file_a" not in request.files or "file_b" not in request.files:
                return jsonify({"error": "Please upload both CSV files (Dataset A and Dataset B)."}), 400
            try:
                res_pair = []
                for key, lbl in (("file_a", label_a), ("file_b", label_b)):
                    f = request.files[key]
                    fname = validate_filename_and_mime(f.filename or "", f.mimetype)
                    raw = f.read()
                    if len(raw) > MAX_COMPARE_CSV_BYTES:
                        return jsonify({"error": f"'{fname}' exceeds the 5 MB limit."}), 413
                    cols, rows, _, _ = parse_csv_rows(raw)
                    tcol, _ = detect_text_column(cols, rows)
                    recs = []
                    for r in rows[:MAX_COMPARE_ROWS]:
                        txt = str(r.get(tcol, "") or "").strip()
                        if not txt:
                            continue
                        try:
                            recs.append(analyze_fn(txt[:5000], lang_hint, include_aspects=False))
                        except ValueError:
                            continue
                    if not recs:
                        return jsonify({"error": f"No valid text rows found in '{fname}' (column '{tcol}')."}), 400
                    res_pair.append(_summarize_records(recs, lbl or fname))
                sum_a, sum_b = res_pair[0], res_pair[1]
            except CsvValidationError as exc:
                return jsonify({"error": str(exc)}), 400
        else:
            if not request.is_json:
                return jsonify({"error": "Request body must be valid JSON or multipart CSV upload."}), 400
            payload = request.get_json(silent=True) or {}
            mode = str(payload.get("mode") or "text").strip().lower()
            lang_hint = str(payload.get("language") or "auto").strip().lower()
            label_a = str(payload.get("label_a") or ("Text A" if mode == "text" else "Product A")).strip()[:60]
            label_b = str(payload.get("label_b") or ("Text B" if mode == "text" else "Product B")).strip()[:60]
            raw_a = str(payload.get("text_a") or "").strip()
            raw_b = str(payload.get("text_b") or "").strip()
            if not raw_a or not raw_b:
                return jsonify({"error": "Please enter content for both Side A and Side B."}), 400

            try:
                if mode == "reviews":
                    lines_a = [ln.strip() for ln in raw_a.splitlines() if ln.strip()][:200]
                    lines_b = [ln.strip() for ln in raw_b.splitlines() if ln.strip()][:200]
                    recs_a = [analyze_fn(ln[:5000], lang_hint, include_aspects=False) for ln in lines_a]
                    recs_b = [analyze_fn(ln[:5000], lang_hint, include_aspects=False) for ln in lines_b]
                    sum_a = _summarize_records(recs_a, label_a)
                    sum_b = _summarize_records(recs_b, label_b)
                else:
                    rec_a = analyze_fn(raw_a[:5000], lang_hint, include_aspects=True)
                    rec_b = analyze_fn(raw_b[:5000], lang_hint, include_aspects=True)
                    sum_a = _summarize_records([rec_a], label_a)
                    sum_b = _summarize_records([rec_b], label_b)
                    sum_a["aspects"] = rec_a.get("aspects", [])
                    sum_b["aspects"] = rec_b.get("aspects", [])
                    sum_a["sarcasm"] = rec_a.get("sarcasm")
                    sum_b["sarcasm"] = rec_b.get("sarcasm")
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400

        # Compute key factual differences
        diff_pos = round(sum_a["percentages"]["positive"] - sum_b["percentages"]["positive"], 1)
        diff_neg = round(sum_a["percentages"]["negative"] - sum_b["percentages"]["negative"], 1)
        diff_net = round(sum_a["net_sentiment_score"] - sum_b["net_sentiment_score"], 1)
        if mode == "text" and sum_a.get("sample_scores") and sum_b.get("sample_scores"):
            diff_pos = round((sum_a["sample_scores"]["positive"] - sum_b["sample_scores"]["positive"]) * 100, 1)
            diff_neg = round((sum_a["sample_scores"]["negative"] - sum_b["sample_scores"]["negative"]) * 100, 1)

        if abs(diff_net) < 1.0 and mode != "text":
            winner = "Tie"
        elif diff_net > 0 or (mode == "text" and diff_pos > 0):
            winner = sum_a["label"]
        elif diff_net < 0 or (mode == "text" and diff_pos < 0):
            winner = sum_b["label"]
        else:
            winner = "Tie"

        highlights = [
            f"{sum_a['label']} vs {sum_b['label']} positive delta: {diff_pos:+.1f} percentage points.",
            f"{sum_a['label']} vs {sum_b['label']} negative delta: {diff_neg:+.1f} percentage points.",
            f"More positive overall: {winner}." if winner != "Tie" else "Both sides show closely matched overall sentiment.",
        ]

        return jsonify(
            {
                "mode": mode,
                "side_a": sum_a,
                "side_b": sum_b,
                "differences": {
                    "positive_delta_pct": diff_pos,
                    "negative_delta_pct": diff_neg,
                    "net_score_delta": diff_net,
                    "more_positive": winner,
                },
                "highlights": highlights,
            }
        )

    # -------------------- 3. DATASET QUALITY INSPECTOR --------------------
    @bp.route("/api/inspect-csv", methods=["POST"])
    def inspect_csv():
        if "file" not in request.files:
            return jsonify({"error": "No CSV file uploaded."}), 400
        uploaded = request.files["file"]
        requested_col = (request.form.get("column") or "").strip() or None
        try:
            fname = validate_filename_and_mime(uploaded.filename or "", uploaded.mimetype)
            raw = uploaded.read()
            if len(raw) > MAX_COMPARE_CSV_BYTES:
                return jsonify({"error": "CSV file exceeds the 5 MB limit."}), 413
            report = inspect_csv_quality(fname, raw, requested_column=requested_col)
            return jsonify(report)
        except CsvValidationError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Quality inspection failed: {exc}"}), 500

    # -------------------- 4. TOPIC DISCOVERY --------------------
    @bp.route("/api/topics", methods=["POST"])
    def topics_api():
        if not request.is_json:
            return jsonify({"error": "Request body must be valid JSON."}), 400
        payload = request.get_json(silent=True) or {}
        items = payload.get("items")
        if not isinstance(items, list):
            return jsonify({"error": "Field 'items' must be a list."}), 400
        n_topics = payload.get("n_topics")
        try:
            n_t = int(n_topics) if n_topics else None
        except (TypeError, ValueError):
            n_t = None
        return jsonify(discover_topics(items, n_topics=n_t))

    # -------------------- 5. REVIEW SPAM DETECTION --------------------
    @bp.route("/api/spam-check", methods=["POST"])
    def spam_check_api():
        if not request.is_json:
            return jsonify({"error": "Request body must be valid JSON."}), 400
        payload = request.get_json(silent=True) or {}
        items = payload.get("items")
        if not isinstance(items, list):
            return jsonify({"error": "Field 'items' must be a list."}), 400
        return jsonify(detect_spam_reviews(items))

    # -------------------- 6. CONFIDENCE CALIBRATION --------------------
    @bp.route("/api/calibration", methods=["GET"])
    def calibration_api():
        refresh = str(request.args.get("refresh") or "").lower() == "true"
        try:
            return jsonify(compute_calibration_report(force_refresh=refresh))
        except Exception as exc:
            return jsonify({"error": f"Calibration evaluation failed: {exc}"}), 500

    # -------------------- 7. MODEL COMPARISON LAB --------------------
    @bp.route("/api/model-lab/catalog", methods=["GET"])
    def model_lab_catalog():
        return jsonify({"models": get_lab_catalog()})

    @bp.route("/api/model-lab/runs", methods=["GET"])
    def model_lab_runs():
        return jsonify({"runs": list_model_lab_runs(limit=10)})

    @bp.route("/api/model-lab/run", methods=["POST"])
    def model_lab_run():
        payload = request.get_json(silent=True) or {}
        model_ids = payload.get("models") if isinstance(payload.get("models"), list) else None
        feature_mode = str(payload.get("feature_mode") or "hybrid").strip().lower()
        run_name = str(payload.get("run_name") or "Fair Benchmark Run").strip()[:80]
        try:
            cv_folds = int(payload.get("cv_folds") or 5)
        except (TypeError, ValueError):
            cv_folds = 5
        try:
            res = run_model_lab(model_ids=model_ids, cv_folds=cv_folds, feature_mode=feature_mode)
            meta = save_model_lab_run(run_name, res["cv_folds"], res)
            res["run_meta"] = meta
            return jsonify(res)
        except Exception as exc:
            return jsonify({"error": f"Model lab benchmark failed: {exc}"}), 500

    # -------------------- 8. HUMAN FEEDBACK LOOP & ADMIN REVIEW --------------------
    @bp.route("/api/admin/verify", methods=["POST"])
    def verify_admin():
        if not request.is_json:
            return jsonify({"error": "Request body must be valid JSON."}), 400
        payload = request.get_json(silent=True) or {}
        supplied = str(payload.get("token") or request.headers.get("X-Admin-Token") or "").strip()
        admin_name = sanitize_admin_name(payload.get("admin_name") or "Admin")
        if not verify_admin_token(supplied):
            return jsonify({"authorized": False, "error": "Invalid admin token."}), 401
        return jsonify({"authorized": True, "admin_name": admin_name})

    @bp.route("/api/feedback", methods=["POST"])
    def submit_feedback():
        if not request.is_json:
            return jsonify({"error": "Request body must be valid JSON."}), 400
        payload = request.get_json(silent=True) or {}
        try:
            saved = add_feedback(
                text=str(payload.get("text") or ""),
                predicted_sentiment=str(payload.get("predicted_sentiment") or ""),
                corrected_sentiment=str(payload.get("corrected_sentiment") or ""),
                language=str(payload.get("language") or "english"),
                predicted_confidence=float(payload.get("predicted_confidence") or 0.0),
                predicted_emotion=str(payload.get("predicted_emotion") or ""),
                predicted_emotion_confidence=float(payload.get("predicted_emotion_confidence") or 0.0),
                corrected_emotion=str(payload.get("corrected_emotion") or ""),
                notes=str(payload.get("notes") or ""),
            )
            return jsonify(
                {
                    "message": f"Feedback #{saved.get('id')} saved for admin review. Production model was not modified.",
                    "item": saved,
                }
            ), 201
        except DuplicateFeedbackError as dup_exc:
            return jsonify({"error": str(dup_exc), "existing_id": dup_exc.existing_id}), 409
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @bp.route("/api/feedback", methods=["GET"])
    def get_feedback_list():
        status = request.args.get("status")
        return jsonify(list_feedback(status=status))

    @bp.route("/api/feedback/<int:feedback_id>/audit", methods=["GET"])
    def feedback_audit(feedback_id: int):
        res = get_feedback_audit_log(feedback_id)
        if res is None:
            return jsonify({"error": "Feedback entry not found."}), 404
        return jsonify(res)

    @bp.route("/api/feedback/<int:feedback_id>", methods=["PATCH"])
    def review_feedback(feedback_id: int):
        if not request.is_json:
            return jsonify({"error": "Request body must be valid JSON."}), 400
        payload = request.get_json(silent=True) or {}
        ok, admin_name, auth_err = require_admin_request(request, body_admin_name=payload.get("admin_name"))
        if not ok:
            return jsonify({"error": auth_err}), 401
        new_status = str(payload.get("status") or "").strip().lower()
        reason = str(payload.get("reason") or "").strip()
        try:
            updated = update_feedback_status(
                feedback_id=feedback_id,
                new_status=new_status,
                changed_by=admin_name,
                reason=reason,
            )
            if updated is None:
                return jsonify({"error": "Feedback entry not found."}), 404
            return jsonify({"item": updated})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @bp.route("/api/feedback/export", methods=["GET"])
    def export_approved_feedback():
        ok, _, auth_err = require_admin_request(request)
        if not ok:
            return jsonify({"error": auth_err}), 401
        # STRICTLY exports validated records WHERE status = 'approved' — NEVER pending, needs_further_review, or rejected!
        rows = get_approved_feedback()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "id",
            "text",
            "sentiment",
            "emotion",
            "language",
            "predicted_sentiment",
            "predicted_emotion",
            "notes",
            "reviewed_by",
            "created_at",
            "reviewed_at",
        ])
        for r in rows:
            writer.writerow(
                [
                    r["id"],
                    r["text"],
                    r["corrected_sentiment"],
                    r.get("corrected_emotion", ""),
                    r["language"],
                    r["predicted_sentiment"],
                    r.get("predicted_emotion", ""),
                    r["notes"],
                    r.get("reviewed_by", ""),
                    r["created_at"],
                    r["reviewed_at"] or "",
                ]
            )
        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": 'attachment; filename="approved_feedback_for_retraining.csv"'},
        )

    # -------------------- 9. MODEL DRIFT MONITORING --------------------
    @bp.route("/api/drift", methods=["GET"])
    def drift_api():
        try:
            win = int(request.args.get("window") or 200)
        except (TypeError, ValueError):
            win = 200
        return jsonify(compute_drift_report(window_size=win))

    return bp
