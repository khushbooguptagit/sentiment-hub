"""Model Drift Monitoring comparing recent live traffic against training baseline.

Tracks:
- Sentiment distribution shift (PSI + Jensen-Shannon divergence)
- Language mix shift (EN / HI / Hinglish, PSI + JS divergence)
- Prediction confidence drop & low-confidence rate (< 55%)
- Out-of-Vocabulary (OOV) token rate (detects slang, new domains, or language shift)
- Sarcasm / offensive event rate shift
"""

from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any

import numpy as np
from scipy.spatial.distance import jensenshannon

from storage import get_recent_prediction_events
from train_model import METRICS_PATH

SENTIMENTS = ("positive", "neutral", "negative")
LANGUAGES = ("english", "hindi", "hinglish")
EPS = 1e-4


def _normalize_dist(counts: dict[str, int], keys: tuple[str, ...]) -> list[float]:
    total = sum(counts.get(k, 0) for k in keys)
    if total <= 0:
        return [1.0 / len(keys) for _ in keys]
    return [counts.get(k, 0) / total for k in keys]


def _psi(expected: list[float], actual: list[float]) -> float:
    """Population Stability Index: <0.10 stable, 0.10-0.25 moderate, >0.25 major shift."""
    total = 0.0
    for e, a in zip(expected, actual):
        e_c = max(EPS, e)
        a_c = max(EPS, a)
        total += (a_c - e_c) * math.log(a_c / e_c)
    return round(float(max(0.0, total)), 4)


def _js_divergence(p: list[float], q: list[float]) -> float:
    return round(float(jensenshannon(np.array(p, dtype=np.float64), np.array(q, dtype=np.float64)) ** 2), 4)


def _severity(psi_val: float, sufficient: bool) -> str:
    if not sufficient:
        return "insufficient_data"
    if psi_val >= 0.25:
        return "drift"
    if psi_val >= 0.10:
        return "watch"
    return "healthy"


def _load_baseline() -> dict[str, Any]:
    if METRICS_PATH.exists():
        try:
            m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            m = {}
    else:
        m = {}

    class_counts = m.get("class_counts") or {"positive": 1112, "neutral": 1113, "negative": 1113}
    lang_counts = m.get("language_counts") or {"english": 1137, "hindi": 1101, "hinglish": 1100}
    off_counts = m.get("offensive_counts") or {"non-offensive": 3073, "offensive": 265}
    off_total = max(1, sum(off_counts.values()))
    return {
        "sentiment_dist": _normalize_dist(class_counts, SENTIMENTS),
        "language_dist": _normalize_dist(lang_counts, LANGUAGES),
        "offensive_rate": round(off_counts.get("offensive", 0) / off_total, 4),
        "train_samples": int(m.get("dataset_size") or sum(class_counts.values())),
        "baseline_avg_confidence": 0.80,
    }


def compute_drift_report(window_size: int = 200) -> dict[str, Any]:
    """Compare recent incoming SQLite prediction events against the training baseline."""
    win = max(20, min(int(window_size or 200), 2000))
    events = get_recent_prediction_events(limit=win)
    baseline = _load_baseline()
    n = len(events)
    sufficient = n >= 15

    sent_counts = Counter(str(e.get("sentiment") or "neutral").lower() for e in events)
    lang_counts = Counter(str(e.get("language") or "english").lower() for e in events)

    sent_recent = _normalize_dist(dict(sent_counts), SENTIMENTS)
    lang_recent = _normalize_dist(dict(lang_counts), LANGUAGES)

    sent_psi = _psi(baseline["sentiment_dist"], sent_recent) if sufficient else 0.0
    sent_js = _js_divergence(baseline["sentiment_dist"], sent_recent) if sufficient else 0.0
    lang_psi = _psi(baseline["language_dist"], lang_recent) if sufficient else 0.0
    lang_js = _js_divergence(baseline["language_dist"], lang_recent) if sufficient else 0.0

    avg_conf = round(float(np.mean([e["confidence"] for e in events])), 4) if n else 0.0
    low_conf_rate = round(sum(1 for e in events if float(e["confidence"]) < 0.55) / max(1, n), 4) if n else 0.0
    avg_oov = round(float(np.mean([e["oov_rate"] for e in events])), 4) if n else 0.0
    off_rate = round(sum(1 for e in events if int(e.get("is_offensive") or 0) == 1) / max(1, n), 4) if n else 0.0
    sarc_rate = round(
        sum(1 for e in events if str(e.get("sarcasm_status") or "") == "likely_sarcastic") / max(1, n), 4
    ) if n else 0.0

    sent_status = _severity(sent_psi, sufficient)
    lang_status = _severity(lang_psi, sufficient)
    oov_status = (
        "insufficient_data" if not sufficient
        else ("drift" if avg_oov >= 0.45 else ("watch" if avg_oov >= 0.30 else "healthy"))
    )
    conf_status = (
        "insufficient_data" if not sufficient
        else ("drift" if low_conf_rate >= 0.35 else ("watch" if low_conf_rate >= 0.20 else "healthy"))
    )

    statuses = [sent_status, lang_status, oov_status, conf_status]
    if not sufficient:
        overall = "insufficient_data"
    elif "drift" in statuses:
        overall = "drift"
    elif "watch" in statuses:
        overall = "watch"
    else:
        overall = "healthy"

    alerts: list[dict[str, str]] = []
    if not sufficient:
        alerts.append(
            {
                "level": "info",
                "title": "Collecting Baseline Traffic",
                "detail": f"Only {n} recent prediction event(s) logged so far. Analyze at least 15 texts or a CSV batch for reliable drift statistics.",
            }
        )
    else:
        if sent_status in ("watch", "drift"):
            alerts.append(
                {
                    "level": "warn" if sent_status == "watch" else "alert",
                    "title": f"Sentiment Distribution Shift (PSI = {sent_psi:.2f})",
                    "detail": "Incoming positive/neutral/negative mix differs noticeably from the balanced training dataset.",
                }
            )
        if lang_status in ("watch", "drift"):
            alerts.append(
                {
                    "level": "warn" if lang_status == "watch" else "alert",
                    "title": f"Language Mix Shift (PSI = {lang_psi:.2f})",
                    "detail": "Recent EN / Hindi / Hinglish proportions deviate from the training baseline.",
                }
            )
        if oov_status in ("watch", "drift"):
            alerts.append(
                {
                    "level": "warn" if oov_status == "watch" else "alert",
                    "title": f"Elevated Unseen Vocabulary ({avg_oov * 100:.1f}% OOV)",
                    "detail": "Many incoming words are absent from the TF-IDF vocabulary — consider reviewing human feedback and retraining with new domain terms.",
                }
            )
        if conf_status in ("watch", "drift"):
            alerts.append(
                {
                    "level": "warn" if conf_status == "watch" else "alert",
                    "title": f"Rising Low-Confidence Predictions ({low_conf_rate * 100:.1f}% < 55%)",
                    "detail": "More incoming texts are ambiguous or out-of-domain. Spot-check flagged items in the Human Feedback Loop.",
                }
            )
        if not alerts:
            alerts.append(
                {
                    "level": "ok",
                    "title": "All Monitored Signals Look Healthy",
                    "detail": "Incoming sentiment mix, language distribution, confidence, and vocabulary overlap are within expected thresholds.",
                }
            )

    return {
        "overall_status": overall,
        "window_size": win,
        "events_analyzed": n,
        "sufficient_data": sufficient,
        "baseline_samples": baseline["train_samples"],
        "metrics": {
            "sentiment_drift": {
                "psi": sent_psi,
                "js_divergence": sent_js,
                "status": sent_status,
                "labels": list(SENTIMENTS),
                "baseline_pcts": [round(p * 100, 1) for p in baseline["sentiment_dist"]],
                "recent_pcts": [round(p * 100, 1) for p in sent_recent],
            },
            "language_drift": {
                "psi": lang_psi,
                "js_divergence": lang_js,
                "status": lang_status,
                "labels": list(LANGUAGES),
                "baseline_pcts": [round(p * 100, 1) for p in baseline["language_dist"]],
                "recent_pcts": [round(p * 100, 1) for p in lang_recent],
            },
            "confidence": {
                "status": conf_status,
                "mean_confidence_pct": round(avg_conf * 100, 1),
                "low_confidence_rate_pct": round(low_conf_rate * 100, 1),
            },
            "vocabulary_oov": {
                "status": oov_status,
                "mean_oov_rate_pct": round(avg_oov * 100, 1),
            },
            "safety_and_sarcasm": {
                "baseline_offensive_pct": round(baseline["offensive_rate"] * 100, 1),
                "recent_offensive_pct": round(off_rate * 100, 1),
                "recent_sarcasm_pct": round(sarc_rate * 100, 1),
            },
        },
        "alerts": alerts,
    }
