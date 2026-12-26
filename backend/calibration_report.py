"""Confidence Calibration diagnostics & reliability curve evaluator.

Evaluates three probability calibration approaches on the REAL project dataset
(`dataset.csv` + `test_dataset.csv`) using the exact hybrid TF-IDF pipeline:
1. Uncalibrated LinearSVC (softmax over raw decision margins)
2. Platt Scaling / Sigmoid (`CalibratedClassifierCV(method='sigmoid', cv=5)`) — production default
3. Isotonic Regression (`CalibratedClassifierCV(method='isotonic', cv=5)`)

Reports real Accuracy, Multiclass Brier Score, Log Loss, Expected Calibration Error (ECE),
and 10-bin reliability curve coordinates. Zero fabricated numbers.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from train_model import (
    BASE_DIR,
    DATA_PATH,
    LABELS_ORDER,
    TEST_DATA_PATH,
    load_dataset,
    make_hybrid_vectorizer,
)

_CALIBRATION_CACHE: dict[str, Any] = {"mtime": None, "report": None}
_CACHE_LOCK = threading.Lock()


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _multiclass_brier(y_true_idx: np.ndarray, probs: np.ndarray) -> float:
    n, k = probs.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y_true_idx] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def _ece_and_curve(
    y_true_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict[str, Any]]]:
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true_idx).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve: list[dict[str, Any]] = []
    n = len(y_true_idx)

    for b_idx in range(n_bins):
        lo, hi = float(bins[b_idx]), float(bins[b_idx + 1])
        if b_idx == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(confidences[mask].mean())
            emp_acc = float(correct[mask].mean())
            ece += (cnt / n) * abs(emp_acc - avg_conf)
            curve.append(
                {
                    "bin_label": f"{int(lo * 100)}–{int(hi * 100)}%",
                    "bin_center": round((lo + hi) / 2, 2),
                    "mean_confidence": round(avg_conf, 4),
                    "empirical_accuracy": round(emp_acc, 4),
                    "count": cnt,
                }
            )
    return float(ece), curve


def _data_mtimes() -> tuple[float, float]:
    return (
        DATA_PATH.stat().st_mtime if DATA_PATH.exists() else 0.0,
        TEST_DATA_PATH.stat().st_mtime if TEST_DATA_PATH.exists() else 0.0,
    )


def compute_calibration_report(force_refresh: bool = False) -> dict[str, Any]:
    """Compute (and cache) real Platt vs Isotonic vs Uncalibrated metrics."""
    mtimes = _data_mtimes()
    if not force_refresh and _CALIBRATION_CACHE["report"] is not None and _CALIBRATION_CACHE["mtime"] == mtimes:
        return _CALIBRATION_CACHE["report"]

    with _CACHE_LOCK:
        if not force_refresh and _CALIBRATION_CACHE["report"] is not None and _CALIBRATION_CACHE["mtime"] == mtimes:
            return _CALIBRATION_CACHE["report"]

        if not DATA_PATH.exists() or not TEST_DATA_PATH.exists():
            raise FileNotFoundError("Training or test dataset CSV missing in backend/.")

        train_df = load_dataset(DATA_PATH)
        test_df = load_dataset(TEST_DATA_PATH)
        vec = make_hybrid_vectorizer((1, 3), (2, 5), word_max=20000, char_max=35000)
        X_train = vec.fit_transform(train_df["cleaned_text"])
        X_test = vec.transform(test_df["cleaned_text"])
        y_train = train_df["sentiment"].to_numpy()
        y_test = test_df["sentiment"].to_numpy()

        label_to_idx = {lbl: idx for idx, lbl in enumerate(LABELS_ORDER)}
        y_test_idx = np.array([label_to_idx[y] for y in y_test], dtype=np.int64)

        def align_probs(classes: np.ndarray, probs: np.ndarray) -> np.ndarray:
            cls_list = [str(c).lower() for c in classes]
            out = np.zeros((probs.shape[0], len(LABELS_ORDER)), dtype=np.float64)
            for j, lbl in enumerate(LABELS_ORDER):
                if lbl in cls_list:
                    out[:, j] = probs[:, cls_list.index(lbl)]
            return out

        methods_out: list[dict[str, Any]] = []

        # 1. Uncalibrated LinearSVC (softmax on decision margins)
        raw_svm = LinearSVC(C=0.6, random_state=42)
        raw_svm.fit(X_train, y_train)
        raw_probs = align_probs(raw_svm.classes_, _softmax(raw_svm.decision_function(X_test)))
        raw_ece, raw_curve = _ece_and_curve(y_test_idx, raw_probs)
        raw_preds = np.argmax(raw_probs, axis=1)
        methods_out.append(
            {
                "id": "uncalibrated_svm",
                "name": "Uncalibrated Linear SVM (Margin Softmax)",
                "is_production": False,
                "accuracy": round(float(accuracy_score(y_test_idx, raw_preds)), 4),
                "brier_score": round(_multiclass_brier(y_test_idx, raw_probs), 4),
                "log_loss": round(float(log_loss(y_test_idx, np.clip(raw_probs, 1e-6, 1.0))), 4),
                "ece": round(raw_ece, 4),
                "reliability_curve": raw_curve,
            }
        )

        # 2. Platt Scaling (Sigmoid) & 3. Isotonic Regression
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for m_id, m_name, cal_method, is_prod in (
            ("platt_sigmoid", "Platt Scaling (Sigmoid, cv=5)", "sigmoid", True),
            ("isotonic", "Isotonic Regression (cv=5)", "isotonic", False),
        ):
            cal = CalibratedClassifierCV(
                LinearSVC(C=0.6, random_state=42), method=cal_method, cv=cv
            )
            cal.fit(X_train, y_train)
            probs = align_probs(cal.classes_, cal.predict_proba(X_test))
            ece, curve = _ece_and_curve(y_test_idx, probs)
            preds = np.argmax(probs, axis=1)
            methods_out.append(
                {
                    "id": m_id,
                    "name": m_name,
                    "is_production": is_prod,
                    "accuracy": round(float(accuracy_score(y_test_idx, preds)), 4),
                    "brier_score": round(_multiclass_brier(y_test_idx, probs), 4),
                    "log_loss": round(float(log_loss(y_test_idx, np.clip(probs, 1e-6, 1.0))), 4),
                    "ece": round(ece, 4),
                    "reliability_curve": curve,
                }
            )

        best_brier = min(methods_out, key=lambda m: m["brier_score"])
        report = {
            "evaluation_set": "Held-out multilingual test set (EN/HI/HING)",
            "train_samples": int(len(train_df)),
            "test_samples": int(len(test_df)),
            "production_method": "Platt Scaling (Sigmoid, cv=5)",
            "best_brier_method": best_brier["name"],
            "guidance": (
                "Prediction confidence estimates how likely a single prediction is to be right "
                "(ideally matching empirical accuracy on the diagonal). Model accuracy is the "
                "overall % correct across the full held-out test dataset — they are distinct metrics."
            ),
            "methods": methods_out,
        }
        _CALIBRATION_CACHE["mtime"] = mtimes
        _CALIBRATION_CACHE["report"] = report
        return report
