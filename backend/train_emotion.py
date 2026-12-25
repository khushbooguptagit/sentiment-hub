"""Train, compare, evaluate, and save a real multilingual Emotion Detection model.

Classes: happiness, excitement, anger, sadness, frustration, neutral
Saves:
- backend/emotion_model.pkl
- backend/emotion_vectorizer.pkl
Updates:
- backend/metrics.json with real `emotion_test_metrics` evaluated on separate
  unseen `backend/emotion_test.csv`.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from text_utils import (
    MULTILINGUAL_STOPWORDS,
    MULTILINGUAL_TOKEN_PATTERN,
    clean_text,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "emotion_dataset.csv"
TEST_PATH = BASE_DIR / "emotion_test.csv"
MODEL_PATH = BASE_DIR / "emotion_model.pkl"
VEC_PATH = BASE_DIR / "emotion_vectorizer.pkl"
METRICS_PATH = BASE_DIR / "metrics.json"

EMOTION_ORDER = ["happy", "sad", "angry", "fear", "excited", "disgust", "surprise", "neutral"]


def make_logreg(alpha_val: float = 0.5) -> LogisticRegression:
    sig = inspect.signature(LogisticRegression.__init__)
    if "alpha" in sig.parameters:
        return LogisticRegression(max_iter=1500, alpha=alpha_val, random_state=42)
    return LogisticRegression(max_iter=1500, C=1.0 / alpha_val, random_state=42)


def make_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    token_pattern=MULTILINGUAL_TOKEN_PATTERN,
                    stop_words=MULTILINGUAL_STOPWORDS,
                    ngram_range=(1, 2),
                    max_features=12000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    lowercase=True,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=20000,
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
        ]
    )


def main() -> None:
    tr_df = pd.read_csv(DATA_PATH, encoding="utf-8").dropna().copy()
    te_df = pd.read_csv(TEST_PATH, encoding="utf-8").dropna().copy()

    tr_df["cleaned"] = tr_df["text"].astype(str).apply(clean_text)
    te_df["cleaned"] = te_df["text"].astype(str).apply(clean_text)

    X_tr = tr_df["cleaned"]
    y_tr = tr_df["emotion"].str.strip().str.lower()
    X_te = te_df["cleaned"]
    y_te = te_df["emotion"].str.strip().str.lower()

    strat = tr_df["language"] + "_" + y_tr
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_tr, strat))

    candidates = [
        ("emotion_svm", "Hybrid TF-IDF + Calibrated Linear SVM", lambda: CalibratedClassifierCV(LinearSVC(C=0.8, random_state=42), cv=5)),
        ("emotion_logreg", "Hybrid TF-IDF + Tuned Logistic Regression", lambda: make_logreg(0.5)),
        ("emotion_mnb", "Hybrid TF-IDF + Multinomial Naive Bayes", lambda: MultinomialNB(alpha=0.4)),
    ]

    print(f"Loaded emotion train: {len(tr_df)} | unseen test: {len(te_df)}")
    print("=== Emotion Model Comparison (5-Fold Stratified CV) ===")
    rows = []
    for cid, name, fn in candidates:
        pipe = Pipeline([("vec", make_vectorizer()), ("clf", fn())])
        out = cross_validate(pipe, X_tr, y_tr, cv=splits, scoring=["accuracy", "f1_macro"], n_jobs=1)
        acc = float(np.mean(out["test_accuracy"]))
        f1 = float(np.mean(out["test_f1_macro"]))
        rows.append({"id": cid, "name": name, "cv_accuracy": round(acc, 4), "cv_f1_macro": round(f1, 4)})
        print(f"  {name:42s} | CV Acc={acc:.2%} | CV F1={f1:.2%}")

    best = max(rows, key=lambda r: r["cv_f1_macro"])
    best_fn = next(fn for cid, _, fn in candidates if cid == best["id"])
    print(f">>> Selected Emotion Model: {best['name']}")

    vec = make_vectorizer()
    X_tr_v = vec.fit_transform(X_tr)
    clf = best_fn()
    clf.fit(X_tr_v, y_tr)

    y_pred = clf.predict(vec.transform(X_te))
    acc = float(accuracy_score(y_te, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_te, y_pred, labels=EMOTION_ORDER, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_te, y_pred, labels=EMOTION_ORDER)

    print(f"\n=== Unseen Emotion Test Set (n={len(te_df)}) ===")
    print(f"Accuracy={acc:.2%} | Prec={p_mac:.2%} | Rec={r_mac:.2%} | MacroF1={f1_mac:.2%}")
    print(classification_report(y_te, y_pred, labels=EMOTION_ORDER, zero_division=0))

    joblib.dump(clf, MODEL_PATH)
    joblib.dump(vec, VEC_PATH)

    # Merge into existing metrics.json cleanly without overwriting sentiment/offensive metrics
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
    metrics["emotion_detection"] = True
    metrics["emotion_algorithm"] = best["name"]
    metrics["emotion_classes"] = EMOTION_ORDER
    metrics["emotion_dataset_size"] = int(len(tr_df))
    metrics["emotion_test_size"] = int(len(te_df))
    metrics["emotion_test_metrics"] = {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(p_mac), 4),
        "recall_macro": round(float(r_mac), 4),
        "f1_macro": round(float(f1_mac), 4),
        "cv_accuracy": best["cv_accuracy"],
        "cv_f1_macro": best["cv_f1_macro"],
        "confusion_matrix": {"labels": EMOTION_ORDER, "matrix": cm.tolist()},
        "candidates": rows,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {MODEL_PATH}, {VEC_PATH}, and updated {METRICS_PATH}")


if __name__ == "__main__":
    main()
