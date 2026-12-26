"""Interactive Model Comparison Lab using the REAL project datasets.

Runs fair comparisons across multiple compatible classifiers using the EXACT same
hybrid TF-IDF feature space, Stratified K-Fold CV, and held-out unseen test set:
- Logistic Regression
- Multinomial Naive Bayes
- Complement Naive Bayes
- Calibrated Linear SVM (Platt scaling)
- SGD Classifier (log loss)
- Calibrated Ridge Classifier

Measures real Accuracy, Precision, Recall, Macro F1, Confusion Matrix, and Training Time.
Zero invented metrics.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import RidgeClassifier, SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC

from train_model import (
    DATA_PATH,
    LABELS_ORDER,
    TEST_DATA_PATH,
    load_dataset,
    make_hybrid_vectorizer,
    make_logreg,
)

AVAILABLE_MODELS: dict[str, dict[str, Any]] = {
    "logreg": {
        "name": "Logistic Regression",
        "description": "Regularized multinomial linear classifier with smooth calibrated probabilities.",
        "factory": lambda: make_logreg(alpha_val=0.5),
    },
    "mnb": {
        "name": "Multinomial Naive Bayes",
        "description": "Fast probabilistic baseline well-suited to sparse TF-IDF counts.",
        "factory": lambda: MultinomialNB(alpha=0.5),
    },
    "cnb": {
        "name": "Complement Naive Bayes",
        "description": "NB variant designed to improve robustness on uneven text lengths/classes.",
        "factory": lambda: ComplementNB(alpha=0.5),
    },
    "linear_svm": {
        "name": "Calibrated Linear SVM",
        "description": "Production margin classifier calibrated with Platt Scaling (sigmoid).",
        "factory": lambda: CalibratedClassifierCV(LinearSVC(C=0.6, random_state=42), cv=3),
    },
    "sgd_log": {
        "name": "SGD Classifier (Log Loss)",
        "description": "Scalable stochastic linear model trained with logistic loss.",
        "factory": lambda: SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1000, random_state=42),
    },
    "ridge_cal": {
        "name": "Calibrated Ridge Classifier",
        "description": "L2-regularized least-squares linear classifier with sigmoid calibration.",
        "factory": lambda: CalibratedClassifierCV(RidgeClassifier(alpha=1.0, random_state=42), cv=3),
    },
}


def get_lab_catalog() -> list[dict[str, str]]:
    return [
        {"id": mid, "name": info["name"], "description": info["description"]}
        for mid, info in AVAILABLE_MODELS.items()
    ]


def run_model_lab(
    model_ids: list[str] | None = None,
    cv_folds: int = 5,
    feature_mode: str = "hybrid",
) -> dict[str, Any]:
    """Benchmark selected models fairly on dataset.csv + held-out test_dataset.csv."""
    if not DATA_PATH.exists() or not TEST_DATA_PATH.exists():
        raise FileNotFoundError("Dataset CSV files (dataset.csv / test_dataset.csv) not found.")

    selected = [m for m in (model_ids or list(AVAILABLE_MODELS.keys())) if m in AVAILABLE_MODELS]
    if not selected:
        selected = ["logreg", "mnb", "linear_svm"]
    folds = max(3, min(5, int(cv_folds or 5)))

    train_df = load_dataset(DATA_PATH)
    test_df = load_dataset(TEST_DATA_PATH)

    if feature_mode == "word":
        from train_model import make_word_vectorizer
        vec = make_word_vectorizer((1, 2), max_features=16000)
        feat_label = "Word TF-IDF (1–2)"
    else:
        vec = make_hybrid_vectorizer((1, 3), (2, 5), word_max=20000, char_max=35000)
        feat_label = "Hybrid Word(1–3) + Char(2–5) TF-IDF"

    t_vec_start = time.perf_counter()
    X_train = vec.fit_transform(train_df["cleaned_text"])
    X_test = vec.transform(test_df["cleaned_text"])
    vec_time = round(time.perf_counter() - t_vec_start, 3)

    y_train = train_df["sentiment"].to_numpy()
    y_test = test_df["sentiment"].to_numpy()
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

    results: list[dict[str, Any]] = []
    for mid in selected:
        info = AVAILABLE_MODELS[mid]
        cv_est = info["factory"]()
        cv_res = cross_validate(
            cv_est,
            X_train,
            y_train,
            cv=skf,
            scoring=["accuracy", "f1_macro"],
            n_jobs=1,
        )
        cv_acc = float(np.mean(cv_res["test_accuracy"]))
        cv_acc_std = float(np.std(cv_res["test_accuracy"]))
        cv_f1 = float(np.mean(cv_res["test_f1_macro"]))

        fit_est = info["factory"]()
        t0 = time.perf_counter()
        fit_est.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        y_pred = fit_est.predict(X_test)
        test_acc = float(accuracy_score(y_test, y_pred))
        p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=LABELS_ORDER, average="macro", zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=LABELS_ORDER).tolist()

        results.append(
            {
                "id": mid,
                "name": info["name"],
                "description": info["description"],
                "cv_accuracy": round(cv_acc, 4),
                "cv_accuracy_std": round(cv_acc_std, 4),
                "cv_f1_macro": round(cv_f1, 4),
                "test_accuracy": round(test_acc, 4),
                "test_precision_macro": round(float(p_mac), 4),
                "test_recall_macro": round(float(r_mac), 4),
                "test_f1_macro": round(float(f1_mac), 4),
                "train_time_sec": round(train_sec, 3),
                "confusion_matrix": {"labels": LABELS_ORDER, "matrix": cm},
            }
        )

    results.sort(key=lambda r: (r["test_f1_macro"], r["cv_f1_macro"]), reverse=True)
    winner = results[0] if results else None

    return {
        "feature_space": feat_label,
        "feature_count": int(X_train.shape[1]),
        "vectorize_time_sec": vec_time,
        "cv_folds": folds,
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "winner_id": winner["id"] if winner else None,
        "winner_name": winner["name"] if winner else None,
        "models": results,
        "methodology_note": (
            f"All models evaluated identically on the same {len(train_df)}-row training set "
            f"({folds}-fold Stratified CV) and {len(test_df)}-row held-out unseen test set "
            f"using {feat_label}."
        ),
    }
