"""Multilingual Sentiment Analysis & Offensive Language Training Pipeline.

Trains, compares, evaluates, and saves TWO independent ML models:
1. Sentiment Classifier (3-class: positive / neutral / negative)
   -> backend/model.pkl + backend/vectorizer.pkl
2. Offensive Language Classifier (2-class: offensive / non-offensive)
   -> backend/offensive_model.pkl (shares backend/vectorizer.pkl)

Supports English, Hindi (Devanagari), and Hinglish (Roman Hindi).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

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
from scipy.sparse import csr_matrix, hstack
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from text_utils import (
    MULTILINGUAL_STOPWORDS,
    MULTILINGUAL_TOKEN_PATTERN,
    clean_text,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"
TEST_DATA_PATH = BASE_DIR / "test_dataset.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
OFFENSIVE_MODEL_PATH = BASE_DIR / "offensive_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
METRICS_PATH = BASE_DIR / "metrics.json"

LABELS_ORDER = ["positive", "neutral", "negative"]
OFFENSIVE_ORDER = ["non-offensive", "offensive"]
LANGUAGES_ORDER = ["english", "hindi", "hinglish"]


def make_logreg(alpha_val: float = 1.0, class_weight: str | None = None) -> LogisticRegression:
    """Create LogisticRegression compatible with older and sklearn 1.10+ APIs."""
    sig = inspect.signature(LogisticRegression.__init__)
    if "alpha" in sig.parameters:
        return LogisticRegression(
            max_iter=1500, alpha=alpha_val, class_weight=class_weight, random_state=42
        )
    return LogisticRegression(
        max_iter=1500, C=1.0 / alpha_val, class_weight=class_weight, random_state=42
    )


def make_word_vectorizer(
    ngram_range: tuple[int, int] = (1, 2), max_features: int = 16000
) -> TfidfVectorizer:
    """Word-level TF-IDF preserving Devanagari, pronouns, adjectives & negations."""
    return TfidfVectorizer(
        lowercase=True,
        token_pattern=MULTILINGUAL_TOKEN_PATTERN,
        stop_words=MULTILINGUAL_STOPWORDS,
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
        min_df=1,
    )


def make_char_vectorizer(
    ngram_range: tuple[int, int] = (3, 5), max_features: int = 30000
) -> TfidfVectorizer:
    """Character n-gram TF-IDF for Hindi inflections & Hinglish spelling variants."""
    return TfidfVectorizer(
        lowercase=True,
        analyzer="char_wb",
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
        min_df=2,
    )


def make_hybrid_vectorizer(
    word_ngrams: tuple[int, int] = (1, 2),
    char_ngrams: tuple[int, int] = (3, 5),
    word_max: int = 16000,
    char_max: int = 30000,
) -> FeatureUnion:
    return FeatureUnion(
        transformer_list=[
            ("word", make_word_vectorizer(word_ngrams, word_max)),
            ("char", make_char_vectorizer(char_ngrams, char_max)),
        ]
    )


def evaluate_sentiment(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS_ORDER, average="macro", zero_division=0
    )
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS_ORDER, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS_ORDER, average=None, zero_division=0
    )
    neg_idx = LABELS_ORDER.index("negative")
    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(p_mac), 4),
        "recall_macro": round(float(r_mac), 4),
        "f1_macro": round(float(f1_mac), 4),
        "precision_weighted": round(float(p_w), 4),
        "recall_weighted": round(float(r_w), 4),
        "f1_weighted": round(float(f1_w), 4),
        "negative_precision": round(float(p_cls[neg_idx]), 4),
        "negative_recall": round(float(r_cls[neg_idx]), 4),
        "negative_f1": round(float(f1_cls[neg_idx]), 4),
    }


def evaluate_per_language(
    df_eval: pd.DataFrame, y_pred: np.ndarray
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for lang in LANGUAGES_ORDER:
        mask = (df_eval["language"] == lang).to_numpy()
        if not mask.any():
            continue
        m = evaluate_sentiment(df_eval.loc[mask, "sentiment"], y_pred[mask])
        m["samples"] = int(mask.sum())
        results[lang] = m
    return results


def get_vocab_size(vectorizer: Any) -> int:
    if isinstance(vectorizer, FeatureUnion):
        return int(
            sum(
                len(tr.vocabulary_)
                for _, tr in vectorizer.transformer_list
                if hasattr(tr, "vocabulary_")
            )
        )
    if hasattr(vectorizer, "vocabulary_"):
        return int(len(vectorizer.vocabulary_))
    return 0


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8").dropna(subset=["text", "sentiment"]).copy()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    df["language"] = (
        df["language"].astype(str).str.strip().str.lower()
        if "language" in df.columns
        else "english"
    )
    df["offensive"] = (
        df["offensive"].astype(str).str.strip().str.lower()
        if "offensive" in df.columns
        else "non-offensive"
    )
    df["cleaned_text"] = df["text"].astype(str).apply(clean_text)
    df = df[df["cleaned_text"].str.len() > 0].reset_index(drop=True)
    return df


def benchmark_previous_model(test_df: pd.DataFrame) -> dict[str, Any] | None:
    """Evaluate the currently saved model on the new unseen test set BEFORE replacing it."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None
    try:
        old_model = joblib.load(MODEL_PATH)
        old_vec = joblib.load(VECTORIZER_PATH)
        old_metrics = (
            json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            if METRICS_PATH.exists()
            else {}
        )
        y_pred = old_model.predict(old_vec.transform(test_df["cleaned_text"]))
        overall = evaluate_sentiment(test_df["sentiment"], y_pred)
        per_lang = evaluate_per_language(test_df, y_pred)
        return {
            "algorithm": old_metrics.get("algorithm", "Previous Model"),
            "dataset_size": old_metrics.get("dataset_size"),
            "test_overall": overall,
            "test_per_language": per_lang,
        }
    except Exception as exc:
        print(f"[WARN] Could not benchmark previous model: {exc}")
        return None


def build_sentiment_candidates() -> list[dict[str, Any]]:
    return [
        {
            "id": "word_logreg",
            "name": "Word TF-IDF (1-2) + Logistic Regression",
            "vectorizer_fn": lambda: make_word_vectorizer((1, 2)),
            "classifier_fn": lambda: make_logreg(alpha_val=1.0),
        },
        {
            "id": "char_logreg",
            "name": "Char TF-IDF (char_wb 3-5) + Logistic Regression",
            "vectorizer_fn": lambda: make_char_vectorizer((3, 5)),
            "classifier_fn": lambda: make_logreg(alpha_val=0.5),
        },
        {
            "id": "hybrid_logreg_tuned",
            "name": "Hybrid Word(1-2)+Char(3-5) + Tuned LogReg",
            "vectorizer_fn": lambda: make_hybrid_vectorizer((1, 2), (3, 5)),
            "classifier_fn": lambda: make_logreg(alpha_val=0.5),
        },
        {
            "id": "hybrid_mnb",
            "name": "Hybrid Word(1-2)+Char(3-5) + Multinomial NB",
            "vectorizer_fn": lambda: make_hybrid_vectorizer((1, 2), (3, 5)),
            "classifier_fn": lambda: MultinomialNB(alpha=0.5),
        },
        {
            "id": "hybrid_svm_v1",
            "name": "Hybrid Word(1-2)+Char(3-5) + Calibrated Linear SVM",
            "vectorizer_fn": lambda: make_hybrid_vectorizer((1, 2), (3, 5)),
            "classifier_fn": lambda: CalibratedClassifierCV(
                LinearSVC(C=0.6, random_state=42), cv=5
            ),
        },
        {
            "id": "hybrid_svm_rich",
            "name": "Hybrid Word(1-3)+Char(2-5) + Calibrated Linear SVM",
            "vectorizer_fn": lambda: make_hybrid_vectorizer(
                (1, 3), (2, 5), word_max=20000, char_max=35000
            ),
            "classifier_fn": lambda: CalibratedClassifierCV(
                LinearSVC(C=0.6, random_state=42), cv=5
            ),
        },
    ]


def build_offensive_candidates() -> list[dict[str, Any]]:
    """Properly calibrated binary classifiers preserving true class priors."""
    return [
        {
            "id": "off_svm_unw",
            "name": "Calibrated Linear SVM (C=0.6)",
            "classifier_fn": lambda: CalibratedClassifierCV(
                LinearSVC(C=0.6, random_state=42), cv=5
            ),
        },
        {
            "id": "off_logreg_unw",
            "name": "Logistic Regression (alpha=0.5)",
            "classifier_fn": lambda: make_logreg(alpha_val=0.5),
        },
        {
            "id": "off_mnb",
            "name": "Multinomial Naive Bayes (alpha=0.3)",
            "classifier_fn": lambda: MultinomialNB(alpha=0.3),
        },
    ]


def main() -> None:
    train_df = load_dataset(DATA_PATH).drop_duplicates(
        subset=["language", "cleaned_text"]
    ).reset_index(drop=True)
    test_df = load_dataset(TEST_DATA_PATH)

    print(f"Loaded training dataset : {len(train_df)} unique examples")
    for lang in LANGUAGES_ORDER:
        sub = train_df[train_df["language"] == lang]
        sc = sub["sentiment"].value_counts().to_dict()
        oc = sub["offensive"].value_counts().to_dict()
        print(
            f"  - {lang:8s}: {dict(sorted(sc.items()))} | offensive={oc.get('offensive', 0)}"
        )

    print(f"\nLoaded separate test set: {len(test_df)} unseen examples")
    for lang in LANGUAGES_ORDER:
        sub = test_df[test_df["language"] == lang]
        sc = sub["sentiment"].value_counts().to_dict()
        oc = sub["offensive"].value_counts().to_dict()
        print(
            f"  - {lang:8s}: {dict(sorted(sc.items()))} | offensive={oc.get('offensive', 0)}"
        )

    # 1. Benchmark previous model on the expanded 240-row unseen test set
    prev_model_metrics = benchmark_previous_model(test_df)
    if prev_model_metrics:
        ov = prev_model_metrics["test_overall"]
        print("\n=== Previous Saved Model on 240-Row Unseen Test Set ===")
        print(
            f"Overall  -> Acc: {ov['accuracy']:.2%} | Macro F1: {ov['f1_macro']:.2%} "
            f"| Neg Rec: {ov['negative_recall']:.2%} | Neg F1: {ov['negative_f1']:.2%}"
        )
        for lang, m in prev_model_metrics["test_per_language"].items():
            print(f"  {lang:8s} -> Acc: {m['accuracy']:.2%} | Macro F1: {m['f1_macro']:.2%}")

    # Preserve original English-only baseline record if present in metrics.json
    orig_en_baseline = None
    if METRICS_PATH.exists():
        cur_m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        orig_en_baseline = cur_m.get("comparison", {}).get("baseline_old_model")

    # 2. Sentiment Model Comparison (5-fold Stratified CV + 80/20 Val Split)
    strat_key = train_df["language"] + "_" + train_df["sentiment"]
    X = train_df["cleaned_text"]
    y = train_df["sentiment"]
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=strat_key
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(cv.split(X, strat_key))

    candidates = build_sentiment_candidates()
    comparison_rows: list[dict[str, Any]] = []

    print("\n=== Sentiment Model Comparison (5-Fold Stratified CV & 80/20 Split) ===")
    print(f"{'Model':52s} | {'CV Acc':>7s} | {'CV F1':>7s} | {'Val Acc':>7s} | {'Val F1':>7s}")
    print("-" * 92)
    for cand in candidates:
        pipe = Pipeline(
            [("vec", cand["vectorizer_fn"]()), ("clf", cand["classifier_fn"]())]
        )
        cv_out = cross_validate(
            pipe, X, y, cv=cv_splits, scoring=["accuracy", "f1_macro"], n_jobs=1
        )
        cv_acc = float(np.mean(cv_out["test_accuracy"]))
        cv_acc_std = float(np.std(cv_out["test_accuracy"]))
        cv_f1 = float(np.mean(cv_out["test_f1_macro"]))

        val_pipe = Pipeline(
            [("vec", cand["vectorizer_fn"]()), ("clf", cand["classifier_fn"]())]
        )
        val_pipe.fit(X_tr, y_tr)
        val_m = evaluate_sentiment(y_val, val_pipe.predict(X_val))

        row = {
            "id": cand["id"],
            "name": cand["name"],
            "cv_accuracy_mean": round(cv_acc, 4),
            "cv_accuracy_std": round(cv_acc_std, 4),
            "cv_f1_macro": round(cv_f1, 4),
            "val_accuracy": val_m["accuracy"],
            "val_f1_macro": val_m["f1_macro"],
        }
        comparison_rows.append(row)
        print(
            f"{cand['name']:52s} | {cv_acc:6.2%} | {cv_f1:6.2%} | "
            f"{val_m['accuracy']:6.2%} | {val_m['f1_macro']:6.2%}"
        )

    best_row = max(comparison_rows, key=lambda r: (r["cv_f1_macro"], r["val_f1_macro"]))
    best_cand = next(c for c in candidates if c["id"] == best_row["id"])
    print(f"\n>>> Winning Sentiment Model: {best_cand['name']}")

    # Fit winning vectorizer & sentiment classifier on FULL training dataset
    final_vectorizer = best_cand["vectorizer_fn"]()
    X_train_vec = final_vectorizer.fit_transform(X)
    final_model = best_cand["classifier_fn"]()
    final_model.fit(X_train_vec, y)

    X_test_vec = final_vectorizer.transform(test_df["cleaned_text"])
    y_test_pred = final_model.predict(X_test_vec)
    overall_test = evaluate_sentiment(test_df["sentiment"], y_test_pred)
    per_lang_test = evaluate_per_language(test_df, y_test_pred)
    cm = confusion_matrix(test_df["sentiment"], y_test_pred, labels=LABELS_ORDER)

    print("\n=== Sentiment Evaluation on Separate 240-Row Unseen Test Set ===")
    print(f"Accuracy          : {overall_test['accuracy']:.2%}")
    print(f"Precision (macro) : {overall_test['precision_macro']:.2%}")
    print(f"Recall (macro)    : {overall_test['recall_macro']:.2%}")
    print(f"F1-Score (macro)  : {overall_test['f1_macro']:.2%}")
    print(
        f"Negative Class    : Prec={overall_test['negative_precision']:.2%} | "
        f"Rec={overall_test['negative_recall']:.2%} | F1={overall_test['negative_f1']:.2%}"
    )
    print("\nPer-Language Unseen Test Performance:")
    for lang, m in per_lang_test.items():
        print(
            f"  - {lang:8s} (n={m['samples']:2d}): Acc={m['accuracy']:.2%} | "
            f"F1={m['f1_macro']:.2%} | NegRec={m['negative_recall']:.2%} | NegF1={m['negative_f1']:.2%}"
        )
    print("\nClassification Report:")
    print(
        classification_report(
            test_df["sentiment"], y_test_pred, labels=LABELS_ORDER, zero_division=0
        )
    )
    print("Confusion Matrix (rows=actual, cols=predicted [pos, neu, neg]):")
    print(cm)

    # 3. Separate Offensive Language Classifier (stacked with out-of-fold sentiment probs)
    # Using out-of-fold sentiment probabilities lets the offensive model learn that
    # insults correlate with negative sentiment without marking positive compliments
    # containing "you"/"तुम"/"इंसान" as offensive, and without hardcoding rules.
    print("\n=== Offensive Language Model Comparison (5-Fold Stratified CV, Stacked) ===")
    oof_sent_probs = cross_val_predict(
        best_cand["classifier_fn"](),
        X_train_vec,
        y,
        cv=cv_splits,
        method="predict_proba",
        n_jobs=1,
    )
    test_sent_probs = final_model.predict_proba(X_test_vec)
    X_train_off = hstack([X_train_vec, csr_matrix(oof_sent_probs)], format="csr")
    X_test_off = hstack([X_test_vec, csr_matrix(test_sent_probs)], format="csr")

    y_off = train_df["offensive"]
    off_strat = train_df["language"] + "_" + train_df["offensive"]
    off_splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, off_strat))

    off_candidates = build_offensive_candidates()
    off_rows: list[dict[str, Any]] = []
    for oc in off_candidates:
        clf = oc["classifier_fn"]()
        cv_off = cross_validate(
            clf,
            X_train_off,
            y_off,
            cv=off_splits,
            scoring=["accuracy", "f1_macro"],
            n_jobs=1,
        )
        y_off_bin = (y_off == "offensive").astype(int)
        cv_pos_f1s = []
        for tr_idx, va_idx in off_splits:
            m_tmp = oc["classifier_fn"]()
            m_tmp.fit(X_train_off[tr_idx], y_off.iloc[tr_idx])
            p_tmp = (m_tmp.predict(X_train_off[va_idx]) == "offensive").astype(int)
            _, _, f1_off, _ = precision_recall_fscore_support(
                y_off_bin.iloc[va_idx], p_tmp, average="binary", zero_division=0
            )
            cv_pos_f1s.append(float(f1_off))
        mean_off_f1 = float(np.mean(cv_pos_f1s))
        mean_mac_f1 = float(np.mean(cv_off["test_f1_macro"]))
        row = {
            "id": oc["id"],
            "name": oc["name"],
            "cv_accuracy": round(float(np.mean(cv_off["test_accuracy"])), 4),
            "cv_macro_f1": round(mean_mac_f1, 4),
            "cv_offensive_f1": round(mean_off_f1, 4),
        }
        off_rows.append(row)
        print(
            f"  {oc['name']:36s} | Acc={row['cv_accuracy']:.2%} | "
            f"MacroF1={row['cv_macro_f1']:.2%} | OffF1={row['cv_offensive_f1']:.2%}"
        )

    best_off_row = max(off_rows, key=lambda r: (r["cv_offensive_f1"], r["cv_macro_f1"]))
    best_off_cand = next(c for c in off_candidates if c["id"] == best_off_row["id"])
    print(f">>> Winning Offensive Model: {best_off_cand['name']} (stacked with sentiment probs)")

    final_off_model = best_off_cand["classifier_fn"]()
    final_off_model.fit(X_train_off, y_off)

    y_off_test_pred = final_off_model.predict(X_test_off)
    off_acc = float(accuracy_score(test_df["offensive"], y_off_test_pred))
    off_p, off_r, off_f1, _ = precision_recall_fscore_support(
        test_df["offensive"],
        y_off_test_pred,
        pos_label="offensive",
        average="binary",
        zero_division=0,
    )
    off_cm = confusion_matrix(
        test_df["offensive"], y_off_test_pred, labels=OFFENSIVE_ORDER
    )

    # Check false-positive rate specifically on non-offensive NEGATIVE complaints!
    neg_non_off_mask = (
        (test_df["sentiment"] == "negative") & (test_df["offensive"] == "non-offensive")
    ).to_numpy()
    fp_on_neg = int((y_off_test_pred[neg_non_off_mask] == "offensive").sum())
    print(
        f"\nOffensive Unseen Test (n={len(test_df)}): "
        f"Acc={off_acc:.2%} | Off-Prec={off_p:.2%} | Off-Rec={off_r:.2%} | Off-F1={off_f1:.2%}"
    )
    print(
        f"False positives on non-offensive negative complaints: "
        f"{fp_on_neg}/{int(neg_non_off_mask.sum())}"
    )
    print("Offensive Confusion Matrix ([non-off, off]):")
    print(off_cm)

    # 4. Save artifacts
    joblib.dump(final_model, MODEL_PATH)
    joblib.dump(final_off_model, OFFENSIVE_MODEL_PATH)
    joblib.dump(final_vectorizer, VECTORIZER_PATH)

    metrics_payload: dict[str, Any] = {
        "multilingual": True,
        "offensive_detection": True,
        "supported_languages": LANGUAGES_ORDER,
        "algorithm": best_cand["name"],
        "selected_model_id": best_cand["id"],
        "offensive_algorithm": best_off_cand["name"],
        "offensive_uses_sentiment_probs": True,
        "dataset_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "vocabulary_size": get_vocab_size(final_vectorizer),
        "classes": [str(c) for c in final_model.classes_],
        "class_counts": {k: int(v) for k, v in sorted(y.value_counts().to_dict().items())},
        "language_counts": {
            k: int(v) for k, v in sorted(train_df["language"].value_counts().to_dict().items())
        },
        "offensive_counts": {
            k: int(v) for k, v in sorted(y_off.value_counts().to_dict().items())
        },
        "accuracy": overall_test["accuracy"],
        "precision_macro": overall_test["precision_macro"],
        "recall_macro": overall_test["recall_macro"],
        "f1_macro": overall_test["f1_macro"],
        "precision_weighted": overall_test["precision_weighted"],
        "recall_weighted": overall_test["recall_weighted"],
        "f1_weighted": overall_test["f1_weighted"],
        "negative_class_test": {
            "precision": overall_test["negative_precision"],
            "recall": overall_test["negative_recall"],
            "f1": overall_test["negative_f1"],
        },
        "cv_accuracy_mean": best_row["cv_accuracy_mean"],
        "cv_accuracy_std": best_row["cv_accuracy_std"],
        "cv_f1_macro": best_row["cv_f1_macro"],
        "per_language_test": per_lang_test,
        "confusion_matrix": {"labels": LABELS_ORDER, "matrix": cm.tolist()},
        "offensive_test_metrics": {
            "accuracy": round(off_acc, 4),
            "offensive_precision": round(float(off_p), 4),
            "offensive_recall": round(float(off_r), 4),
            "offensive_f1": round(float(off_f1), 4),
            "false_positives_on_non_offensive_negatives": fp_on_neg,
            "non_offensive_negatives_total": int(neg_non_off_mask.sum()),
            "confusion_matrix": {"labels": OFFENSIVE_ORDER, "matrix": off_cm.tolist()},
            "candidates": off_rows,
        },
        "comparison": {
            "baseline_old_model": orig_en_baseline,
            "previous_multilingual_model": prev_model_metrics,
            "candidates": comparison_rows,
        },
    }
    # Preserve emotion model metrics if already trained by train_emotion.py
    if METRICS_PATH.exists():
        existing_m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        for k in (
            "emotion_detection",
            "emotion_algorithm",
            "emotion_classes",
            "emotion_dataset_size",
            "emotion_test_size",
            "emotion_test_metrics",
        ):
            if k in existing_m and k not in metrics_payload:
                metrics_payload[k] = existing_m[k]

    METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved {MODEL_PATH}")
    print(f"Saved {OFFENSIVE_MODEL_PATH}")
    print(f"Saved {VECTORIZER_PATH}")
    print(f"Saved {METRICS_PATH}")


if __name__ == "__main__":
    main()
