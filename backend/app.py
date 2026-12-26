"""Flask backend API for Sentiment Analyzer — Multilingual Insights.

Supports:
- English, Hindi (Devanagari / हिंदी), and Hinglish (Roman Hindi)
- Sentiment prediction (Positive / Neutral / Negative) with confidence %
- Offensive Language detection (Offensive / Non-Offensive, stacked ML model)
- Emotion detection (Happiness / Excitement / Anger / Sadness / Frustration / Neutral)
- Bulk CSV upload analysis with summary statistics & word cloud
- Multi-format file & folder upload (CSV, TXT, PDF, DOCX) with text extraction
- Local offline speech-to-text transcription (WebM/WAV/MP3/OGG/M4A) via faster-whisper
- Dynamic word cloud generation from analyzed texts
- Real model evaluation metrics & confusion matrices (separate unseen test sets)

Endpoints:
- GET  /                   -> Serves frontend/index.html
- GET  /style.css          -> Serves frontend/style.css
- GET  /script.js          -> Serves frontend/script.js
- GET  /api/health         -> API status, loaded models, and evaluation metrics
- GET  /api/voice-status   -> Local speech-to-text (faster-whisper) availability status
- GET  /api/metrics        -> Full model evaluation metrics & confusion matrices
- GET  /api/sample-csv     -> Downloadable sample multilingual CSV for testing
- POST /api/predict        -> Single-text sentiment + emotion + offensive JSON
- POST /api/transcribe     -> Audio upload (WebM/WAV/MP3/...) -> local STT + sentiment
- POST /api/preview-csv    -> Validate single CSV & return column/row preview
- POST /api/analyze-csv    -> Bulk CSV sentiment + emotion analysis + word cloud
- POST /api/preview-files  -> Validate & preview multi-format uploads (CSV/TXT/PDF/DOCX)
- POST /api/analyze-files  -> Bulk analyze multiple CSV/TXT/PDF/DOCX files combined
- POST /api/wordcloud      -> Dynamic word frequency + dominant sentiment payload
"""

from __future__ import annotations

import csv
import io
import json
import sys
import threading
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure sibling modules inside backend/ resolve both when run directly
# (`python app.py`) and when imported as a package by Vercel (`backend.app:app`).
_BACKEND_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import joblib
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS
from scipy.sparse import csr_matrix, hstack
from sklearn.pipeline import FeatureUnion

from advanced_routes import create_advanced_blueprint
from aspect_analyzer import extract_aspect_sentiments
from sarcasm_detector import detect_sarcasm
from storage import record_prediction_event
from csv_utils import (
    CsvValidationError,
    build_csv_preview,
    detect_text_column,
    parse_csv_rows,
    validate_filename_and_mime,
)
from file_extractor import (
    ALLOWED_EXTENSIONS,
    FileExtractionError,
    MAX_BATCH_BYTES,
    MAX_FILE_BYTES,
    MAX_FILES_PER_BATCH,
    MAX_SEGMENTS_PER_BATCH,
    extract_file_payload,
    sanitize_filename,
)
from report_generator import generate_sentiment_pdf
from speech_utils import (
    SpeechTranscriptionError,
    get_stt_status,
    transcribe_audio_bytes,
)
from text_utils import (
    LANGUAGE_LABELS,
    MULTILINGUAL_STOPWORDS,
    SUPPORTED_LANGUAGES,
    clean_text,
    detect_language,
)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
MODEL_PATH = BASE_DIR / "model.pkl"
OFFENSIVE_MODEL_PATH = BASE_DIR / "offensive_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
EMOTION_MODEL_PATH = BASE_DIR / "emotion_model.pkl"
EMOTION_VECTORIZER_PATH = BASE_DIR / "emotion_vectorizer.pkl"
METRICS_PATH = BASE_DIR / "metrics.json"

MAX_TEXT_LENGTH = 5000
MAX_CSV_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_CSV_ROWS = 1000

SENTIMENT_META = {
    "positive": {"label": "Positive", "emoji": "😊"},
    "neutral": {"label": "Neutral", "emoji": "😐"},
    "negative": {"label": "Negative", "emoji": "😞"},
}

OFFENSIVE_META = {
    "offensive": {"label": "Offensive", "is_offensive": True},
    "non-offensive": {"label": "Non-Offensive", "is_offensive": False},
}

EMOTION_META = {
    "happy": {"label": "Happy", "emoji": "😊"},
    "sad": {"label": "Sad", "emoji": "😢"},
    "angry": {"label": "Angry", "emoji": "😠"},
    "fear": {"label": "Fear", "emoji": "😨"},
    "excited": {"label": "Excited", "emoji": "🤩"},
    "disgust": {"label": "Disgust", "emoji": "🤢"},
    "surprise": {"label": "Surprise", "emoji": "😲"},
    "neutral": {"label": "Neutral", "emoji": "😌"},
}

STOPWORDS_SET = set(MULTILINGUAL_STOPWORDS) | {
    "very", "just", "really", "too", "so", "also", "then", "than", "with",
    "that", "this", "from", "have", "has", "had", "was", "were", "are",
    "bahut", "bohot", "thoda", "thodi", "kuch", "sab", "ek", "ye", "wo",
    "रहा", "रही", "रहे", "गया", "गई", "गये", "हूँ", "हो", "यह", "वह",
}

TEXT_COLUMN_CANDIDATES = (
    "text", "review", "comment", "message", "sentence", "feedback", "content", "description",
)

app = Flask(__name__, static_folder=None)
app.json.ensure_ascii = False
app.config["MAX_CONTENT_LENGTH"] = MAX_BATCH_BYTES
CORS(app)

# Global artifacts loaded at startup and auto-reloaded if retrained on disk
model: Any = None
offensive_model: Any = None
vectorizer: Any = None
emotion_model: Any = None
emotion_vectorizer: Any = None
metrics: dict[str, Any] = {}
word_feature_names: list[str] = []
word_feature_count: int = 0
sentiment_word_coefs: np.ndarray | None = None
load_error: str | None = None
loaded_mtimes: dict[str, float] = {}
loaded_at: str | None = None
_reload_lock = threading.Lock()


def get_vocab_size(vec: Any) -> int:
    """Return total feature count for TfidfVectorizer or FeatureUnion."""
    if isinstance(vec, FeatureUnion):
        return int(
            sum(
                len(tr.vocabulary_)
                for _, tr in vec.transformer_list
                if hasattr(tr, "vocabulary_")
            )
        )
    if hasattr(vec, "vocabulary_"):
        return int(len(vec.vocabulary_))
    return 0


def _extract_word_explainability(
    clf: Any, vec: Any
) -> tuple[list[str], int, np.ndarray | None]:
    """Extract averaged linear model coefficients for honest word-level explanations."""
    try:
        if not isinstance(vec, FeatureUnion):
            return [], 0, None
        word_vec = dict(vec.transformer_list).get("word")
        if word_vec is None or not hasattr(word_vec, "get_feature_names_out"):
            return [], 0, None
        names = list(word_vec.get_feature_names_out())
        n_words = len(names)

        coefs_list: list[np.ndarray] = []
        if hasattr(clf, "calibrated_classifiers_"):
            for cc in clf.calibrated_classifiers_:
                est = getattr(cc, "estimator", None)
                if est is not None and hasattr(est, "coef_"):
                    coefs_list.append(np.asarray(est.coef_)[:, :n_words])
        elif hasattr(clf, "coef_"):
            coefs_list.append(np.asarray(clf.coef_)[:, :n_words])

        if not coefs_list:
            return names, n_words, None
        return names, n_words, np.mean(coefs_list, axis=0)
    except Exception:
        return [], 0, None


def _current_artifact_mtimes() -> dict[str, float]:
    out: dict[str, float] = {}
    for key, path in (
        ("model", MODEL_PATH),
        ("vectorizer", VECTORIZER_PATH),
        ("offensive_model", OFFENSIVE_MODEL_PATH),
        ("emotion_model", EMOTION_MODEL_PATH),
        ("emotion_vectorizer", EMOTION_VECTORIZER_PATH),
        ("metrics", METRICS_PATH),
    ):
        out[key] = path.stat().st_mtime if path.exists() else 0.0
    return out


def ensure_artifacts_fresh() -> None:
    """Automatically reload artifacts whenever retrained files change on disk."""
    if _current_artifact_mtimes() != loaded_mtimes or model is None or vectorizer is None:
        with _reload_lock:
            if (
                _current_artifact_mtimes() != loaded_mtimes
                or model is None
                or vectorizer is None
            ):
                load_artifacts()


def load_artifacts() -> None:
    global model, offensive_model, vectorizer, emotion_model, emotion_vectorizer
    global metrics, load_error, word_feature_names, word_feature_count
    global sentiment_word_coefs, _word_vocab_set, loaded_mtimes, loaded_at
    try:
        if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
            raise FileNotFoundError(
                "Trained model files (model.pkl / vectorizer.pkl) not found. "
                "Please run `python train_model.py` inside the backend folder first."
            )
        new_mtimes = _current_artifact_mtimes()
        new_model = joblib.load(MODEL_PATH)
        new_vectorizer = joblib.load(VECTORIZER_PATH)
        new_off_model = (
            joblib.load(OFFENSIVE_MODEL_PATH) if OFFENSIVE_MODEL_PATH.exists() else None
        )
        new_emo_model = (
            joblib.load(EMOTION_MODEL_PATH) if EMOTION_MODEL_PATH.exists() else None
        )
        new_emo_vec = (
            joblib.load(EMOTION_VECTORIZER_PATH)
            if EMOTION_VECTORIZER_PATH.exists()
            else None
        )
        new_metrics = (
            json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            if METRICS_PATH.exists()
            else {}
        )
        w_names, w_count, w_coefs = _extract_word_explainability(
            new_model, new_vectorizer
        )
        model = new_model
        vectorizer = new_vectorizer
        offensive_model = new_off_model
        emotion_model = new_emo_model
        emotion_vectorizer = new_emo_vec
        metrics = new_metrics
        word_feature_names = w_names
        word_feature_count = w_count
        sentiment_word_coefs = w_coefs
        _word_vocab_set = set(w_names)
        loaded_mtimes = new_mtimes
        loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        load_error = None
    except Exception as exc:
        model = None
        offensive_model = None
        vectorizer = None
        emotion_model = None
        emotion_vectorizer = None
        word_feature_names = []
        word_feature_count = 0
        sentiment_word_coefs = None
        load_error = str(exc)


def build_explanation(
    features: Any,
    prediction: str,
    confidence: float,
    offensive_status: str,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Build a short explanation grounded in active linear model word weights."""
    top_terms: list[str] = []
    feature_weights: list[dict[str, Any]] = []
    if sentiment_word_coefs is not None and word_feature_count > 0:
        classes = [str(c).lower() for c in model.classes_]
        if prediction in classes:
            cls_idx = classes.index(prediction)
            x_word = features[0, :word_feature_count]
            indices = x_word.indices
            values = x_word.data
            if len(indices) > 0:
                contributions = values * sentiment_word_coefs[cls_idx, indices]
                ranked = sorted(
                    zip(indices, contributions), key=lambda pair: abs(pair[1]), reverse=True
                )
                for feat_idx, score in ranked:
                    if score > 0 and feat_idx < len(word_feature_names):
                        term = word_feature_names[feat_idx]
                        if term not in top_terms:
                            top_terms.append(term)
                            feature_weights.append(
                                {
                                    "term": term,
                                    "weight": round(float(score), 4),
                                    "direction": prediction,
                                }
                            )
                    if len(top_terms) >= 5:
                        break

    label = SENTIMENT_META.get(prediction, {"label": prediction.title()})["label"]
    conf_pct = f"{confidence * 100:.1f}%"
    if top_terms:
        terms_text = ", ".join(f'"{t}"' for t in top_terms[:3])
        base = f"Predicted {label} ({conf_pct}) primarily influenced by: {terms_text}."
    else:
        base = f"Predicted {label} ({conf_pct}) from combined word and character n-gram patterns."

    if offensive_status == "offensive":
        base += " Flagged as potentially offensive or disrespectful language."
    elif prediction == "negative":
        base += " Treated as a non-offensive negative opinion or complaint."
    return base, top_terms, feature_weights


def analyze_single_text(
    text: str, language_hint: str = "auto", include_aspects: bool = True
) -> dict[str, Any]:
    """Run language detection, sentiment, offensive, and emotion ML inference."""
    lang_info = detect_language(text, language_hint)
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError(
            "Please enter meaningful text containing English letters, "
            "Hindi (Devanagari) characters, or numbers."
        )

    features = vectorizer.transform([cleaned])
    prediction = str(model.predict(features)[0]).lower()
    probabilities = model.predict_proba(features)[0]
    class_labels = [str(c).lower() for c in model.classes_]

    raw_scores = {
        label: round(float(prob), 4)
        for label, prob in zip(class_labels, probabilities)
    }
    scores = {
        "positive": raw_scores.get("positive", 0.0),
        "neutral": raw_scores.get("neutral", 0.0),
        "negative": raw_scores.get("negative", 0.0),
    }
    confidence = scores.get(prediction, max(scores.values(), default=0.0))
    meta = SENTIMENT_META.get(prediction, {"label": prediction.title(), "emoji": "🔎"})

    # Separate stacked ML offensive language detection
    offensive_status = "non-offensive"
    offensive_confidence = 0.0
    offensive_scores = {"non-offensive": 1.0, "offensive": 0.0}
    if offensive_model is not None:
        off_input = (
            hstack([features, csr_matrix(probabilities.reshape(1, -1))], format="csr")
            if metrics.get("offensive_uses_sentiment_probs")
            else features
        )
        off_pred = str(offensive_model.predict(off_input)[0]).lower()
        off_probs = offensive_model.predict_proba(off_input)[0]
        off_classes = [str(c).lower() for c in offensive_model.classes_]
        offensive_scores = {
            lbl: round(float(pr), 4) for lbl, pr in zip(off_classes, off_probs)
        }
        offensive_status = "offensive" if off_pred == "offensive" else "non-offensive"
        offensive_confidence = offensive_scores.get(
            offensive_status, max(offensive_scores.values(), default=0.0)
        )
    off_meta = OFFENSIVE_META[offensive_status]

    # Separate ML emotion detection (happiness/excitement/anger/sadness/frustration/neutral)
    emotion = "neutral"
    emotion_confidence = 0.0
    emotion_scores: dict[str, float] = {}
    if emotion_model is not None and emotion_vectorizer is not None:
        emo_feats = emotion_vectorizer.transform([cleaned])
        emo_pred = str(emotion_model.predict(emo_feats)[0]).lower()
        emo_probs = emotion_model.predict_proba(emo_feats)[0]
        emo_classes = [str(c).lower() for c in emotion_model.classes_]
        emotion_scores = {
            lbl: round(float(pr), 4) for lbl, pr in zip(emo_classes, emo_probs)
        }
        emotion = emo_pred if emo_pred in EMOTION_META else "neutral"
        emotion_confidence = emotion_scores.get(
            emotion, max(emotion_scores.values(), default=0.0)
        )
    emo_meta = EMOTION_META.get(emotion, {"label": emotion.title(), "emoji": "🙂"})

    explanation, top_features, top_feature_weights = build_explanation(
        features, prediction, confidence, offensive_status
    )

    aspects: list[dict[str, Any]] = []
    if include_aspects:
        aspects = extract_aspect_sentiments(
            text,
            lambda clause, lh: analyze_single_text(clause, lh, include_aspects=False),
            language_hint,
        )

    # Genuine ML-derived mixed-emotion nuance when contrasting aspect polarities appear
    aspect_sents = {a.get("sentiment") for a in aspects}
    mixed_emotions = bool("positive" in aspect_sents and "negative" in aspect_sents)
    mixed_emotion_summary: str | None = None
    if mixed_emotions:
        parts = [
            f"{a.get('emotion_emoji') or ''} {a.get('emotion_label') or a.get('emotion')} ({a.get('aspect')})".strip()
            for a in aspects
            if a.get("emotion")
        ]
        if parts:
            mixed_emotion_summary = "Mixed: " + " · ".join(parts[:3])

    sarcasm = detect_sarcasm(text, prediction, aspects) if include_aspects else None

    # Estimate word-level OOV rate against loaded TF-IDF vocabulary for drift monitoring
    oov_rate = 0.0
    if word_feature_names:
        toks = [t for t in cleaned.split() if len(t) >= 2 and not t.isdigit()]
        if toks:
            vocab_set = _word_vocab_set
            oov_cnt = sum(1 for t in toks if t not in vocab_set)
            oov_rate = round(oov_cnt / len(toks), 4)

    return {
        "text": text,
        "cleaned_text": cleaned,
        "sentiment": prediction,
        "label": meta["label"],
        "emoji": meta["emoji"],
        "confidence": round(confidence, 4),
        "confidence_percent": round(confidence * 100, 1),
        "scores": scores,
        "word_count": len(text.split()),
        "language": lang_info["language"],
        "language_label": lang_info["language_label"],
        "language_mode": lang_info["language_mode"],
        "is_mixed": lang_info["is_mixed"],
        "language_supported": lang_info.get("language_supported", True),
        "detected_script": lang_info.get("detected_script", "latin"),
        "language_confidence": lang_info.get("language_confidence", 0.85),
        "language_warning": lang_info.get("language_warning"),
        "offensive_status": offensive_status,
        "offensive_label": off_meta["label"],
        "is_offensive": off_meta["is_offensive"],
        "offensive_confidence": round(offensive_confidence, 4),
        "offensive_scores": offensive_scores,
        "emotion": emotion,
        "emotion_label": emo_meta["label"],
        "emotion_emoji": emo_meta["emoji"],
        "emotion_confidence": round(emotion_confidence, 4),
        "emotion_scores": emotion_scores,
        "explanation": explanation,
        "top_features": top_features,
        "top_feature_weights": top_feature_weights,
        "aspects": aspects,
        "mixed_emotions": mixed_emotions,
        "mixed_emotion_summary": mixed_emotion_summary,
        "sarcasm": sarcasm,
        "oov_rate": oov_rate,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def compute_word_cloud(
    items: list[dict[str, Any]], max_words: int = 55
) -> list[dict[str, Any]]:
    """Compute real word frequencies & dominant sentiment from analyzed records."""
    counts: Counter[str] = Counter()
    sent_breakdown: dict[str, Counter[str]] = defaultdict(Counter)

    for item in items:
        raw_text = str(item.get("text") or "")
        sentiment = str(item.get("sentiment") or "neutral").lower()
        if sentiment not in SENTIMENT_META:
            sentiment = "neutral"
        cleaned = clean_text(raw_text)
        for token in cleaned.split():
            if len(token) < 2 or token.isdigit() or token in STOPWORDS_SET:
                continue
            counts[token] += 1
            sent_breakdown[token][sentiment] += 1

    cloud: list[dict[str, Any]] = []
    for word, cnt in counts.most_common(max_words):
        sb = sent_breakdown[word]
        dom_sent = sb.most_common(1)[0][0]
        cloud.append(
            {
                "word": word,
                "count": int(cnt),
                "sentiment": dom_sent,
                "breakdown": {
                    "positive": int(sb.get("positive", 0)),
                    "neutral": int(sb.get("neutral", 0)),
                    "negative": int(sb.get("negative", 0)),
                },
            }
        )
    return cloud


@app.after_request
def disable_api_and_asset_cache(response):
    if (
        request.path.startswith("/api/")
        or request.path.startswith("/modules/")
        or request.path in ("/", "/style.css", "/script.js")
    ):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


_word_vocab_set: set[str] = set()
load_artifacts()

app.register_blueprint(
    create_advanced_blueprint(
        get_runtime=lambda: {
            "model": model,
            "vectorizer": vectorizer,
            "load_error": load_error,
        },
        analyze_fn=analyze_single_text,
    )
)


@app.route("/modules/<path:filename>")
def frontend_modules(filename: str):
    return send_from_directory(str(FRONTEND_DIR / "modules"), filename)


@app.route("/")
def index():
    return send_from_directory(str(FRONTEND_DIR), "index.html")


@app.route("/style.css")
def stylesheet():
    return send_from_directory(str(FRONTEND_DIR), "style.css")


@app.route("/script.js")
def javascript():
    return send_from_directory(str(FRONTEND_DIR), "script.js")


@app.route("/ripple-logo.svg")
def ripple_logo():
    return send_from_directory(str(FRONTEND_DIR), "ripple-logo.svg", mimetype="image/svg+xml")


@app.route("/api/health", methods=["GET"])
def health():
    ensure_artifacts_fresh()
    if model is None or vectorizer is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "model_loaded": False,
                    "error": load_error or "Model artifacts are not loaded.",
                }
            ),
            503,
        )

    return jsonify(
        {
            "status": "ok",
            "model_loaded": True,
            "multilingual": bool(metrics.get("multilingual", True)),
            "offensive_detection": offensive_model is not None,
            "emotion_detection": emotion_model is not None,
            "supported_languages": ["auto", "english", "hindi", "hinglish"],
            "supported_upload_formats": sorted(ext.lstrip(".") for ext in ALLOWED_EXTENSIONS),
            "speech_to_text": get_stt_status(),
            "language_labels": LANGUAGE_LABELS,
            "emotion_labels": EMOTION_META,
            "algorithm": metrics.get(
                "algorithm", "Hybrid Word(1-2)+Char(3-5) + Calibrated Linear SVM"
            ),
            "offensive_algorithm": metrics.get("offensive_algorithm"),
            "emotion_algorithm": metrics.get("emotion_algorithm"),
            "classes": [str(c) for c in model.classes_],
            "vocabulary_size": get_vocab_size(vectorizer),
            "model_loaded_at": loaded_at,
            "metrics": metrics,
        }
    )


@app.route("/api/voice-status", methods=["GET"])
def voice_status():
    """Return local offline speech-to-text engine availability & supported formats."""
    return jsonify(get_stt_status())


@app.route("/api/transcribe", methods=["POST"])
def transcribe_audio():
    """Transcribe uploaded audio locally with faster-whisper and optionally run sentiment analysis."""
    ensure_artifacts_fresh()
    uploaded = request.files.get("audio") or request.files.get("file")
    if uploaded is None:
        return (
            jsonify(
                {
                    "error": (
                        "No audio file received. Record with the microphone or upload "
                        "a WebM, WAV, MP3, OGG, M4A, or FLAC audio file."
                    )
                }
            ),
            400,
        )

    language_hint = (request.form.get("language") or "auto").strip().lower()
    should_analyze = (request.form.get("analyze") or "true").strip().lower() not in (
        "false",
        "0",
        "no",
    )

    try:
        raw_bytes = uploaded.read()
        stt_result = transcribe_audio_bytes(
            filename=uploaded.filename or "recording.webm",
            raw_bytes=raw_bytes,
            mimetype=uploaded.mimetype,
            language_hint=language_hint,
        )
    except SpeechTranscriptionError as exc:
        msg = str(exc)
        status_code = 503 if ("not installed" in msg.lower() or "failed to load" in msg.lower()) else 400
        return jsonify({"error": msg}), status_code
    except Exception as exc:
        app.logger.exception("Audio transcription failed: %s", exc)
        return (
            jsonify({"error": "Unexpected server error while transcribing audio."}),
            500,
        )

    transcript = stt_result["text"]
    analysis = None
    if should_analyze:
        if model is None or vectorizer is None:
            return (
                jsonify(
                    {
                        "error": load_error or "Sentiment model is not loaded.",
                        "transcript": transcript,
                        "text": transcript,
                        "stt": stt_result,
                    }
                ),
                503,
            )
        # Keep auto-detect for Hinglish/mixed speech; pass explicit hint only if unambiguous
        if language_hint.startswith("en"):
            sent_lang = "english"
        elif language_hint.startswith("hi") and not language_hint.startswith("hing"):
            # Whisper outputs Devanagari for Hindi, or Roman if mixed — let auto detect handle mixed cleanly
            sent_lang = "auto"
        else:
            sent_lang = "auto"
        try:
            analysis = analyze_single_text(transcript, sent_lang)
        except ValueError as ve:
            return (
                jsonify(
                    {
                        "status": "partial",
                        "transcript": transcript,
                        "text": transcript,
                        "stt": stt_result,
                        "analysis": None,
                        "warning": str(ve),
                    }
                ),
                200,
            )

    return jsonify(
        {
            "status": "ok",
            "transcript": transcript,
            "text": transcript,
            "stt": stt_result,
            "analysis": analysis,
        }
    )


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    ensure_artifacts_fresh()
    if model is None:
        return jsonify({"error": load_error or "Models not loaded."}), 503
    return jsonify(metrics)


@app.route("/api/sample-csv", methods=["GET"])
def sample_csv():
    """Return a clean sample multilingual CSV so users can try bulk upload instantly."""
    rows = [
        ("text", "source"),
        ("I absolutely love this app, super fast and reliable!", "App Review"),
        ("OMG I am so excited for our concert trip tonight!", "Social Media"),
        ("Delivery was delayed by three days and the box arrived damaged.", "Customer Feedback"),
        ("The meeting is scheduled for tomorrow at ten AM.", "Office"),
        ("You are a hypocrite and completely dishonest!", "Comment"),
        ("I feel really sad and lonely missing home tonight.", "Social Media"),
        ("This website keeps crashing during checkout, so frustrating!", "Support Ticket"),
        ("यह फिल्म वाकई शानदार है, बहुत मज़ा आया!", "Movie Review"),
        ("तुम बहुत घटिया इंसान हो, शर्म आनी चाहिए।", "Comment"),
        ("आज मौसम सामान्य है और ट्रेन समय पर आई।", "Everyday"),
        ("यह फोन दो दिन में खराब हो गया, बहुत निराशा हुई।", "Product Review"),
        ("मेरा मन आज बहुत उदास और भारी है।", "Personal"),
        ("Ye movie ekdam mast hai, full paisa vasool!", "Movie Review"),
        ("Tum bahut badsurat aur bewakoof ho.", "Comment"),
        ("WiFi baar baar disconnect ho raha hai, bahut pareshan ho gaya!", "Support Ticket"),
        ("Parcel Tuesday dopahar deliver ho gaya tha.", "Delivery"),
        ("Doston ke saath dinner karke bahut sukoon aur khushi mili.", "Personal"),
        ("Hum match jeet gaye yaar! Full excitement aur josh!", "Social Media"),
    ]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows(rows)
    csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
    return Response(
        csv_bytes,
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": "attachment; filename=sample_multilingual_reviews.csv"
        },
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    ensure_artifacts_fresh()
    if model is None or vectorizer is None:
        return (
            jsonify(
                {
                    "error": load_error
                    or "Model is not loaded. Run `python train_model.py` first."
                }
            ),
            503,
        )

    if not request.is_json:
        return (
            jsonify({"error": "Request body must be valid JSON with a 'text' field."}),
            400,
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "text" not in payload:
        return (
            jsonify({"error": "Missing required field 'text' in request body."}),
            400,
        )

    raw_text = payload.get("text")
    if not isinstance(raw_text, str):
        return jsonify({"error": "Field 'text' must be a string."}), 400

    language_hint = payload.get("language", "auto")
    if not isinstance(language_hint, str):
        return jsonify({"error": "Field 'language' must be a string."}), 400
    language_hint = language_hint.strip().lower() or "auto"
    if language_hint not in SUPPORTED_LANGUAGES:
        return (
            jsonify(
                {
                    "error": (
                        "Unsupported language option. Choose one of: "
                        "auto, english, hindi, hinglish."
                    )
                }
            ),
            400,
        )

    text = raw_text.strip()
    if not text:
        return (
            jsonify(
                {
                    "error": (
                        "Please enter a sentence in English, Hindi (हिंदी), "
                        "or Hinglish before analyzing."
                    )
                }
            ),
            400,
        )

    if len(text) > MAX_TEXT_LENGTH:
        return (
            jsonify(
                {
                    "error": (
                        f"Text is too long ({len(text):,} characters). "
                        f"Please keep it under {MAX_TEXT_LENGTH:,} characters."
                    )
                }
            ),
            400,
        )

    try:
        res = analyze_single_text(text, language_hint)
        try:
            sarc = res.get("sarcasm") or {}
            record_prediction_event(
                sentiment=res["sentiment"],
                language=res["language"],
                confidence=res["confidence"],
                word_count=res["word_count"],
                oov_rate=res.get("oov_rate", 0.0),
                is_offensive=res["is_offensive"],
                sarcasm_status=str(sarc.get("status") or "unlikely"),
                source="single",
            )
        except Exception:
            pass
        return jsonify(res)
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as exc:
        app.logger.exception("Prediction failed: %s", exc)
        return (
            jsonify({"error": "An unexpected error occurred while analyzing the text."}),
            500,
        )


@app.route("/api/preview-csv", methods=["POST"])
def preview_csv():
    """Validate an uploaded CSV file and return columns + first 5 rows preview."""
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded. Please choose a .csv file."}), 400

    uploaded = request.files["file"]
    try:
        filename = validate_filename_and_mime(uploaded.filename or "", uploaded.mimetype)
        raw_bytes = uploaded.read()
        if len(raw_bytes) > MAX_CSV_BYTES:
            return jsonify({"error": "CSV file is too large. Maximum single CSV size is 5 MB."}), 413
        preview = build_csv_preview(filename, raw_bytes, max_preview_rows=5)
        preview["max_rows_limit"] = MAX_CSV_ROWS
        preview["will_truncate"] = preview["total_rows"] > MAX_CSV_ROWS
        return jsonify(preview)
    except CsvValidationError as exc:
        return jsonify({"error": str(exc), "columns": exc.columns}), 400
    except Exception as exc:
        app.logger.exception("CSV preview failed: %s", exc)
        return jsonify({"error": "Unable to preview this CSV file. Please check its format."}), 500


@app.route("/api/analyze-csv", methods=["POST"])
def analyze_csv():
    """Bulk analyze texts from a validated CSV file (up to 1,000 rows / 5 MB).

    Preserves all original CSV columns and adds predicted_sentiment, confidence_score,
    language, emotion, and offensive_status fields.
    """
    ensure_artifacts_fresh()
    if model is None or vectorizer is None:
        return jsonify({"error": load_error or "Models not loaded."}), 503

    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded. Please choose a .csv file."}), 400

    uploaded = request.files["file"]
    language_hint = (request.form.get("language") or "auto").strip().lower()
    if language_hint not in SUPPORTED_LANGUAGES:
        language_hint = "auto"
    requested_col = (request.form.get("column") or "").strip()

    try:
        filename = validate_filename_and_mime(uploaded.filename or "", uploaded.mimetype)
        raw_bytes = uploaded.read()
        if len(raw_bytes) > MAX_CSV_BYTES:
            return jsonify({"error": "CSV file is too large. Maximum single CSV size is 5 MB."}), 413
        columns, data_rows, encoding, delimiter = parse_csv_rows(raw_bytes)

        if requested_col:
            matched_col = next(
                (c for c in columns if c.lower() == requested_col.lower()), None
            )
            if not matched_col:
                return (
                    jsonify(
                        {
                            "error": (
                                f"Column '{requested_col}' was not found. "
                                f"Available columns: {', '.join(columns)}"
                            ),
                            "columns": columns,
                        }
                    ),
                    400,
                )
            text_col = matched_col
        else:
            text_col, _ = detect_text_column(columns, data_rows)

        results: list[dict[str, Any]] = []
        skipped = 0
        truncated = False
        sent_counts: Counter[str] = Counter()
        lang_counts: Counter[str] = Counter()
        emo_counts: Counter[str] = Counter()
        off_count = 0
        conf_sum = 0.0

        for row_idx, row in enumerate(data_rows, start=1):
            if len(results) >= MAX_CSV_ROWS:
                truncated = True
                break
            txt = str(row.get(text_col, "") or "").strip()
            if not txt:
                skipped += 1
                continue
            if len(txt) > MAX_TEXT_LENGTH:
                txt = txt[:MAX_TEXT_LENGTH]
            try:
                res = analyze_single_text(txt, language_hint)
            except ValueError:
                skipped += 1
                continue

            res["row"] = row_idx
            res["predicted_sentiment"] = res["label"]
            res["confidence_score"] = res["confidence_percent"]
            res["original_row"] = row
            results.append(res)
            try:
                sarc = res.get("sarcasm") or {}
                record_prediction_event(
                    sentiment=res["sentiment"],
                    language=res["language"],
                    confidence=res["confidence"],
                    word_count=res["word_count"],
                    oov_rate=res.get("oov_rate", 0.0),
                    is_offensive=res["is_offensive"],
                    sarcasm_status=str(sarc.get("status") or "unlikely"),
                    source="csv",
                )
            except Exception:
                pass
            sent_counts[res["sentiment"]] += 1
            lang_counts[res["language"]] += 1
            emo_counts[res["emotion"]] += 1
            if res["is_offensive"]:
                off_count += 1
            conf_sum += res["confidence"]

        if not results:
            return (
                jsonify(
                    {
                        "error": (
                            f"No valid text rows found in column '{text_col}'. "
                            "Please choose a column containing sentences."
                        ),
                        "columns": columns,
                    }
                ),
                400,
            )

        total = len(results)
        summary = {
            "total_rows_in_file": len(data_rows),
            "total_analyzed": total,
            "skipped_rows": skipped,
            "truncated": truncated,
            "max_rows_limit": MAX_CSV_ROWS,
            "encoding": encoding,
            "delimiter": "TAB" if delimiter == "\t" else delimiter,
            "positive": int(sent_counts["positive"]),
            "neutral": int(sent_counts["neutral"]),
            "negative": int(sent_counts["negative"]),
            "positive_pct": round(sent_counts["positive"] / total * 100, 1),
            "neutral_pct": round(sent_counts["neutral"] / total * 100, 1),
            "negative_pct": round(sent_counts["negative"] / total * 100, 1),
            "offensive": int(off_count),
            "offensive_pct": round(off_count / total * 100, 1),
            "avg_confidence_pct": round((conf_sum / total) * 100, 1),
            "languages": dict(sorted(lang_counts.items())),
            "emotions": dict(sorted(emo_counts.items())),
        }

        word_cloud = compute_word_cloud(results, max_words=55)

        return jsonify(
            {
                "filename": filename,
                "columns": columns,
                "original_columns": columns,
                "text_column": text_col,
                "summary": summary,
                "word_cloud": word_cloud,
                "results": results,
            }
        )
    except CsvValidationError as exc:
        return jsonify({"error": str(exc), "columns": exc.columns}), 400
    except Exception as exc:
        app.logger.exception("CSV analysis failed: %s", exc)
        return (
            jsonify({"error": "Failed to parse or analyze the CSV file."}),
            500,
        )


def _disambiguate_filename(safe_name: str, seen: dict[str, int]) -> str:
    """Ensure unique source labels when multiple uploaded files share a basename."""
    key = safe_name.lower()
    count = seen.get(key, 0) + 1
    seen[key] = count
    if count == 1:
        return safe_name
    p = Path(safe_name)
    return f"{p.stem} ({count}){p.suffix}"


def _read_uploaded_batch(file_storages: list[Any]) -> tuple[list[tuple[str, str, bytes]], list[dict[str, str]]]:
    """Validate batch count & total byte limits while preserving sanitized names."""
    if not file_storages:
        raise FileExtractionError("No files uploaded. Please select one or more CSV, TXT, PDF, or DOCX files.")
    if len(file_storages) > MAX_FILES_PER_BATCH:
        raise FileExtractionError(
            f"Too many files selected ({len(file_storages)}). Maximum is {MAX_FILES_PER_BATCH} files per batch."
        )

    valid_reads: list[tuple[str, str, bytes]] = []
    skipped: list[dict[str, str]] = []
    seen_names: dict[str, int] = {}
    total_bytes = 0

    for fs in file_storages:
        raw_name = fs.filename or ""
        safe_base = sanitize_filename(raw_name)
        display_name = _disambiguate_filename(safe_base, seen_names)
        raw_bytes = fs.read()
        total_bytes += len(raw_bytes)
        if total_bytes > MAX_BATCH_BYTES:
            raise FileExtractionError(
                f"Total upload size exceeds {MAX_BATCH_BYTES // (1024 * 1024)} MB limit. "
                "Please remove some files and try again."
            )
        valid_reads.append((display_name, raw_name, raw_bytes))

    return valid_reads, skipped


@app.route("/api/preview-files", methods=["POST"])
def preview_files():
    """Validate and preview extracted text from multiple CSV/TXT/PDF/DOCX files."""
    uploads = request.files.getlist("files") or request.files.getlist("file")
    try:
        batch, skipped_files = _read_uploaded_batch(uploads)
    except FileExtractionError as exc:
        return jsonify({"error": str(exc)}), 400

    preview_items: list[dict[str, Any]] = []
    total_segments = 0

    for display_name, raw_name, raw_bytes in batch:
        try:
            payload = extract_file_payload(raw_name, raw_bytes)
            # Drop full segments list from preview response to keep payload compact
            item: dict[str, Any] = {
                "file_key": display_name,
                "filename": display_name,
                "file_type": payload["file_type"],
                "file_size_bytes": payload["file_size_bytes"],
                "total_segments": payload["total_segments"],
                "preview_snippets": payload["preview_snippets"],
            }
            for opt_key in (
                "encoding",
                "delimiter",
                "columns",
                "suggested_column",
                "column_confident",
                "preview_rows",
                "page_count",
                "paragraph_count",
                "table_count",
            ):
                if opt_key in payload:
                    item[opt_key] = payload[opt_key]
            preview_items.append(item)
            total_segments += int(payload["total_segments"])
        except FileExtractionError as exc:
            skipped_files.append({"filename": display_name, "reason": str(exc)})
        except Exception as exc:
            app.logger.exception("Preview extraction failed for %s: %s", display_name, exc)
            skipped_files.append({"filename": display_name, "reason": "Unexpected error while reading file."})

    if not preview_items:
        return (
            jsonify(
                {
                    "error": "None of the uploaded files could be read. Check the skipped file reasons below.",
                    "files": [],
                    "skipped_files": skipped_files,
                    "total_files": len(batch),
                    "valid_files": 0,
                    "total_segments": 0,
                }
            ),
            400,
        )

    return jsonify(
        {
            "files": preview_items,
            "skipped_files": skipped_files,
            "total_files": len(batch),
            "valid_files": len(preview_items),
            "total_segments": total_segments,
            "max_files_limit": MAX_FILES_PER_BATCH,
            "max_file_mb": MAX_FILE_BYTES // (1024 * 1024),
            "max_batch_mb": MAX_BATCH_BYTES // (1024 * 1024),
            "max_segments_limit": MAX_SEGMENTS_PER_BATCH,
            "will_truncate": total_segments > MAX_SEGMENTS_PER_BATCH,
        }
    )


@app.route("/api/analyze-files", methods=["POST"])
def analyze_files():
    """Extract and analyze text across multiple CSV/TXT/PDF/DOCX files using existing ML pipeline."""
    ensure_artifacts_fresh()
    if model is None or vectorizer is None:
        return jsonify({"error": load_error or "Models not loaded."}), 503

    uploads = request.files.getlist("files") or request.files.getlist("file")
    language_hint = (request.form.get("language") or "auto").strip().lower()
    if language_hint not in SUPPORTED_LANGUAGES:
        language_hint = "auto"

    column_map: dict[str, str] = {}
    raw_col_map = (request.form.get("column_map") or "").strip()
    if raw_col_map:
        try:
            parsed_map = json.loads(raw_col_map)
            if isinstance(parsed_map, dict):
                column_map = {str(k): str(v) for k, v in parsed_map.items() if v}
        except json.JSONDecodeError:
            return jsonify({"error": "Invalid column_map JSON payload."}), 400

    try:
        batch, skipped_files = _read_uploaded_batch(uploads)
    except FileExtractionError as exc:
        return jsonify({"error": str(exc)}), 400

    results: list[dict[str, Any]] = []
    per_file_summary: list[dict[str, Any]] = []
    sent_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    emo_counts: Counter[str] = Counter()
    off_count = 0
    skipped_rows = 0
    truncated = False
    conf_sum = 0.0

    for display_name, raw_name, raw_bytes in batch:
        if len(results) >= MAX_SEGMENTS_PER_BATCH:
            truncated = True
            skipped_files.append(
                {
                    "filename": display_name,
                    "reason": f"Batch limit of {MAX_SEGMENTS_PER_BATCH:,} segments reached.",
                }
            )
            continue

        override_col = column_map.get(display_name) or column_map.get(sanitize_filename(raw_name))
        try:
            payload = extract_file_payload(raw_name, raw_bytes, csv_column_override=override_col)
        except FileExtractionError as exc:
            skipped_files.append({"filename": display_name, "reason": str(exc)})
            continue
        except Exception as exc:
            app.logger.exception("Extraction failed for %s: %s", display_name, exc)
            skipped_files.append({"filename": display_name, "reason": "Unexpected error while extracting text."})
            continue

        file_sent: Counter[str] = Counter()
        file_analyzed = 0
        file_skipped = 0
        file_off = 0
        file_conf_sum = 0.0

        for seg_idx, seg in enumerate(payload["segments"], start=1):
            if len(results) >= MAX_SEGMENTS_PER_BATCH:
                truncated = True
                break
            txt = str(seg or "").strip()
            if not txt:
                skipped_rows += 1
                file_skipped += 1
                continue
            if len(txt) > MAX_TEXT_LENGTH:
                txt = txt[:MAX_TEXT_LENGTH]
            try:
                res = analyze_single_text(txt, language_hint)
            except ValueError:
                skipped_rows += 1
                file_skipped += 1
                continue

            res["row"] = len(results) + 1
            res["segment_index"] = seg_idx
            res["source_filename"] = display_name
            res["file_type"] = payload["file_type"]
            res["predicted_sentiment"] = res["label"]
            res["confidence_score"] = res["confidence_percent"]
            results.append(res)

            sent_counts[res["sentiment"]] += 1
            lang_counts[res["language"]] += 1
            emo_counts[res["emotion"]] += 1
            file_sent[res["sentiment"]] += 1
            file_analyzed += 1
            file_conf_sum += res["confidence"]
            conf_sum += res["confidence"]
            if res["is_offensive"]:
                off_count += 1
                file_off += 1

        if file_analyzed == 0 and not truncated:
            skipped_files.append({"filename": display_name, "reason": "No analyzable text segments found."})
            continue

        if file_analyzed > 0:
            per_file_summary.append(
                {
                    "filename": display_name,
                    "file_type": payload["file_type"],
                    "file_size_bytes": payload["file_size_bytes"],
                    "text_column": payload.get("suggested_column"),
                    "total_analyzed": file_analyzed,
                    "skipped_rows": file_skipped,
                    "positive": int(file_sent["positive"]),
                    "neutral": int(file_sent["neutral"]),
                    "negative": int(file_sent["negative"]),
                    "offensive": int(file_off),
                    "avg_confidence_pct": round((file_conf_sum / file_analyzed) * 100, 1),
                }
            )

    if not results:
        return (
            jsonify(
                {
                    "error": "No valid text could be analyzed from the uploaded files.",
                    "skipped_files": skipped_files,
                }
            ),
            400,
        )

    total = len(results)
    summary = {
        "total_files_uploaded": len(batch),
        "files_analyzed": len(per_file_summary),
        "files_skipped": len(skipped_files),
        "total_analyzed": total,
        "skipped_rows": skipped_rows,
        "truncated": truncated,
        "max_segments_limit": MAX_SEGMENTS_PER_BATCH,
        "positive": int(sent_counts["positive"]),
        "neutral": int(sent_counts["neutral"]),
        "negative": int(sent_counts["negative"]),
        "positive_pct": round(sent_counts["positive"] / total * 100, 1),
        "neutral_pct": round(sent_counts["neutral"] / total * 100, 1),
        "negative_pct": round(sent_counts["negative"] / total * 100, 1),
        "offensive": int(off_count),
        "offensive_pct": round(off_count / total * 100, 1),
        "avg_confidence_pct": round((conf_sum / total) * 100, 1),
        "languages": dict(sorted(lang_counts.items())),
        "emotions": dict(sorted(emo_counts.items())),
    }

    return jsonify(
        {
            "summary": summary,
            "per_file_summary": per_file_summary,
            "skipped_files": skipped_files,
            "word_cloud": compute_word_cloud(results, max_words=55),
            "results": results,
        }
    )


@app.route("/api/export-pdf", methods=["POST"])
def export_pdf_report():
    """Generate and download a real executive PDF report with vector charts & table."""
    if not request.is_json:
        return jsonify({"error": "Request body must be valid JSON."}), 400
    payload = request.get_json(silent=True) or {}
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        return jsonify({"error": "No analysis records provided for PDF export."}), 400

    title = str(payload.get("title") or "Sentiment Analyzer — Analysis Report").strip()[:100]
    source_label = str(payload.get("source_label") or "Sentiment Analyzer Workspace").strip()[:80]
    try:
        pdf_bytes = generate_sentiment_pdf(items, report_title=title, source_label=source_label)
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": 'attachment; filename="sentiment_analyzer_report.pdf"'
            },
        )
    except Exception as exc:
        app.logger.exception("PDF report generation failed: %s", exc)
        return jsonify({"error": f"Failed to generate PDF report: {exc}"}), 500


@app.route("/api/wordcloud", methods=["POST"])
def wordcloud_api():
    """Generate dynamic word frequency cloud from submitted analyzed items."""
    if not request.is_json:
        return jsonify({"error": "Request body must be valid JSON."}), 400
    payload = request.get_json(silent=True) or {}
    items = payload.get("items")
    if not isinstance(items, list):
        return jsonify({"error": "Field 'items' must be a list."}), 400
    items = items[:1000]
    return jsonify({"word_cloud": compute_word_cloud(items, max_words=55)})


@app.errorhandler(413)
def payload_too_large(error):
    return (
        jsonify(
            {
                "error": (
                    f"Upload is too large. Maximum batch size is "
                    f"{MAX_BATCH_BYTES // (1024 * 1024)} MB (max {MAX_FILE_BYTES // (1024 * 1024)} MB per file)."
                )
            }
        ),
        413,
    )


@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "API endpoint not found."}), 404
    return send_from_directory(str(FRONTEND_DIR), "index.html")


@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({"error": "HTTP method not allowed for this endpoint."}), 405


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error."}), 500


if __name__ == "__main__":
    print("Starting Sentiment Analyzer server...")
    print("Open http://127.0.0.1:5000 in your browser.")
    app.run(host="127.0.0.1", port=5000, debug=False)
