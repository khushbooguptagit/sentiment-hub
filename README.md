# Multilingual AI Sentiment & Emotion Analysis Suite

A full-stack, feature-rich **Sentiment, Emotion & Offensive Language Analysis Web Application** powered by **Python**, **Flask**, **scikit-learn**, and a modern 5-tab **HTML / CSS / JavaScript** dashboard (zero external CDN chart dependencies — works offline!).

Supports **3 languages** with automatic detection or manual override:
- **English**
- **Hindi (हिंदी / Devanagari)**
- **Hinglish** (Hindi written in English/Roman letters, including mixed English + Hindi)

### Capabilities
- **Sentiment Analysis:** Positive 😊 / Neutral 😐 / Negative 😞 with calibrated confidence %
- **Emotion Detection (8 Classes):** Happy 😊 / Sad 😢 / Angry 😠 / Fear 😨 / Excited 🤩 / Disgust 🤢 / Surprise 😲 / Neutral 😌 (`emotion_model.pkl`, evaluated on 120 separate unseen EN/HI/HING test rows — **91.67%** accuracy, **91.64%** Macro F1)
- **Aspect-Based Sentiment Analysis (ABSA):** Automatically extracts and scores separate opinions inside multi-aspect reviews (e.g., *"The food was excellent but the service was terrible"* → `Food: Positive`, `Service: Negative`) using the real ML model on each clause
- **PDF Report Generation:** Downloadable executive PDF reports (`POST /api/export-pdf`, ReportLab) with summary KPIs, vector Pie & Emotion Bar charts, timestamps, and individual results table
- **Offensive Language Detection:** Offensive / Non-Offensive (`offensive_model.pkl`, stacked with out-of-fold sentiment probabilities)
- **Analytics Dashboard:** Live KPI stats, interactive SVG Donut Chart, Sentiment/Emotion/Language bar charts, and Devanagari-safe **Interactive Word Cloud** (zero hardcoded stats!)
- **Voice Analyzer (Local Offline STT):** Record directly via `MediaRecorder` (or upload WebM/WAV/MP3/OGG/M4A/FLAC) → transcribed **100% locally** on Flask with `faster-whisper` (zero Google cloud speech endpoint / zero API keys required) → automatically analyzed for sentiment, emotion & offensive status
- **Bulk CSV Upload:** Analyze up to 1,000 rows / 5 MB, preview first 5 rows with column selector, preserve all original CSV columns on export, plus downloadable sample CSV
- **Multi-Format File & Folder Upload:** 3-mode upload UI (**Upload CSV**, **Upload Files**, **Upload Folder**) supporting **`.csv`**, **`.txt`**, **`.pdf`**, and **`.docx`** — cumulative multi-file queue, nested folder scanning (`webkitdirectory`) with browser fallback, skipped unsupported/unreadable file reports (including scanned/image-only & encrypted PDFs), extracted text preview, per-file breakdown, and combined CSV export with `source_filename`
- **Timestamped History:** Searchable & filterable local history with delete & CSV export
- **Model Evaluation Tab:** Real Accuracy, Precision, Recall, Macro F1, Negative F1, Offensive F1, Emotion Accuracy/F1, **3×3 Sentiment & 6×6 Emotion Confusion Matrices**, and Model Comparison table measured on separate unseen test sets.

---

## Project Structure

```text
sentiment-analysis-app/
├── frontend/
│   ├── index.html          # 5-tab responsive dashboard UI
│   ├── style.css           # Light/dark theme, charts, matrices & word cloud CSS
│   └── script.js           # API integration, SVG charts, CSV, history & tooltips
├── backend/
│   ├── app.py              # Flask server, auto-reload & full REST API
│   ├── aspect_analyzer.py  # Clause-splitting Aspect-Based Sentiment Analysis (ABSA)
│   ├── report_generator.py # ReportLab executive PDF report generator with vector charts
│   ├── csv_utils.py        # Safe CSV validation, encoding/delimiter detection & preview
│   ├── file_extractor.py   # Safe CSV/TXT/PDF/DOCX validation & text extraction
│   ├── speech_utils.py     # Local offline faster-whisper STT (WebM/WAV/MP3/OGG/M4A/FLAC)
│   ├── text_utils.py       # Unicode-safe cleaning, normalization & language detection
│   ├── train_model.py      # Sentiment & offensive model comparison/training pipeline
│   ├── train_emotion.py    # 6-class emotion model training & evaluation script
│   ├── test_suite.py       # 14-case + context regression suite (34 checks)
│   ├── dataset.csv         # 3,302 balanced training rows (sentiment + offensive)
│   ├── test_dataset.csv    # 240 separate unseen sentiment/offensive test rows
│   ├── emotion_dataset.csv # 648 balanced multilingual emotion training rows
│   ├── emotion_test.csv    # 90 separate unseen emotion test rows
│   ├── model.pkl           # Sentiment model (Calibrated Linear SVM)
│   ├── offensive_model.pkl # Offensive model (Stacked Calibrated Linear SVM)
   ├── emotion_model.pkl   # Emotion model (Multinomial Naive Bayes)
   ├── vectorizer.pkl      # Hybrid Word(1-2) + Char(3-5) TF-IDF FeatureUnion
   ├── emotion_vectorizer.pkl # Emotion Hybrid TF-IDF FeatureUnion
   ├── metrics.json        # Real evaluation, confusion matrices & comparison data
│   └── requirements.txt    # Backend Python dependencies
└── README.md               # Project guide
```

---

## Machine Learning Architecture & Model Comparison

### Why Hybrid Word + Character TF-IDF?
- **Word-level TF-IDF (`1–2` n-grams)** captures meaningful words and **negation phrases** like `not good`, `नहीं आया`, `नहीं पसंद`, `pasand nahi`, `achha nahi`.
- **Character-level TF-IDF (`char_wb 3–5` n-grams)** handles Hindi Devanagari suffixes/inflections and informal Hinglish spelling variants (e.g., `accha`/`acha`/`achha`, `nhi`/`nahin`/`nahi`).
- **Unicode-safe preprocessing (`backend/text_utils.py`)**: keeps Devanagari characters (`\u0900-\u097F`), expands English contractions, normalizes common Hindi/Hinglish spellings, and **never removes negation words** (`not`, `no`, `never`, `नहीं`, `मत`, `कभी नहीं`, `nahi`, `mat`).

### Model Comparison (5-Fold Stratified CV & 80/20 Validation Split, 3,194 rows)

| Model | CV Accuracy | CV Macro F1 | Val Accuracy | Val Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Word TF-IDF (1–2) + Logistic Regression | 82.69% | 82.62% | 83.41% | 83.34% |
| Char TF-IDF (`char_wb` 3–5) + Logistic Regression | 85.75% | 85.69% | 85.13% | 85.11% |
| Hybrid Word(1–2)+Char(3–5) + Tuned LogReg | 86.76% | 86.70% | 87.32% | 87.31% |
| Hybrid Word(1–2)+Char(3–5) + Multinomial NB | 85.72% | 85.73% | 85.76% | 85.78% |
| **Hybrid Word(1–2)+Char(3–5) + Calibrated Linear SVM** ✅ | **87.76%** | **87.74%** | **87.95%** | **87.94%** |
| Hybrid Word(1–3)+Char(2–5) + Calibrated Linear SVM | 87.70% | 87.67% | 87.01% | 87.03% |

### Separate 240-Row Unseen Test Set (80 English, 80 Hindi, 80 Hinglish)

| Metric | Value |
| --- | ---: |
| **Overall Sentiment Accuracy** | **90.42%** |
| **Macro Precision / Recall / F1** | **90.32% / 90.52% / 90.37%** |
| **Negative Class Precision / Recall / F1** | **93.02% / 88.89% / 90.91%** |
| **English (n=80)** | **91.25%** (Macro F1: `90.83%`, Neg F1: `93.55%`) |
| **Hindi / हिंदी (n=80)** | **86.25%** (Macro F1: `86.30%`, Neg F1: `85.71%`) |
| **Hinglish (n=80)** | **93.75%** (Macro F1: `93.78%`, Neg F1: `93.10%`) |

### Separate Offensive Language Detection (`backend/offensive_model.pkl`)
Stacked with **out-of-fold sentiment probabilities** so the model distinguishes personal insults from both positive compliments and non-offensive negative complaints (like broken products or boring movies).

| Offensive Model (5-Fold CV) | CV Accuracy | CV Macro F1 | CV Offensive F1 |
| --- | ---: | ---: | ---: |
| **Calibrated Linear SVM (C=0.6)** ✅ | **96.87%** | **88.74%** | **79.17%** |
| Logistic Regression (`alpha=0.5`) | 95.52% | 81.98% | 66.36% |
| Multinomial Naive Bayes (`alpha=0.3`) | 96.49% | 87.45% | 76.80% |

**Unseen Test Set (n=240):** Accuracy **`99.17%`** | Offensive Precision **`100.00%`** | Offensive Recall **`88.24%`** | Offensive F1 **`93.75%`** | False positives on non-offensive negative complaints: **`0/73`**.

### Dedicated 14-Case + Context Regression Suite (`backend/test_suite.py`)
Runs all 14 verification sentences in **both Auto Detect and manual language modes** plus 6 context-aware checks (zero hardcoded predictions): **34/34 passed**. Supports testing the live running server with `--live`.

```powershell
cd backend
python test_suite.py
python test_suite.py --live http://127.0.0.1:5000
```

*(Note: `LinearSVC` is wrapped in `CalibratedClassifierCV(cv=5)` so it outputs genuine calibrated class probabilities for the confidence breakdown bars.)*

---

## How to Run (Windows PowerShell)

1. **Navigate to the project folder and activate the virtual environment**:
   ```powershell
   cd "c:\Users\2003k\OneDrive\Documents\Desktop\sentiment-analysis-app"
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies** (only needed once):
   ```powershell
   pip install -r backend\requirements.txt
   ```

3. **Train, compare, and evaluate the ML models** (optional — artifacts are already pre-trained):
   ```powershell
   cd backend
   python train_model.py
   ```

4. **Start the Flask server**:
   ```powershell
   python app.py
   ```

5. **Open the web app**:
   Visit `http://127.0.0.1:5000`

---

## API Endpoints

### `GET /api/health`
Returns server status, supported languages, winning algorithm, feature count, per-language test metrics, and baseline comparison data.

### `POST /api/predict`
Backward-compatible: `language` is optional and defaults to `"auto"`.

Request body:
```json
{
  "text": "मुझे यह बिल्कुल पसंद नहीं आया।",
  "language": "auto"
}
```
Supported `language` values: `"auto"`, `"english"`, `"hindi"`, `"hinglish"`.

Response body:
```json
{
  "text": "मुझे यह बिल्कुल पसंद नहीं आया।",
  "cleaned_text": "मुझे यह बिल्कुल पसंद नहीं आया",
  "sentiment": "negative",
  "label": "Negative",
  "emoji": "😞",
  "confidence": 0.989,
  "scores": {
    "positive": 0.004,
    "neutral": 0.007,
    "negative": 0.989
  },
  "word_count": 6,
  "language": "hindi",
  "language_label": "Hindi (हिंदी)",
  "language_mode": "auto",
  "is_mixed": false
}
```

### `POST /api/preview-csv` & `POST /api/analyze-csv`
Single-CSV validation/preview (first 5 rows, encoding/delimiter sniffing, text column detection) and bulk analysis (up to 1,000 rows / 5 MB) preserving all original CSV columns.

### `POST /api/preview-files` & `POST /api/analyze-files`
Multi-format upload endpoints accepting `files` (up to **20 files**, **10 MB/file**, **25 MB/batch**, **1,500 segments**) for `.csv`, `.txt`, `.pdf`, and `.docx`.
- Validates file extensions **and** content signatures (magic bytes / OOXML structure), sanitizes filenames against path traversal, and cleans up temporary files after extraction.
- Returns per-file previews/summaries, explicit `skipped_files` reasons (unsupported formats, empty/binary files, encrypted or scanned/image-only PDFs), `word_cloud`, and combined `results` tagged with `source_filename` and `file_type`.
- Optional form fields on `/api/analyze-files`: `language` (`auto`, `english`, `hindi`, `hinglish`) and `column_map` (JSON object mapping CSV filename to chosen text column).

### `GET /api/voice-status` & `POST /api/transcribe`
Local offline speech-to-text powered by **`faster-whisper`** (with PyAV decoding — no separate system `ffmpeg` needed, no Google cloud speech dependency, and no API keys required).
- Accepts multipart audio upload under `audio` (`.webm`, `.wav`, `.mp3`, `.ogg`, `.m4a`, `.mp4`, `.flac`, up to 15 MB).
- Optional form fields: `language` (`auto`, `en-IN`, `en-US`, `hi-IN`, `english`, `hindi`) and `analyze` (`true`/`false`, default `true` to run `analyze_single_text()` automatically).
- Optional environment variables: `WHISPER_MODEL_SIZE` (default `base`), `WHISPER_DEVICE` (default `cpu`), `WHISPER_COMPUTE_TYPE` (default `int8`).

---

## Dependencies
- `flask>=3.0.0`
- `flask-cors>=4.0.0`
- `scikit-learn>=1.3.0`
- `pandas>=2.0.0`
- `numpy>=1.24.0`
- `joblib>=1.3.0`
- `pypdf>=4.0.0`
- `python-docx>=1.1.0`
- `faster-whisper>=1.1.0`
- `reportlab>=4.0.0`

*(No external NLTK downloads or GPU required — runs quickly and offline after installing Python packages.)*

---

## Optional Next Step: Transformer Models
If you later have a GPU or want even deeper contextual understanding for sarcasm and subtle mixed opinions, you can benchmark pretrained Hugging Face models such as `cardiffnlp/twitter-xlm-roberta-base-sentiment` (`XLM-RoBERTa`) or multilingual BERT (`mBERT`) against this lightweight baseline.
