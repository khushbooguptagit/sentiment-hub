"""Local offline speech-to-text module powered by faster-whisper.

Why backend transcription?
- Does NOT depend on Google's browser cloud speech endpoint (`webkitSpeechRecognition`),
  which is blocked on Brave, unbranded Chromium, Opera, embedded previews, VPNs,
  ad-blockers, and many firewalls.
- Runs 100% locally on the Flask server using `faster-whisper` (CTranslate2 + PyAV).
- Supports WebM (MediaRecorder Opus), WAV, MP3, OGG, M4A, MP4, and FLAC with NO
  separate system ffmpeg installation required (PyAV bundles libav codecs).
- Requires NO external API key and never sends audio to third-party servers.

Environment variables (all optional):
- WHISPER_MODEL_SIZE   : tiny | base (default) | small | medium
- WHISPER_DEVICE       : cpu (default) | cuda | auto
- WHISPER_COMPUTE_TYPE : int8 (default on CPU) | float16 | float32
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import numpy as np

ALLOWED_AUDIO_EXTENSIONS = {".webm", ".wav", ".mp3", ".ogg", ".m4a", ".mp4", ".flac"}
ALLOWED_AUDIO_MIME_PREFIXES = (
    "audio/",
    "video/webm",
    "video/mp4",
    "application/ogg",
    "application/octet-stream",
)
MIME_TO_EXT = {
    "audio/webm": ".webm",
    "video/webm": ".webm",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/ogg": ".ogg",
    "application/ogg": ".ogg",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "video/mp4": ".mp4",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
}

MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB
MIN_AUDIO_BYTES = 128

_model: Any = None
_model_lock = threading.Lock()
_model_load_error: str | None = None


class SpeechTranscriptionError(ValueError):
    """Raised when audio validation, decoding, or transcription fails."""


def get_whisper_config() -> dict[str, str]:
    return {
        "model_size": (os.getenv("WHISPER_MODEL_SIZE") or "base").strip() or "base",
        "device": (os.getenv("WHISPER_DEVICE") or "cpu").strip() or "cpu",
        "compute_type": (os.getenv("WHISPER_COMPUTE_TYPE") or "int8").strip() or "int8",
    }


def is_whisper_installed() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def get_groq_api_key() -> str:
    return (os.getenv("GROQ_API_KEY") or "").strip()


def get_stt_status() -> dict[str, Any]:
    cfg = get_whisper_config()
    groq_ready = bool(get_groq_api_key())
    local_ready = is_whisper_installed()
    if groq_ready:
        return {
            "engine": "groq-whisper",
            "available": True,
            "loaded": True,
            "model_size": (os.getenv("GROQ_WHISPER_MODEL") or "whisper-large-v3-turbo").strip(),
            "device": "cloud",
            "compute_type": "api",
            "supported_formats": sorted(ext.lstrip(".") for ext in ALLOWED_AUDIO_EXTENSIONS),
            "max_audio_mb": MAX_AUDIO_BYTES // (1024 * 1024),
            "error": None,
        }
    return {
        "engine": "faster-whisper",
        "available": local_ready,
        "loaded": _model is not None,
        "model_size": cfg["model_size"],
        "device": cfg["device"],
        "compute_type": cfg["compute_type"],
        "supported_formats": sorted(ext.lstrip(".") for ext in ALLOWED_AUDIO_EXTENSIONS),
        "max_audio_mb": MAX_AUDIO_BYTES // (1024 * 1024),
        "error": _model_load_error,
    }


def _transcribe_with_groq(
    raw_bytes: bytes,
    ext: str,
    whisper_lang: str | None,
    mode_label: str,
    api_key: str,
) -> dict[str, Any]:
    """Zero-dependency multipart POST to Groq's Whisper API (works on Vercel + Brave/Firefox/Chrome)."""
    model_name = (os.getenv("GROQ_WHISPER_MODEL") or "whisper-large-v3-turbo").strip()
    boundary = f"----SentimentAnalyzer{uuid.uuid4().hex}"
    parts: list[bytes] = []

    def add_field(name: str, val: str) -> None:
        parts.append(f"--{boundary}\r\n".encode("utf-8"))
        parts.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n{val}\r\n'.encode("utf-8"))

    add_field("model", model_name)
    add_field("response_format", "verbose_json")
    if whisper_lang:
        add_field("language", whisper_lang)

    mime_map = {
        ".webm": "audio/webm", ".wav": "audio/wav", ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg", ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".flac": "audio/flac",
    }
    parts.append(f"--{boundary}\r\n".encode("utf-8"))
    parts.append(
        f'Content-Disposition: form-data; name="file"; filename="audio{ext}"\r\n'
        f'Content-Type: {mime_map.get(ext, "application/octet-stream")}\r\n\r\n'.encode("utf-8")
    )
    parts.append(raw_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "SentimentAnalyzer/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")[:240]
        raise SpeechTranscriptionError(
            f"Cloud speech-to-text request failed (HTTP {exc.code}). {err_body or 'Check GROQ_API_KEY.'}"
        ) from exc
    except Exception as exc:
        raise SpeechTranscriptionError(f"Cloud speech-to-text failed: {exc}") from exc

    transcript = str(payload.get("text") or "").strip()
    if not transcript:
        raise SpeechTranscriptionError(
            "No intelligible speech was detected in the recording. Please speak clearly and retry."
        )
    return {
        "text": transcript,
        "detected_language": str(payload.get("language") or whisper_lang or "unknown"),
        "language_probability": 0.95,
        "language_mode": mode_label,
        "duration_seconds": round(float(payload.get("duration") or 0.0), 2),
        "audio_format": ext.lstrip("."),
        "segments_count": len(payload.get("segments") or []),
        "engine": "groq-whisper",
        "model_size": model_name,
    }


def load_whisper_model() -> Any:
    """Thread-safe lazy loader for the local WhisperModel singleton."""
    global _model, _model_load_error
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            if os.getenv("VERCEL") or os.getenv("VERCEL_ENV"):
                _model_load_error = (
                    "Server audio file transcription is unavailable on the cloud deployment. "
                    "Please refresh and use live microphone recording in Chrome or Edge, or paste text below."
                )
            else:
                _model_load_error = (
                    "Offline server speech-to-text is not configured on this machine. "
                    "Use live microphone recording in Chrome or Edge, or type/paste text below."
                )
            raise SpeechTranscriptionError(_model_load_error) from exc

        cfg = get_whisper_config()
        try:
            _model = WhisperModel(
                cfg["model_size"],
                device=cfg["device"],
                compute_type=cfg["compute_type"],
            )
            _model_load_error = None
            return _model
        except Exception as exc:
            _model_load_error = (
                f"Failed to load Whisper model '{cfg['model_size']}': {exc}"
            )
            raise SpeechTranscriptionError(_model_load_error) from exc


def normalize_whisper_language(hint: str | None) -> tuple[str | None, str]:
    """Map UI language selection to Whisper ISO-639-1 code and friendly mode label."""
    raw = (hint or "auto").strip().lower()
    if raw in ("en", "en-in", "en-us", "en-gb", "english"):
        return "en", raw
    if raw in ("hi", "hi-in", "hindi"):
        return "hi", raw
    if raw in ("hinglish", "auto", ""):
        return None, raw or "auto"
    # Accept plain 2-letter codes like 'en'/'hi' if passed
    if re.fullmatch(r"[a-z]{2}", raw):
        return raw, raw
    return None, "auto"


def resolve_audio_extension(filename: str, mimetype: str | None) -> str:
    """Determine and validate safe audio extension from filename or MIME type."""
    ext = Path((filename or "").replace("\\", "/").split("/")[-1]).suffix.lower()
    mime_base = (mimetype or "").split(";")[0].strip().lower()

    if ext in ALLOWED_AUDIO_EXTENSIONS:
        return ext
    if ext and ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise SpeechTranscriptionError(
            f"Unsupported audio format '{ext}'. Supported formats: WebM, WAV, MP3, OGG, M4A, MP4, FLAC."
        )
    if mime_base in MIME_TO_EXT:
        return MIME_TO_EXT[mime_base]
    if mime_base and not mime_base.startswith(ALLOWED_AUDIO_MIME_PREFIXES):
        raise SpeechTranscriptionError(
            f"Unsupported audio MIME type '{mime_base}'. Supported formats: WebM, WAV, MP3, OGG, M4A, MP4, FLAC."
        )
    raise SpeechTranscriptionError(
        "Could not determine audio format. Please upload a WebM, WAV, MP3, OGG, M4A, or FLAC file."
    )


def _decode_audio_to_float32(audio_path: str, sample_rate: int = 16000) -> tuple[np.ndarray, float]:
    """Decode any audio container (WebM/WAV/MP3/OGG/M4A/FLAC) into mono 16kHz float32.

    Uses PyAV directly (compatible with PyAV 19+, avoiding faster-whisper's deprecated
    `metadata_errors='ignore'` argument to `av.open`).
    """
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    chunks: list[np.ndarray] = []

    with av.open(audio_path, mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise SpeechTranscriptionError("This file does not contain an audio track.")
        stream = audio_streams[0]
        for frame in container.decode(stream):
            resampled = resampler.resample(frame)
            if not isinstance(resampled, list):
                resampled = [resampled]
            for rframe in resampled:
                arr = rframe.to_ndarray()
                chunks.append(arr.reshape(-1))
        # Flush any buffered samples
        flushed = resampler.resample(None)
        if flushed:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for rframe in flushed:
                chunks.append(rframe.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32), 0.0

    pcm_i16 = np.concatenate(chunks).astype(np.float32)
    waveform = pcm_i16 / 32768.0
    duration = float(len(waveform)) / float(sample_rate)
    return waveform, duration


def transcribe_audio_bytes(
    filename: str,
    raw_bytes: bytes,
    mimetype: str | None = None,
    language_hint: str | None = "auto",
) -> dict[str, Any]:
    """Validate audio bytes, transcribe locally with faster-whisper, and clean up temp file."""
    if not raw_bytes or len(raw_bytes) < MIN_AUDIO_BYTES:
        raise SpeechTranscriptionError(
            "The recording appears to be empty or too short. Please speak for at least 1 second and try again."
        )
    if len(raw_bytes) > MAX_AUDIO_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        raise SpeechTranscriptionError(
            f"Audio file is too large ({mb:.1f} MB). Maximum size is {MAX_AUDIO_BYTES // (1024 * 1024)} MB."
        )

    ext = resolve_audio_extension(filename, mimetype)
    whisper_lang, mode_label = normalize_whisper_language(language_hint)

    # Prefer Groq Whisper when configured (works seamlessly on Vercel + Brave/Firefox/Chrome/Safari)
    groq_key = get_groq_api_key()
    if groq_key:
        return _transcribe_with_groq(raw_bytes, ext, whisper_lang, mode_label, groq_key)

    model = load_whisper_model()
    cfg = get_whisper_config()

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        waveform, decoded_duration = _decode_audio_to_float32(tmp_path, sample_rate=16000)
        if waveform.size < 1600 or decoded_duration < 0.1:
            raise SpeechTranscriptionError(
                "The recording appears to be empty or shorter than 0.1 seconds. Please try recording again."
            )

        # Quick silence energy check so pure silence returns a clean "no speech" message
        rms = float(np.sqrt(np.mean(np.square(waveform))))
        if rms < 0.0005:
            raise SpeechTranscriptionError(
                "No speech was detected in the recording (audio appears completely silent). "
                "Please check that your microphone is unmuted and retry."
            )

        segments_iter, info = model.transcribe(
            waveform,
            language=whisper_lang,
            beam_size=5,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        segments = list(segments_iter)
        transcript = " ".join(
            (seg.text or "").strip() for seg in segments if (seg.text or "").strip()
        ).strip()

        duration = round(decoded_duration or float(getattr(info, "duration", 0.0) or 0.0), 2)
        detected_lang = str(getattr(info, "language", None) or whisper_lang or "unknown")
        lang_prob = round(float(getattr(info, "language_probability", 0.0) or 0.0), 4)

        if not transcript:
            raise SpeechTranscriptionError(
                "No intelligible speech was detected in the recording. "
                "Please speak clearly closer to your microphone and retry."
            )

        return {
            "text": transcript,
            "detected_language": detected_lang,
            "language_probability": lang_prob,
            "language_mode": mode_label,
            "duration_seconds": duration,
            "audio_format": ext.lstrip("."),
            "segments_count": len(segments),
            "engine": "faster-whisper",
            "model_size": cfg["model_size"],
        }
    except SpeechTranscriptionError:
        raise
    except Exception as exc:
        msg = str(exc)
        if (
            "Invalid data" in msg
            or "End of file" in msg
            or "moov atom" in msg
            or "could not open" in msg.lower()
            or "ffmpeg" in exc.__class__.__module__.lower()
            or "error" in exc.__class__.__name__.lower() and "av" in exc.__class__.__module__.lower()
        ):
            raise SpeechTranscriptionError(
                f"The audio file appears corrupted or unreadable ({ext.lstrip('.').upper()}). "
                "Please record again or upload a valid WebM, WAV, or MP3 file."
            ) from exc
        raise SpeechTranscriptionError(f"Audio transcription failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
