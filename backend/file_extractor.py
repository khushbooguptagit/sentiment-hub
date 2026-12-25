"""Safe multi-format text extraction for CSV, TXT, PDF, and DOCX uploads.

Security & validation guarantees:
- Validates both file extension and actual content signatures (magic bytes / ZIP layout).
- Sanitizes filenames to prevent path traversal and removes directory segments.
- Stores temporary files strictly with `tempfile` when needed and deletes them in `finally`.
- Never executes uploaded files.
- Gracefully detects empty, corrupted, password-protected, and image-only/scanned PDFs.
- Splits TXT/PDF/DOCX content into sensible sentences/paragraphs (supports English
  punctuation and Hindi danda `।` / `॥`).
"""

from __future__ import annotations

import io
import os
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from csv_utils import CsvValidationError, detect_text_column, parse_csv_rows

ALLOWED_EXTENSIONS = {".csv", ".txt", ".pdf", ".docx"}
MAX_FILE_BYTES = 10 * 1024 * 1024      # 10 MB per file
MAX_BATCH_BYTES = 25 * 1024 * 1024     # 25 MB total batch
MAX_FILES_PER_BATCH = 20
MAX_SEGMENTS_PER_BATCH = 1500
MAX_SEGMENT_CHARS = 5000

# Sentence boundary regex supporting English (. ! ?) and Hindi (। ॥)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+")


class FileExtractionError(ValueError):
    """Raised when a file fails validation, decoding, or readable text extraction."""


def sanitize_filename(raw_name: str) -> str:
    """Strip path segments and unsafe characters while keeping readable Unicode names."""
    name = (raw_name or "").replace("\\", "/").split("/")[-1].strip()
    # Remove null bytes & control characters
    name = re.sub(r"[\x00-\x1f\x7f<>:\"|?*]", "", name).strip(". ")
    if not name or name in (".", ".."):
        return "uploaded_file"
    if len(name) > 180:
        stem, ext = os.path.splitext(name)
        name = f"{stem[:160]}{ext[:16]}"
    return name


def get_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def validate_file_basics(filename: str, raw_bytes: bytes) -> tuple[str, str]:
    """Sanitize filename and validate extension and non-empty size."""
    safe_name = sanitize_filename(filename)
    ext = get_extension(safe_name)
    if ext not in ALLOWED_EXTENSIONS:
        raise FileExtractionError(
            f"Unsupported format '{ext or 'none'}'. Allowed: CSV, TXT, PDF, DOCX."
        )
    if not raw_bytes or not raw_bytes.strip():
        raise FileExtractionError("File is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        raise FileExtractionError(f"File is too large ({mb:.1f} MB). Max 10 MB per file.")
    return safe_name, ext


def split_into_segments(text: str) -> list[str]:
    """Split extracted prose into sensible sentences/paragraphs for ML analysis."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n{1,}", normalized) if p.strip()]
    segments: list[str] = []

    for para in paragraphs:
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        if len(para) <= 220:
            segments.append(para)
        else:
            parts = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for part in parts:
                if len(part) > MAX_SEGMENT_CHARS:
                    segments.append(part[:MAX_SEGMENT_CHARS])
                else:
                    segments.append(part)

    # Filter out bare punctuation/page-number noise (e.g., "1", "---", "•")
    cleaned_segments: list[str] = []
    for seg in segments:
        if len(seg) < 2:
            continue
        if not re.search(r"[a-zA-Z\u0900-\u097F]", seg):
            continue
        cleaned_segments.append(seg)
    return cleaned_segments


def _extract_txt(raw_bytes: bytes) -> list[str]:
    if b"\x00" in raw_bytes[:4096]:
        raise FileExtractionError("This .txt file appears to contain binary data.")
    decoded: str | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None or not decoded.strip():
        raise FileExtractionError("Could not decode readable text from this TXT file.")
    segments = split_into_segments(decoded)
    if not segments:
        raise FileExtractionError("No readable sentences found in this TXT file.")
    return segments


def _extract_pdf(raw_bytes: bytes) -> tuple[list[str], dict[str, Any]]:
    if not raw_bytes.lstrip().startswith(b"%PDF-"):
        raise FileExtractionError("Invalid PDF file (missing %PDF header signature).")

    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise FileExtractionError(
            "PDF extraction library (pypdf) is not installed on the server."
        ) from exc

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        reader = PdfReader(tmp_path)
        if reader.is_encrypted:
            raise FileExtractionError(
                "This PDF is password-protected/encrypted. Please remove the password and re-upload."
            )

        page_count = len(reader.pages)
        if page_count == 0:
            raise FileExtractionError("This PDF contains zero pages.")

        extracted_pages: list[str] = []
        for page in reader.pages:
            try:
                page_txt = page.extract_text() or ""
            except Exception:
                page_txt = ""
            if page_txt.strip():
                extracted_pages.append(page_txt)

        full_text = "\n\n".join(extracted_pages).strip()
        if not full_text:
            raise FileExtractionError(
                "No readable text could be extracted from this PDF. "
                "It appears to be a scanned or image-only PDF (OCR is not enabled)."
            )

        segments = split_into_segments(full_text)
        if not segments:
            raise FileExtractionError(
                "This PDF contains no analyzable sentences (it may be scanned/image-only)."
            )
        return segments, {"page_count": page_count}
    except FileExtractionError:
        raise
    except Exception as exc:
        raise FileExtractionError(f"Malformed or unreadable PDF file: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _extract_docx(raw_bytes: bytes) -> tuple[list[str], dict[str, Any]]:
    # DOCX files are ZIP archives containing word/document.xml
    if not raw_bytes.startswith(b"PK\x03\x04"):
        raise FileExtractionError("Invalid DOCX file (not a valid Word OOXML archive).")

    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            names = set(zf.namelist())
            if "word/document.xml" not in names:
                raise FileExtractionError(
                    "Invalid DOCX structure (missing word/document.xml)."
                )
    except FileExtractionError:
        raise
    except zipfile.BadZipFile as exc:
        raise FileExtractionError("Corrupted or invalid DOCX archive.") from exc

    try:
        from docx import Document
    except ImportError as exc:
        raise FileExtractionError(
            "DOCX extraction library (python-docx) is not installed on the server."
        ) from exc

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        doc = Document(tmp_path)
        blocks: list[str] = []
        for p in doc.paragraphs:
            txt = (p.text or "").strip()
            if txt:
                blocks.append(txt)
        # Also extract table cell text cleanly
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    txt = (cell.text or "").strip()
                    if txt:
                        blocks.append(txt)

        if not blocks:
            raise FileExtractionError("No readable text found inside this DOCX document.")

        segments = split_into_segments("\n".join(blocks))
        if not segments:
            raise FileExtractionError("No analyzable sentences found inside this DOCX file.")
        return segments, {"paragraph_count": len(doc.paragraphs), "table_count": len(doc.tables)}
    except FileExtractionError:
        raise
    except Exception as exc:
        raise FileExtractionError(f"Unable to read DOCX document: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def extract_file_payload(
    filename: str,
    raw_bytes: bytes,
    csv_column_override: str | None = None,
) -> dict[str, Any]:
    """Validate and extract text segments or CSV rows from a single uploaded file."""
    safe_name, ext = validate_file_basics(filename, raw_bytes)
    file_type = ext.lstrip(".")

    if ext == ".csv":
        try:
            columns, data_rows, encoding, delimiter = parse_csv_rows(raw_bytes)
        except CsvValidationError as exc:
            raise FileExtractionError(str(exc)) from exc

        if csv_column_override:
            chosen = next(
                (c for c in columns if c.lower() == csv_column_override.strip().lower()),
                None,
            )
            if not chosen:
                raise FileExtractionError(
                    f"Column '{csv_column_override}' not found in '{safe_name}'."
                )
            text_col, confident = chosen, True
        else:
            text_col, confident = detect_text_column(columns, data_rows)

        segments = [str(r.get(text_col, "") or "").strip() for r in data_rows]
        non_empty = [s for s in segments if s]
        return {
            "filename": safe_name,
            "file_type": file_type,
            "file_size_bytes": len(raw_bytes),
            "encoding": encoding,
            "delimiter": "TAB" if delimiter == "\t" else delimiter,
            "columns": columns,
            "suggested_column": text_col,
            "column_confident": confident,
            "total_segments": len(non_empty),
            "preview_rows": data_rows[:5],
            "preview_snippets": non_empty[:5],
            "segments": segments,  # Keep raw list aligned with rows for CSV skipped count
        }

    if ext == ".txt":
        segments = _extract_txt(raw_bytes)
        return {
            "filename": safe_name,
            "file_type": file_type,
            "file_size_bytes": len(raw_bytes),
            "total_segments": len(segments),
            "preview_snippets": segments[:5],
            "segments": segments,
        }

    if ext == ".pdf":
        segments, meta = _extract_pdf(raw_bytes)
        return {
            "filename": safe_name,
            "file_type": file_type,
            "file_size_bytes": len(raw_bytes),
            "total_segments": len(segments),
            "preview_snippets": segments[:5],
            "segments": segments,
            **meta,
        }

    if ext == ".docx":
        segments, meta = _extract_docx(raw_bytes)
        return {
            "filename": safe_name,
            "file_type": file_type,
            "file_size_bytes": len(raw_bytes),
            "total_segments": len(segments),
            "preview_snippets": segments[:5],
            "segments": segments,
            **meta,
        }

    raise FileExtractionError(f"Unsupported file format: {ext}")
