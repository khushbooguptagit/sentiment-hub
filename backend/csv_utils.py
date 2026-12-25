"""Safe CSV validation, decoding, column detection, and preview helpers.

Design guarantees:
- Never executes uploaded file content.
- Rejects binary/null-byte files, empty files, missing headers, and malformed CSV.
- Supports UTF-8, UTF-8 with BOM, CP1252, and Latin-1 encodings cleanly.
- Detects likely text columns and flags low-confidence guesses so the UI can ask
  the user to confirm before analyzing.
"""

from __future__ import annotations

import csv
import io
from typing import Any

ALLOWED_EXTENSIONS = (".csv",)
ALLOWED_MIME_TYPES = {
    "",
    "text/csv",
    "application/csv",
    "text/x-csv",
    "application/x-csv",
    "text/comma-separated-values",
    "text/x-comma-separated-values",
    "application/vnd.ms-excel",
    "text/plain",
    "application/octet-stream",
}

TEXT_COLUMN_PRIORITY = (
    "text",
    "review",
    "reviews",
    "comment",
    "comments",
    "sentence",
    "sentences",
    "message",
    "messages",
    "feedback",
    "content",
    "description",
    "opinion",
    "tweet",
    "post",
    "note",
    "notes",
)


class CsvValidationError(ValueError):
    """Raised when an uploaded CSV file fails safety or structure checks."""

    def __init__(self, message: str, columns: list[str] | None = None) -> None:
        super().__init__(message)
        self.columns = columns or []


def validate_filename_and_mime(filename: str, mimetype: str | None) -> str:
    """Validate extension and MIME type of an uploaded CSV file."""
    clean_name = (filename or "").strip()
    if not clean_name:
        raise CsvValidationError("Please choose a CSV file from your computer.")
    if not clean_name.lower().endswith(ALLOWED_EXTENSIONS):
        raise CsvValidationError(
            f"Unsupported file type '{clean_name}'. Please upload a .csv file."
        )
    mime = (mimetype or "").strip().lower().split(";", 1)[0].strip()
    if mime not in ALLOWED_MIME_TYPES:
        raise CsvValidationError(
            f"Invalid file MIME type '{mime}'. Please upload a valid CSV file."
        )
    return clean_name


def decode_csv_bytes(raw_bytes: bytes) -> tuple[str, str]:
    """Reject binary payloads and decode text using common CSV encodings."""
    if not raw_bytes or not raw_bytes.strip():
        raise CsvValidationError("The selected CSV file is empty.")

    # Reject obvious binary files (Excel .xlsx/ZIP, PDF, images, etc.)
    if b"\x00" in raw_bytes[:4096]:
        raise CsvValidationError(
            "This file appears to be binary (not a plain-text CSV). "
            "If it is an Excel (.xlsx) file, please save/export it as CSV (UTF-8) first."
        )

    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            if text.strip():
                return text, enc
        except UnicodeDecodeError:
            continue

    raise CsvValidationError(
        "Unable to read the CSV file text encoding. Please save it as UTF-8 CSV."
    )


def detect_delimiter(sample_text: str) -> str:
    """Sniff CSV delimiter safely, defaulting to comma."""
    try:
        dialect = csv.Sniffer().sniff(sample_text[:4096], delimiters=",;\t|")
        return dialect.delimiter or ","
    except csv.Error:
        return ","


def parse_csv_rows(raw_bytes: bytes) -> tuple[list[str], list[dict[str, str]], str, str]:
    """Parse validated CSV bytes into (columns, rows, encoding, delimiter)."""
    decoded, encoding = decode_csv_bytes(raw_bytes)
    delimiter = detect_delimiter(decoded)

    try:
        reader = csv.reader(io.StringIO(decoded), delimiter=delimiter)
        all_raw_rows = list(reader)
    except csv.Error as exc:
        raise CsvValidationError(f"Malformed CSV file: {exc}") from exc

    # Skip leading completely blank lines
    while all_raw_rows and not any(cell.strip() for cell in all_raw_rows[0]):
        all_raw_rows.pop(0)

    if not all_raw_rows:
        raise CsvValidationError("The CSV file contains no readable rows.")

    header_row = [cell.strip() for cell in all_raw_rows[0]]
    # Check for missing or blank-only headers
    if not any(header_row):
        raise CsvValidationError("The CSV file is missing a header row.")

    # Ensure unique, non-empty column names while preserving order
    columns: list[str] = []
    seen: dict[str, int] = {}
    for idx, col in enumerate(header_row, start=1):
        name = col or f"Column_{idx}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        columns.append(name)

    data_rows: list[dict[str, str]] = []
    for raw in all_raw_rows[1:]:
        if not any(cell.strip() for cell in raw):
            continue
        row_dict: dict[str, str] = {}
        for i, col_name in enumerate(columns):
            row_dict[col_name] = raw[i].strip() if i < len(raw) else ""
        data_rows.append(row_dict)

    if not data_rows:
        raise CsvValidationError(
            "The CSV file has column headers, but no data rows to analyze.",
            columns=columns,
        )

    return columns, data_rows, encoding, delimiter


def detect_text_column(
    columns: list[str], rows: list[dict[str, str]]
) -> tuple[str, bool]:
    """Return (best_column_name, is_confident_match)."""
    lower_map = {c.lower(): c for c in columns}
    for candidate in TEXT_COLUMN_PRIORITY:
        if candidate in lower_map:
            return lower_map[candidate], True

    # Partial keyword check (e.g., "user_review", "customer_comment")
    for col in columns:
        cl = col.lower()
        if any(k in cl for k in ("text", "review", "comment", "sentence", "message", "feedback")):
            return col, True

    # Heuristic fallback: pick column with longest average non-numeric string length
    sample = rows[:30]
    best_col = columns[0]
    best_score = -1.0
    for col in columns:
        vals = [r.get(col, "") for r in sample if r.get(col, "").strip()]
        if not vals:
            continue
        non_numeric = sum(
            1 for v in vals if not v.replace(".", "", 1).replace("-", "", 1).isdigit()
        )
        if non_numeric == 0:
            continue
        avg_len = sum(len(v) for v in vals) / len(vals)
        has_spaces = sum(1 for v in vals if " " in v) / len(vals)
        score = avg_len * (0.5 + has_spaces)
        if score > best_score:
            best_score = score
            best_col = col

    # Heuristic guess is NOT confident — UI should prompt user to confirm
    return best_col, False


def build_csv_preview(
    filename: str, raw_bytes: bytes, max_preview_rows: int = 5
) -> dict[str, Any]:
    """Return structured preview metadata without running ML predictions yet."""
    columns, rows, encoding, delimiter = parse_csv_rows(raw_bytes)
    suggested_col, confident = detect_text_column(columns, rows)

    return {
        "filename": filename,
        "file_size_bytes": len(raw_bytes),
        "encoding": encoding,
        "delimiter": "TAB" if delimiter == "\t" else delimiter,
        "columns": columns,
        "total_rows": len(rows),
        "suggested_column": suggested_col,
        "column_confident": confident,
        "preview_rows": rows[:max_preview_rows],
    }
