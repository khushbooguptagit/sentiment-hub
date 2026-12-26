"""Dataset Quality Inspector for uploaded CSV files (pre-analysis audit).

Inspects before ML inference:
- Missing values per column
- Exact duplicate rows & duplicate text values
- Empty / whitespace-only text entries
- Class imbalance (when a sentiment/label column is present)
- Inconsistent or unexpected label values
- Extremely short (< 4 chars / 1 token) and extremely long (> 1,000 chars) texts
- Invalid / non-linguistic text entries (pure numbers, URLs, symbols)

Returns a 0-100 quality score, detailed issue breakdown, sample rows, and recommendations.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

from csv_utils import detect_text_column, parse_csv_rows

LABEL_COLUMN_CANDIDATES = ("sentiment", "label", "class", "polarity", "rating", "target")
CANONICAL_SENTIMENTS = {"positive", "neutral", "negative", "pos", "neu", "neg"}
URL_ONLY_RE = re.compile(r"^(?:https?://\S+|www\.\S+)$", re.I)
ALPHA_OR_DEV_RE = re.compile(r"[a-zA-Z\u0900-\u097F]")
DATE_COLUMN_CANDIDATES = ("date", "timestamp", "created_at", "time", "datetime", "posted_at", "review_date")


def detect_date_column(columns: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in columns}
    for cand in DATE_COLUMN_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    for col in columns:
        cl = col.lower()
        if any(k in cl for k in ("date", "time", "created", "posted")):
            return col
    return None


def detect_label_column(columns: list[str], exclude: str) -> str | None:
    lower_map = {c.lower(): c for c in columns if c != exclude}
    for cand in LABEL_COLUMN_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    return None


def inspect_csv_quality(
    filename: str,
    raw_bytes: bytes,
    requested_column: str | None = None,
) -> dict[str, Any]:
    """Run a comprehensive non-destructive quality audit on an uploaded CSV."""
    columns, rows, encoding, delimiter = parse_csv_rows(raw_bytes)
    n_rows = len(rows)

    if requested_column:
        text_col = next((c for c in columns if c.lower() == requested_column.lower()), columns[0])
        col_confident = True
    else:
        text_col, col_confident = detect_text_column(columns, rows)

    label_col = detect_label_column(columns, exclude=text_col)
    date_col = detect_date_column(columns)

    # 1. Missing values per column
    column_stats: list[dict[str, Any]] = []
    total_missing_cells = 0
    for col in columns:
        miss = sum(1 for r in rows if not str(r.get(col, "") or "").strip())
        total_missing_cells += miss
        column_stats.append(
            {
                "column": col,
                "missing_count": miss,
                "missing_pct": round(miss / max(1, n_rows) * 100, 1),
                "unique_count": len({str(r.get(col, "") or "").strip() for r in rows if str(r.get(col, "") or "").strip()}),
            }
        )

    # 2. Exact duplicate full rows & duplicate text values
    row_hashes: Counter[str] = Counter()
    text_counts: Counter[str] = Counter()
    empty_text_rows: list[int] = []
    ultra_short_rows: list[dict[str, Any]] = []
    ultra_long_rows: list[dict[str, Any]] = []
    invalid_text_rows: list[dict[str, Any]] = []

    for idx, r in enumerate(rows, start=1):
        sig = hashlib.sha1("\x1f".join(str(r.get(c, "")).strip() for c in columns).encode("utf-8")).hexdigest()
        row_hashes[sig] += 1

        txt = str(r.get(text_col, "") or "").strip()
        if not txt:
            empty_text_rows.append(idx)
            continue

        norm_txt = re.sub(r"\s+", " ", txt.lower())
        text_counts[norm_txt] += 1

        if URL_ONLY_RE.match(txt) or not ALPHA_OR_DEV_RE.search(txt):
            if len(invalid_text_rows) < 8:
                invalid_text_rows.append({"row": idx, "value": txt[:90], "reason": "Non-linguistic / URL-only / symbols"})
        elif len(txt) < 4 or len(txt.split()) < 2:
            if len(ultra_short_rows) < 8:
                ultra_short_rows.append({"row": idx, "value": txt[:60], "chars": len(txt)})

        if len(txt) > 1000:
            if len(ultra_long_rows) < 8:
                ultra_long_rows.append({"row": idx, "value": txt[:80] + "...", "chars": len(txt)})

    exact_dup_row_count = sum(c - 1 for c in row_hashes.values() if c > 1)
    dup_text_count = sum(c - 1 for c in text_counts.values() if c > 1)
    dup_text_samples = [
        {"text": t[:90], "occurrences": c}
        for t, c in text_counts.most_common(5)
        if c > 1
    ]

    # Count totals accurately (not just capped sample lists)
    total_invalid = sum(
        1 for r in rows
        if (t := str(r.get(text_col, "") or "").strip())
        and (URL_ONLY_RE.match(t) or not ALPHA_OR_DEV_RE.search(t))
    )
    total_short = sum(
        1 for r in rows
        if (t := str(r.get(text_col, "") or "").strip())
        and ALPHA_OR_DEV_RE.search(t)
        and not URL_ONLY_RE.match(t)
        and (len(t) < 4 or len(t.split()) < 2)
    )
    total_long = sum(
        1 for r in rows
        if len(str(r.get(text_col, "") or "").strip()) > 1000
    )

    # 3. Label column consistency & class imbalance (if present)
    label_analysis: dict[str, Any] | None = None
    inconsistent_labels: list[str] = []
    imbalance_ratio: float | None = None
    if label_col:
        raw_vals = [str(r.get(label_col, "") or "").strip() for r in rows]
        non_empty = [v for v in raw_vals if v]
        raw_case_variants: dict[str, set[str]] = {}
        for v in non_empty:
            raw_case_variants.setdefault(v.lower(), set()).add(v)
        for low, variants in raw_case_variants.items():
            if len(variants) > 1:
                inconsistent_labels.append(f"{low}: {', '.join(sorted(variants))}")
        norm_counts = Counter(v.lower() for v in non_empty)
        unexpected = [k for k in norm_counts if k not in CANONICAL_SENTIMENTS and not k.isdigit()]
        if len(norm_counts) >= 2:
            mc = norm_counts.most_common()
            imbalance_ratio = round(mc[0][1] / max(1, mc[-1][1]), 2)
        label_analysis = {
            "column": label_col,
            "missing_labels": n_rows - len(non_empty),
            "distribution": dict(norm_counts.most_common(12)),
            "inconsistent_case_variants": inconsistent_labels[:8],
            "unexpected_labels": unexpected[:10],
            "imbalance_ratio": imbalance_ratio,
        }

    # 4. Build issues list & compute transparent 0-100 quality score
    issues: list[dict[str, Any]] = []
    recommendations: list[str] = []
    score = 100.0

    def add_issue(severity: str, category: str, count: int, message: str, penalty: float) -> None:
        nonlocal score
        issues.append({"severity": severity, "category": category, "count": int(count), "message": message})
        score -= penalty

    empty_cnt = len(empty_text_rows)
    if empty_cnt > 0:
        pct = empty_cnt / max(1, n_rows) * 100
        add_issue("high" if pct > 10 else "medium", "Empty Text Entries", empty_cnt, f"{empty_cnt} row(s) ({pct:.1f}%) have blank text in '{text_col}'.", min(25.0, pct * 0.8 + 4))
        recommendations.append(f"Remove or fill the {empty_cnt} blank text rows before bulk evaluation.")

    if exact_dup_row_count > 0:
        pct = exact_dup_row_count / max(1, n_rows) * 100
        add_issue("medium" if pct > 5 else "low", "Duplicate Rows", exact_dup_row_count, f"{exact_dup_row_count} exact duplicate row(s) ({pct:.1f}%) detected.", min(18.0, pct * 0.6 + 2))
        recommendations.append("Deduplicate repeated records to avoid skewing aggregate sentiment charts.")
    elif dup_text_count > 0:
        pct = dup_text_count / max(1, n_rows) * 100
        add_issue("low", "Duplicate Text Values", dup_text_count, f"{dup_text_count} repeated text entry/entries found across rows.", min(12.0, pct * 0.4 + 1))
        recommendations.append("Review duplicate texts via Spam Detection to confirm they are genuine repeat feedback.")

    if total_invalid > 0:
        pct = total_invalid / max(1, n_rows) * 100
        add_issue("medium", "Invalid / Non-Text Entries", total_invalid, f"{total_invalid} row(s) contain only numbers, URLs, or symbols.", min(15.0, pct * 0.7 + 2))
        recommendations.append("Filter out URL-only or numeric-only rows before sentiment scoring.")

    if total_short > 0:
        pct = total_short / max(1, n_rows) * 100
        add_issue("low", "Extremely Short Texts", total_short, f"{total_short} row(s) have fewer than 4 characters or only 1 word.", min(10.0, pct * 0.25 + 1))
        recommendations.append("Single-word entries carry less context and typically yield lower prediction confidence.")

    if total_long > 0:
        add_issue("low", "Extremely Long Texts", total_long, f"{total_long} row(s) exceed 1,000 characters (very long entries may be truncated at 5,000 chars).", min(6.0, total_long * 0.5))
        recommendations.append("Consider splitting multi-paragraph reviews for more granular aspect sentiment.")

    other_missing = total_missing_cells - empty_cnt
    if other_missing > 0:
        add_issue("low", "Missing Metadata Values", other_missing, f"{other_missing} blank cell(s) found across non-text columns.", min(8.0, other_missing / max(1, n_rows) * 4))

    if label_analysis:
        if inconsistent_labels:
            add_issue("medium", "Inconsistent Label Casing", len(inconsistent_labels), f"Inconsistent label variants in '{label_col}': {'; '.join(inconsistent_labels[:3])}.", 8.0)
            recommendations.append("Normalize label casing/spelling (e.g., 'Positive' vs 'positive') before training or benchmarking.")
        if label_analysis["unexpected_labels"]:
            add_issue("medium", "Unexpected Labels", len(label_analysis["unexpected_labels"]), f"Non-standard label values in '{label_col}': {', '.join(label_analysis['unexpected_labels'][:4])}.", 7.0)
            recommendations.append("Map unexpected label values to positive, neutral, or negative if evaluating accuracy.")
        if imbalance_ratio is not None and imbalance_ratio >= 2.5:
            add_issue("medium" if imbalance_ratio >= 4 else "low", "Class Imbalance", 1, f"Label column '{label_col}' is imbalanced (majority/minority ratio {imbalance_ratio}:1).", min(12.0, (imbalance_ratio - 1.5) * 2))
            recommendations.append("Watch Macro F1 (not just Accuracy) when classes are imbalanced.")

    if not col_confident:
        issues.append({"severity": "low", "category": "Column Detection", "count": 1, "message": f"Text column '{text_col}' was selected heuristically — please confirm before analyzing."})
        recommendations.append(f"Double-check that '{text_col}' is the column containing review text.")

    if not recommendations:
        recommendations.append("Dataset looks clean and ready for bulk sentiment analysis, topic discovery, and spam checks.")

    final_score = int(round(max(0.0, min(100.0, score))))
    status = "good" if final_score >= 85 else ("fair" if final_score >= 65 else "needs_attention")

    return {
        "filename": filename,
        "encoding": encoding,
        "delimiter": "TAB" if delimiter == "\t" else delimiter,
        "total_rows": n_rows,
        "total_columns": len(columns),
        "text_column": text_col,
        "column_confident": col_confident,
        "label_column": label_col,
        "date_column": date_col,
        "quality_score": final_score,
        "status": status,
        "summary_counts": {
            "empty_texts": empty_cnt,
            "duplicate_rows": exact_dup_row_count,
            "duplicate_texts": dup_text_count,
            "invalid_texts": total_invalid,
            "short_texts": total_short,
            "long_texts": total_long,
            "missing_cells": total_missing_cells,
        },
        "column_stats": column_stats,
        "label_analysis": label_analysis,
        "issues": issues,
        "recommendations": recommendations,
        "samples": {
            "empty_row_numbers": empty_text_rows[:12],
            "duplicate_texts": dup_text_samples,
            "short_texts": ultra_short_rows,
            "long_texts": ultra_long_rows,
            "invalid_texts": invalid_text_rows,
        },
    }
