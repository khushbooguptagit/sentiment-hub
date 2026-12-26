"""Review Spam & Suspicious Pattern Detection.

Design guarantees:
- NEVER labels a review as definitively "fake" without hard evidence.
- Flags potential patterns cautiously (`suspicious` / `needs_review` / `clean`)
  with transparent numerical scores and plain-language reasons.
- Uses exact text hashing + scikit-learn TF-IDF cosine near-duplicate similarity
  plus promotional/repetitive/excessive-formatting pattern checks.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from text_utils import MULTILINGUAL_TOKEN_PATTERN

PROMO_URL_RE = re.compile(r"(?:https?://|www\.|\.(?:com|in|net|org|xyz|shop|co)\b)", re.I)
PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-]{8,}\d)")
PROMO_WORDS_RE = re.compile(
    r"\b(?:buy\s+now|click\s+here|promo\s*code|discount\s+code|whatsapp\s+me|telegram|dm\s+me|free\s+gift|earn\s+money|visit\s+my|use\s+code|coupon|subscribe|limited\s+offer)\b",
    re.I,
)
EXCESS_PUNCT_RE = re.compile(r"[!?]{4,}")
REPEAT_CHAR_RE = re.compile(r"(.)\1{4,}")
GENERIC_HYPE_SET = {
    "good", "nice", "best", "super", "awesome", "great", "ok", "bad", "worst",
    "superb", "excellent", "amazing", "fantastic", "perfect", "achha", "badhiya", "mast", "bekar",
}


def detect_spam_reviews(items: list[dict[str, Any]], max_items: int = 1000) -> dict[str, Any]:
    """Scan a batch of reviews/records for duplicates, near-duplicates, and spam signals."""
    subset = [it for it in (items or []) if isinstance(it, dict)][:max_items]
    n = len(subset)
    if n == 0:
        return {
            "total_reviewed": 0,
            "suspicious_count": 0,
            "needs_review_count": 0,
            "clean_count": 0,
            "exact_duplicate_groups": 0,
            "near_duplicate_pairs": 0,
            "note": "No reviews supplied for spam inspection.",
            "flagged_reviews": [],
        }

    texts = [str(it.get("text") or "").strip() for it in subset]
    norm_texts = [re.sub(r"\s+", " ", t.lower()).strip() for t in texts]
    hashes = [hashlib.sha1(nt.encode("utf-8")).hexdigest() if nt else "" for nt in norm_texts]
    hash_counts = Counter(h for h in hashes if h)

    # TF-IDF cosine similarity for near-duplicates (capped safely for speed)
    near_dup_map: dict[int, tuple[int, float]] = {}
    near_dup_pairs = 0
    if 2 <= n <= 600:
        non_empty_indices = [i for i, nt in enumerate(norm_texts) if len(nt) >= 12]
        if len(non_empty_indices) >= 2:
            try:
                vec = TfidfVectorizer(
                    token_pattern=MULTILINGUAL_TOKEN_PATTERN,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                )
                X = vec.fit_transform([norm_texts[i] for i in non_empty_indices])
                sim = cosine_similarity(X)
                np.fill_diagonal(sim, 0.0)
                seen_pairs = set()
                for local_i, orig_i in enumerate(non_empty_indices):
                    best_j = int(np.argmax(sim[local_i]))
                    best_sim = float(sim[local_i, best_j])
                    orig_j = non_empty_indices[best_j]
                    if best_sim >= 0.85 and hashes[orig_i] != hashes[orig_j]:
                        near_dup_map[orig_i] = (orig_j, round(best_sim, 3))
                        pair_key = (min(orig_i, orig_j), max(orig_i, orig_j))
                        if pair_key not in seen_pairs:
                            seen_pairs.add(pair_key)
                            near_dup_pairs += 1
            except Exception:
                pass

    flagged: list[dict[str, Any]] = []
    suspicious_cnt = 0
    needs_review_cnt = 0

    for idx, raw_text in enumerate(texts):
        if not raw_text:
            continue
        score = 0.0
        reasons: list[str] = []
        dup_size = hash_counts.get(hashes[idx], 1)

        if dup_size >= 2:
            score += min(0.65, 0.35 + (dup_size - 2) * 0.12)
            reasons.append(f"Exact duplicate text appears {dup_size} times in this batch")

        if idx in near_dup_map:
            peer_idx, sim_val = near_dup_map[idx]
            score += 0.36
            reasons.append(f"Near-duplicate of review #{peer_idx + 1} ({sim_val * 100:.0f}% similarity)")

        if PROMO_URL_RE.search(raw_text):
            score += 0.34
            reasons.append("Contains promotional link or domain pattern")

        if PHONE_RE.search(raw_text):
            score += 0.30
            reasons.append("Contains phone-number-like sequence")

        if PROMO_WORDS_RE.search(raw_text):
            score += 0.38
            reasons.append("Contains promotional / spam-style call-to-action phrase")

        words = re.findall(r"[a-zA-Z\u0900-\u097F]+", raw_text.lower())
        if len(words) >= 6:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.45:
                score += 0.28
                reasons.append(f"Highly repetitive wording (only {unique_ratio * 100:.0f}% unique words)")

        if EXCESS_PUNCT_RE.search(raw_text):
            score += 0.14
            reasons.append("Excessive repeated punctuation (e.g., '!!!!')")

        if REPEAT_CHAR_RE.search(raw_text):
            score += 0.14
            reasons.append("Elongated repeated characters pattern")

        alpha_chars = [c for c in raw_text if c.isascii() and c.isalpha()]
        if len(alpha_chars) >= 14:
            caps_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
            if caps_ratio >= 0.78:
                score += 0.16
                reasons.append(f"Mostly uppercase text ({caps_ratio * 100:.0f}% caps)")

        if 1 <= len(words) <= 2 and all(w in GENERIC_HYPE_SET for w in words) and dup_size >= 2:
            score += 0.12
            reasons.append("Generic repeated short praise/complaint phrase")

        score = round(min(0.98, score), 3)
        if score >= 0.55:
            status = "suspicious"
            suspicious_cnt += 1
        elif score >= 0.26:
            status = "needs_review"
            needs_review_cnt += 1
        else:
            continue

        flagged.append(
            {
                "row": int(subset[idx].get("row") or (idx + 1)),
                "text": raw_text[:240],
                "sentiment": str(subset[idx].get("sentiment") or "neutral").lower(),
                "status": status,
                "spam_score": score,
                "spam_score_percent": round(score * 100, 1),
                "duplicate_count": dup_size,
                "reasons": reasons,
            }
        )

    flagged.sort(key=lambda it: it["spam_score"], reverse=True)
    exact_dup_groups = sum(1 for c in hash_counts.values() if c >= 2)
    clean_cnt = max(0, n - suspicious_cnt - needs_review_cnt)

    return {
        "total_reviewed": n,
        "suspicious_count": suspicious_cnt,
        "needs_review_count": needs_review_cnt,
        "clean_count": clean_cnt,
        "exact_duplicate_groups": exact_dup_groups,
        "near_duplicate_pairs": near_dup_pairs,
        "note": (
            "Flags indicate suspicious or repetitive patterns for human verification — "
            "reviews are never automatically declared fake without sufficient evidence."
        ),
        "flagged_reviews": flagged[:120],
    }
