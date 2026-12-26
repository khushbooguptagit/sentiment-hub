"""Topic & Trend Discovery using TF-IDF + NMF (with small-batch fallback).

Discovers meaningful recurring topics across multilingual feedback (EN / HI / Hinglish):
- Top keywords per topic + clean human-readable label
- Topic-wise sentiment distribution (Positive / Neutral / Negative counts & %)
- Common customer complaints (negative topics/snippets) vs. praise (positive topics/snippets)
- Emerging topics (comparing recent half vs. earlier half when timestamps exist)
Zero extra dependencies — runs purely on scikit-learn + numpy.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from text_utils import MULTILINGUAL_STOPWORDS, MULTILINGUAL_TOKEN_PATTERN, clean_text

EXTRA_TOPIC_STOPWORDS = set(MULTILINGUAL_STOPWORDS) | {
    "very", "really", "just", "also", "get", "got", "one", "two", "day", "days",
    "like", "good", "bad", "great", "nice", "best", "worst", "amazing", "awesome",
    "terrible", "awful", "horrible", "ok", "okay", "not", "no", "never",
    "bahut", "bohot", "bht", "ekdam", "kafi", "bilkul", "nahi", "achha", "achhi",
    "kharab", "bekar", "badhiya", "mast", "gaya", "gayi", "raha", "rahi", "wala",
    "बहुत", "अच्छा", "अच्छी", "खराब", "बेकार", "नहीं", "बिल्कुल", "बढ़िया",
    "hai", "hain", "tha", "thi", "the", "ye", "wo", "mera", "meri", "mujhe",
}


def discover_topics(
    items: list[dict[str, Any]],
    n_topics: int | None = None,
    max_items: int = 1200,
) -> dict[str, Any]:
    """Extract topics, sentiment breakdown, praise/complaints, and emerging trends."""
    valid: list[dict[str, Any]] = []
    cleaned_docs: list[str] = []
    for it in (items or [])[:max_items]:
        if not isinstance(it, dict):
            continue
        raw = str(it.get("text") or "").strip()
        cl = clean_text(raw)
        if not cl:
            continue
        sent = str(it.get("sentiment") or "neutral").lower()
        if sent not in ("positive", "neutral", "negative"):
            sent = "neutral"
        valid.append({"text": raw, "sentiment": sent, "timestamp": str(it.get("timestamp") or "")})
        cleaned_docs.append(cl)

    n_docs = len(cleaned_docs)
    if n_docs < 4:
        return {
            "method": "TF-IDF + NMF",
            "total_documents": n_docs,
            "topic_count": 0,
            "topics": [],
            "top_complaints": [],
            "top_praise": [],
            "emerging_topics": [],
            "note": "Provide at least 4 analyzed texts or reviews to discover meaningful topics.",
        }

    # Pick sensible topic count automatically when not specified
    if n_topics is None:
        if n_docs < 10:
            k = 2
        elif n_docs < 24:
            k = 3
        elif n_docs < 60:
            k = 4
        elif n_docs < 150:
            k = 5
        else:
            k = 6
    else:
        k = max(2, min(8, int(n_topics), n_docs // 2))

    vec = TfidfVectorizer(
        lowercase=True,
        token_pattern=MULTILINGUAL_TOKEN_PATTERN,
        stop_words=sorted(EXTRA_TOPIC_STOPWORDS),
        ngram_range=(1, 2),
        min_df=2 if n_docs >= 12 else 1,
        max_df=0.88 if n_docs >= 10 else 1.0,
        max_features=2500,
        sublinear_tf=True,
    )
    try:
        X = vec.fit_transform(cleaned_docs)
    except ValueError:
        return {
            "method": "TF-IDF + NMF",
            "total_documents": n_docs,
            "topic_count": 0,
            "topics": [],
            "top_complaints": [],
            "top_praise": [],
            "emerging_topics": [],
            "note": "Texts share too few repeating keywords to form distinct topics.",
        }

    feature_names = vec.get_feature_names_out()
    if len(feature_names) < 2:
        return {
            "method": "TF-IDF + NMF",
            "total_documents": n_docs,
            "topic_count": 0,
            "topics": [],
            "top_complaints": [],
            "top_praise": [],
            "emerging_topics": [],
            "note": "Insufficient distinct vocabulary across the batch for topic modeling.",
        }

    k = min(k, len(feature_names), n_docs)
    nmf = NMF(n_components=k, random_state=42, init="nndsvda", max_iter=300)
    W = nmf.fit_transform(X)
    H = nmf.components_

    # Assign each doc to its dominant topic
    doc_topics = np.argmax(W, axis=1)
    has_timestamps = sum(1 for d in valid if d["timestamp"]) >= max(4, n_docs // 2)

    if has_timestamps:
        order = sorted(range(n_docs), key=lambda i: valid[i]["timestamp"])
    else:
        order = list(range(n_docs))
    split_pt = max(1, len(order) // 2)
    older_set = set(order[:split_pt])
    newer_set = set(order[split_pt:])

    topics_out: list[dict[str, Any]] = []
    emerging: list[dict[str, Any]] = []

    for t_idx in range(k):
        member_idxs = [i for i in range(n_docs) if int(doc_topics[i]) == t_idx]
        if not member_idxs:
            continue
        top_term_idxs = np.argsort(H[t_idx])[::-1][:6]
        keywords = [str(feature_names[j]) for j in top_term_idxs if H[t_idx, j] > 0]
        if not keywords:
            continue
        label = " / ".join(kw.title() for kw in keywords[:2])

        sent_counter: Counter[str] = Counter(valid[i]["sentiment"] for i in member_idxs)
        total_m = len(member_idxs)
        pos_n = int(sent_counter.get("positive", 0))
        neu_n = int(sent_counter.get("neutral", 0))
        neg_n = int(sent_counter.get("negative", 0))
        dom_sent = "positive" if pos_n >= max(neu_n, neg_n) else ("negative" if neg_n >= neu_n else "neutral")

        # Pick strongest representative excerpts
        ranked_members = sorted(member_idxs, key=lambda i: float(W[i, t_idx]), reverse=True)
        examples = [valid[i]["text"][:140] for i in ranked_members[:2]]

        # Trend growth (newer half share vs older half share)
        old_hits = sum(1 for i in member_idxs if i in older_set)
        new_hits = sum(1 for i in member_idxs if i in newer_set)
        old_share = old_hits / max(1, len(older_set))
        new_share = new_hits / max(1, len(newer_set))
        growth_pct = round((new_share - old_share) * 100, 1)

        topic_obj = {
            "id": int(t_idx + 1),
            "label": label,
            "keywords": keywords,
            "count": total_m,
            "share_percent": round(total_m / n_docs * 100, 1),
            "dominant_sentiment": dom_sent,
            "sentiment_counts": {"positive": pos_n, "neutral": neu_n, "negative": neg_n},
            "sentiment_pcts": {
                "positive": round(pos_n / total_m * 100, 1),
                "neutral": round(neu_n / total_m * 100, 1),
                "negative": round(neg_n / total_m * 100, 1),
            },
            "examples": examples,
            "trend_delta_pct": growth_pct,
        }
        topics_out.append(topic_obj)
        if growth_pct >= 5.0 and new_hits >= 2:
            emerging.append(
                {
                    "label": label,
                    "keywords": keywords[:4],
                    "recent_count": new_hits,
                    "earlier_count": old_hits,
                    "trend_delta_pct": growth_pct,
                    "dominant_sentiment": dom_sent,
                }
            )

    topics_out.sort(key=lambda t: t["count"], reverse=True)
    emerging.sort(key=lambda e: e["trend_delta_pct"], reverse=True)

    complaints = [
        {
            "topic": t["label"],
            "negative_count": t["sentiment_counts"]["negative"],
            "negative_pct": t["sentiment_pcts"]["negative"],
            "sample": t["examples"][0] if t["examples"] else "",
        }
        for t in sorted(topics_out, key=lambda t: t["sentiment_counts"]["negative"], reverse=True)
        if t["sentiment_counts"]["negative"] > 0
    ][:5]

    praise = [
        {
            "topic": t["label"],
            "positive_count": t["sentiment_counts"]["positive"],
            "positive_pct": t["sentiment_pcts"]["positive"],
            "sample": t["examples"][0] if t["examples"] else "",
        }
        for t in sorted(topics_out, key=lambda t: t["sentiment_counts"]["positive"], reverse=True)
        if t["sentiment_counts"]["positive"] > 0
    ][:5]

    return {
        "method": "TF-IDF + Non-Negative Matrix Factorization (NMF)",
        "total_documents": n_docs,
        "topic_count": len(topics_out),
        "uses_timestamps": has_timestamps,
        "topics": topics_out,
        "top_complaints": complaints,
        "top_praise": praise,
        "emerging_topics": emerging[:4],
        "note": (
            "Topics discovered automatically from text similarity. "
            + ("Emerging trends compare newer vs. earlier timestamps." if has_timestamps else "Emerging trends compare later vs. earlier batch entries.")
        ),
    }
