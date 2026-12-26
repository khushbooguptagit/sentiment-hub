"""Aspect-Based Sentiment Analysis (ABSA) powered by the existing ML sentiment model.

How it works (zero hardcoded sentiment rules):
1. Splits multi-opinion text on contrast/conjunction boundaries (English, Hindi, Hinglish).
2. Identifies domain aspects mentioned in each clause (e.g., Food, Service, Price, Delivery,
   Quality, Battery, Camera, Staff, Ambience, Design, Support, Performance, etc.).
3. Runs each clause through the REAL trained ML `analyze_fn(clause, language_hint)` callback
   to obtain genuine calibrated sentiment polarity and confidence %.
4. Only returns aspect records when at least one known aspect is detected inside a
   meaningful clause (keeps single-opinion non-aspect statements uncluttered).
"""

from __future__ import annotations

import re
from typing import Any, Callable

# Canonical aspect label -> lowercase keyword aliases (EN, Hindi Devanagari, Hinglish)
ASPECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Food": ("food", "meal", "dish", "taste", "pizza", "burger", "biryani", "curry", "dinner", "lunch", "breakfast", "snack", "coffee", "tea", "dessert", "खाना", "भोजन", "स्वाद", "डिश", "चाय", "कॉफी", "khana", "swad", "tasty"),
    "Service": ("service", "hospitality", "waiter", "serving", "सर्विस", "सेवा", "वेटर"),
    "Staff": ("staff", "employee", "employees", "manager", "team", "cashier", "host", "behaviour", "behavior", "attitude", "स्टाफ", "व्यवहार", "कर्मचारी", "vyavahar"),
    "Price": ("price", "pricing", "cost", "expensive", "cheap", "affordable", "money", "worth", "value", "bill", "कीमत", "दाम", "महंगा", "सस्ता", "पैसा", "paisa", "keemat", "daam", "mehenga", "sasta"),
    "Delivery": ("delivery", "shipping", "courier", "parcel", "order", "arrived", "late", "delay", "delayed", "डिलीवरी", "पार्सल", "ऑर्डर", "डिलीवर", "deri"),
    "Packaging": ("packaging", "package", "box", "packing", "wrapped", "damaged", "पैकेजिंग", "पैकिंग", "डिब्बा", "बॉक्स"),
    "Quality": ("quality", "build", "material", "fabric", "durability", "durable", "क्वालिटी", "गुणवत्ता", "मटेरियल", "कपड़ा"),
    "Battery": ("battery", "charge", "charging", "charger", "backup", "बैटरी", "चार्जिंग", "चार्ज"),
    "Camera": ("camera", "photo", "photos", "video", "selfie", "lens", "picture", "कैमरा", "फोटो", "वीडियो"),
    "Screen": ("screen", "display", "brightness", "touch", "resolution", "स्क्रीन", "डिस्प्ले"),
    "Sound": ("sound", "audio", "speaker", "speakers", "bass", "mic", "microphone", "volume", "आवाज़", "आवाज", "साउंड", "स्पीकर"),
    "Performance": ("performance", "speed", "fast", "slow", "lag", "lagging", "hang", "hanging", "processor", "ram", "gaming", "परफॉर्मेंस", "स्पीड", "धीमा", "तेज़"),
    "Ambience": ("ambience", "ambiance", "atmosphere", "interior", "decor", "music", "vibe", "place", "माहौल", "जगह", "mahaul"),
    "Cleanliness": ("clean", "cleanliness", "hygiene", "dirty", "washroom", "bathroom", "साफ", "सफाई", "गंदा", "safai", "ganda"),
    "Room": ("room", "bed", "hotel", "stay", "ac", "wifi", "कमरा", "बेड", "होटल", "वाईफाई"),
    "Support": ("support", "customer care", "helpdesk", "refund", "return", "warranty", "सपोर्ट", "रिफंड", "रिटर्न"),
    "Design": ("design", "look", "looks", "style", "ui", "interface", "layout", "डिजाइन", "लुक"),
    "App": ("app", "website", "site", "login", "checkout", "update", "bug", "crash", "ऐप", "वेबसाइट"),
    "Movie": ("movie", "film", "story", "plot", "acting", "direction", "climax", "फिल्म", "मूवी", "कहानी", "एक्टिंग"),
}

# Split on contrast words & punctuation separating distinct opinions
CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*[;,।|]\s*|\s+(?:but|however|although|though|yet|while|whereas|except|unfortunately|लेकिन|मगर|परंतु|किंतु|lekin|magar|parantu)\s+|\s+पर\s+|\s+par\s+)",
    flags=re.IGNORECASE,
)

# Secondary split on "and" / "और" / "aur" only if both halves mention different aspects
AND_SPLIT_RE = re.compile(r"\s+(?:and|और|aur)\s+", flags=re.IGNORECASE)

WORD_BOUNDARY_RE = re.compile(r"[^a-zA-Z\u0900-\u097F]+")


def _detect_aspects_in_clause(clause: str) -> list[str]:
    lower = clause.lower()
    tokens = set(t for t in WORD_BOUNDARY_RE.split(lower) if t)
    found: list[str] = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        for kw in keywords:
            if " " in kw:
                if kw in lower:
                    found.append(aspect)
                    break
            elif kw in tokens:
                found.append(aspect)
                break
    return found


def _split_opinion_clauses(text: str) -> list[str]:
    primary = [c.strip(" .!?-") for c in CLAUSE_SPLIT_RE.split(text) if c.strip(" .!?-")]
    clauses: list[str] = []
    for seg in primary:
        sub = [s.strip(" .!?-") for s in AND_SPLIT_RE.split(seg) if s.strip(" .!?-")]
        if len(sub) >= 2:
            aspect_sets = [set(_detect_aspects_in_clause(s)) for s in sub]
            # Only split on "and" if halves carry distinct non-empty aspect mentions
            if all(a for a in aspect_sets) and len(set().union(*aspect_sets)) > len(aspect_sets[0]):
                clauses.extend(sub)
                continue
        clauses.append(seg)
    return clauses


def extract_aspect_sentiments(
    text: str,
    analyze_fn: Callable[[str, str], dict[str, Any]],
    language_hint: str = "auto",
) -> list[dict[str, Any]]:
    """Return real ML sentiment predictions per detected aspect clause.

    Each item:
        {
            "aspect": "Food",
            "clause": "The food was excellent",
            "sentiment": "positive",
            "label": "Positive",
            "emoji": "😊",
            "confidence": 0.96,
            "confidence_percent": 96.0,
        }
    """
    raw = (text or "").strip()
    if len(raw) < 6:
        return []

    clauses = _split_opinion_clauses(raw)
    results: list[dict[str, Any]] = []
    seen_aspects: set[str] = set()

    # Only run ABSA when multiple clauses exist OR at least one explicit aspect is clearly mentioned
    for clause in clauses:
        if len(clause.split()) < 2:
            continue
        aspects = _detect_aspects_in_clause(clause)
        if not aspects:
            continue
        try:
            pred = analyze_fn(clause, language_hint)
        except Exception:
            continue

        for aspect in aspects[:2]:
            if aspect in seen_aspects:
                continue
            seen_aspects.add(aspect)
            results.append(
                {
                    "aspect": aspect,
                    "clause": clause,
                    "sentiment": pred["sentiment"],
                    "label": pred["label"],
                    "emoji": pred["emoji"],
                    "confidence": pred["confidence"],
                    "confidence_percent": pred["confidence_percent"],
                    "emotion": pred.get("emotion"),
                    "emotion_label": pred.get("emotion_label"),
                    "emotion_emoji": pred.get("emotion_emoji"),
                }
            )

    return results
