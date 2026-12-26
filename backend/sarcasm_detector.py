"""Evidence-based Sarcasm Detection for English, Hindi, and Hinglish.

Design guarantees:
- NEVER overrides or mutates the primary ML sentiment prediction automatically.
- Distinguishes literal sentiment from possible intended sentiment.
- Explicitly communicates uncertainty when sarcasm cannot be determined reliably.
"""

from __future__ import annotations

import re
from typing import Any

# Strong ironic markers / phrases / emojis
SARCASTIC_PHRASE_RES = (
    (re.compile(r"(?:^|\s)/s(?:\s|$|[.!?,])", re.I), "Explicit sarcasm tag (/s)", 0.72),
    (re.compile(r"\byeah\s+right\b", re.I), "Sarcastic phrase 'yeah right'", 0.56),
    (re.compile(r"\bsure\s+(?:thing|buddy|jan|whatever)\b", re.I), "Dismissive ironic phrase", 0.34),
    (re.compile(r"\bjust\s+what\s+i\s+needed\b", re.I), "Ironic frustration phrase 'just what I needed'", 0.52),
    (re.compile(r"\bthanks\s+(?:a\s+lot|for\s+nothing)\b", re.I), "Ironic gratitude phrase", 0.50),
    (re.compile(r"\bslow\s+clap\b", re.I), "Sarcastic idiom 'slow clap'", 0.60),
    (re.compile(r"\boh\s+(?:great|wonderful|fantastic|brilliant|joy|awesome)\b", re.I), "Exclamatory ironic praise opener", 0.42),
    (re.compile(r"\blove\s+(?:it\s+when|how\s+.*\b(?:crash|break|late|fail|bug|slow|wrong|worst|never))", re.I), "Ironic 'love how/when' paired with failure", 0.64),
    (re.compile(r"\b(?:great|amazing|brilliant|wonderful|awesome|genius)\s+(?:job|work)\b.*\b(?:break|broke|broken|crash|fail|ruin|late|delay|wrong|destroy|mess|lose|lost)", re.I), "Praise juxtaposed with failure event", 0.68),
    (re.compile(r"\bwah\s+kya\s+(?:baat|service|kaam|quality|dimag)\b", re.I), "Hinglish ironic opener 'wah kya...'", 0.46),
    (re.compile(r"\bbahut\s+khoob\b", re.I), "Hinglish ironic praise phrase 'bahut khoob'", 0.30),
    (re.compile(r"वाह\s+क्या\s+(?:बात|सर्विस|काम|क्वालिटी)", re.I), "Hindi ironic opener 'वाह क्या...'", 0.46),
    (re.compile(r"शाबाश\s+(?:बेटा|बहुत|कमाल)", re.I), "Hindi ironic praise 'शाबाश'", 0.40),
)

SARCASTIC_EMOJIS = {
    "🙄": ("Eye-roll emoji (🙄)", 0.50),
    "🙃": ("Upside-down smile emoji (🙃)", 0.34),
    "😒": ("Unamused emoji (😒)", 0.32),
    "🤡": ("Clown emoji (🤡)", 0.44),
    "👏": ("Clap emoji (possible ironic applause)", 0.14),
}

POSITIVE_WORDS = {
    "great", "amazing", "awesome", "excellent", "wonderful", "brilliant", "fantastic",
    "perfect", "genius", "love", "best", "super", "flawless", "stellar", "lovely",
    "badhiya", "shandaar", "kamaal", "zabardast", "mast", "achha", "achhi", "wah",
    "बढ़िया", "शानदार", "कमाल", "जबरदस्त", "अच्छा", "वाह", "उत्कृष्ट",
}

NEGATIVE_EVENT_WORDS = {
    "broke", "broken", "crash", "crashes", "crashed", "crashing", "late", "delay", "delayed",
    "waited", "waiting", "hours", "lost", "missing", "wrong", "dead", "stuck", "frozen",
    "scam", "fraud", "refund", "worst", "terrible", "awful", "horrible", "trash", "garbage",
    "fail", "failed", "failure", "useless", "nothing", "bug", "bugs", "error", "slow",
    "damage", "damaged", "leaking", "empty", "ignored", "rude", "never", "ruined", "mess",
    "toot", "tuta", "toota", "kharab", "bekar", "barbad", "barbaad", "deri", "dhokha",
    "bakwaas", "bakwas", "ghatiya", "faltu", "band", "hang", "lag", "gaya", "nahi",
    "टूट", "टूटा", "खराब", "बेकार", "बर्बाद", "देरी", "धोखा", "घटिया", "बकवास", "फालतू", "बंद",
}

QUOTED_PRAISE_RE = re.compile(
    r'["“\'‘]((?:great|amazing|awesome|excellent|best|perfect|fast|smart|helpful|quality|premium|pro|genius|badhiya|shandaar))["”\'’]',
    re.I,
)
CAPS_PRAISE_RE = re.compile(r"\b(?:GREAT|AMAZING|AWESOME|PERFECT|BRILLIANT|WONDERFUL|BEST|GENIUS|EXCELLENT)\b")
ELLIPSIS_RE = re.compile(r"\.{3,}|…")
TOKEN_RE = re.compile(r"[a-zA-Z\u0900-\u097F]+")


def detect_sarcasm(
    text: str,
    literal_sentiment: str = "neutral",
    aspects: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Estimate sarcasm probability and return structured, cautious evidence."""
    raw = str(text or "").strip()
    if not raw:
        return {
            "status": "unlikely",
            "label": "No Strong Sarcasm Signals",
            "score": 0.0,
            "uncertainty": "high",
            "literal_sentiment": literal_sentiment,
            "possible_intended_sentiment": None,
            "signals": [],
            "note": "Primary sentiment prediction is preserved unchanged.",
        }

    score = 0.0
    signals: list[str] = []
    tokens = [t.lower() for t in TOKEN_RE.findall(raw)]
    token_set = set(tokens)

    # 1. Phrase / idiom signals
    for pattern, desc, weight in SARCASTIC_PHRASE_RES:
        if pattern.search(raw):
            score += weight
            signals.append(desc)

    # 2. Sarcastic emojis
    for emo, (desc, weight) in SARCASTIC_EMOJIS.items():
        if emo in raw:
            score += weight
            signals.append(desc)

    # 3. Sentiment / event incongruity (praise words paired with negative real-world events)
    pos_hits = sorted(token_set & POSITIVE_WORDS)
    neg_event_hits = sorted(token_set & NEGATIVE_EVENT_WORDS)
    # Exclude plain negation inside normal praise ("never looked better" / "not bad")
    has_failure_noun = any(
        w in neg_event_hits
        for w in (
            "broke", "broken", "crash", "crashes", "crashed", "late", "delay", "delayed",
            "waited", "waiting", "hours", "lost", "missing", "wrong", "dead", "stuck",
            "scam", "fraud", "refund", "worst", "terrible", "awful", "horrible", "trash",
            "garbage", "failed", "failure", "useless", "bug", "bugs", "error", "damage",
            "damaged", "ruined", "mess", "toot", "tuta", "toota", "kharab", "bekar",
            "barbad", "barbaad", "deri", "dhokha", "bakwaas", "bakwas", "ghatiya", "टूट",
            "टूटा", "खराब", "बेकार", "बर्बाद", "देरी", "धोखा", "घटिया",
        )
    )
    if pos_hits and has_failure_noun:
        score += 0.34
        signals.append(
            f"Positive wording ({', '.join(pos_hits[:2])}) clashes with negative event context"
        )

    # 4. Scare-quoted praise ("amazing", "fast", etc.)
    quoted = QUOTED_PRAISE_RE.findall(raw)
    if quoted:
        score += 0.42
        signals.append(f'Quotation marks around praise ("{quoted[0]}") suggest irony')

    # 5. All-caps praise paired with negative cue or ellipsis
    if CAPS_PRAISE_RE.search(raw) and (has_failure_noun or ELLIPSIS_RE.search(raw) or "!" in raw):
        score += 0.24
        signals.append("Emphatic ALL-CAPS praise with contrasting tone cues")

    # 6. Trailing ellipsis on short positive phrase ("Great...", "Wonderful...")
    if ELLIPSIS_RE.search(raw) and pos_hits and len(tokens) <= 10:
        score += 0.20
        signals.append("Trailing ellipsis after praise word (possible deadpan tone)")

    # 7. Mixed aspect contradiction check (informational only; mixed reviews are often genuine!)
    if aspects and len(aspects) >= 2:
        sent_set = {str(a.get("sentiment", "")).lower() for a in aspects}
        if "positive" in sent_set and "negative" in sent_set and (score > 0.15):
            score += 0.10
            signals.append("Conflicting aspect polarities amplify possible irony")

    # 8. Clap emoji alone is weak; only counts heavily when combined with other cues
    if len(signals) == 1 and "Clap emoji" in signals[0]:
        score = min(score, 0.14)

    score = round(min(0.96, score), 3)

    if score >= 0.60:
        status = "likely_sarcastic"
        label = "Likely Sarcastic"
        uncertainty = "low" if score >= 0.78 else "medium"
        if literal_sentiment == "positive":
            intended = "negative"
        elif literal_sentiment == "negative":
            intended = "positive"
        else:
            intended = "negative" if pos_hits else "unclear"
        note = (
            "Strong sarcasm cues detected. Original ML sentiment prediction is kept "
            "unchanged — review the literal vs. possible intended sentiment carefully."
        )
    elif score >= 0.30:
        status = "uncertain"
        label = "Uncertain — Possible Sarcasm"
        uncertainty = "high"
        intended = "negative" if literal_sentiment == "positive" else None
        note = (
            "Some ironic cues were found, but sarcasm cannot be confirmed reliably from "
            "short text alone. Primary prediction is preserved unchanged."
        )
    else:
        status = "unlikely"
        label = "No Strong Sarcasm Signals"
        uncertainty = "low" if len(tokens) >= 4 else "medium"
        intended = None
        note = "No strong irony patterns detected. Primary prediction is preserved unchanged."

    return {
        "status": status,
        "label": label,
        "score": score,
        "score_percent": round(score * 100, 1),
        "uncertainty": uncertainty,
        "literal_sentiment": literal_sentiment,
        "possible_intended_sentiment": intended,
        "signals": signals,
        "override_applied": False,
        "note": note,
    }
