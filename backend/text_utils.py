"""Multilingual text preprocessing and language detection utilities.

Supports:
- English (Latin script)
- Hindi (Devanagari script: \u0900-\u097F)
- Hinglish (Romanized Hindi written in Latin script, often mixed with English)

Key design principles:
1. Never strip Devanagari characters or combining vowel signs (matras).
2. Normalize common English contractions and Hinglish spelling variations.
3. Preserve negation words ("not", "never", "no", "नहीं", "मत", "कभी नहीं",
   "nahi", "mat", "kabhi nahi") because negations flip sentiment polarity.
4. Detect language automatically while allowing explicit user override.
"""

from __future__ import annotations

import re
import unicodedata

SUPPORTED_LANGUAGES = {"auto", "english", "hindi", "hinglish"}

LANGUAGE_LABELS = {
    "english": "English",
    "hindi": "Hindi (हिंदी)",
    "hinglish": "Hinglish",
}

# Devanagari Unicode range (includes Hindi letters, matras, chandrabindu, etc.)
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_LETTER_RE = re.compile(r"[a-zA-Z]")

# Common English contractions normalized so negation patterns stay consistent
ENGLISH_CONTRACTIONS = (
    (r"\bcan't\b", "cannot"),
    (r"\bwon't\b", "will not"),
    (r"\bshan't\b", "shall not"),
    (r"\bain't\b", "is not"),
    (r"\bdon't\b", "do not"),
    (r"\bdoesn't\b", "does not"),
    (r"\bdidn't\b", "did not"),
    (r"\bisn't\b", "is not"),
    (r"\baren't\b", "are not"),
    (r"\bwasn't\b", "was not"),
    (r"\bweren't\b", "were not"),
    (r"\bhaven't\b", "have not"),
    (r"\bhasn't\b", "has not"),
    (r"\bhadn't\b", "had not"),
    (r"\bwouldn't\b", "would not"),
    (r"\bcouldn't\b", "could not"),
    (r"\bshouldn't\b", "should not"),
    (r"\bit's\b", "it is"),
    (r"\bthat's\b", "that is"),
    (r"\bthere's\b", "there is"),
    (r"\bwhat's\b", "what is"),
    (r"\bwho's\b", "who is"),
    (r"\bi'm\b", "i am"),
    (r"\byou're\b", "you are"),
    (r"\bwe're\b", "we are"),
    (r"\bthey're\b", "they are"),
    (r"\bi've\b", "i have"),
    (r"\byou've\b", "you have"),
    (r"\bwe've\b", "we have"),
    (r"\bi'll\b", "i will"),
    (r"\byou'll\b", "you will"),
    (r"\bn't\b", " not"),
)

# Common Hinglish spelling variants mapped to canonical forms (whole-word only)
HINGLISH_NORMALIZATIONS = {
    # Negations
    "nhi": "nahi",
    "nhin": "nahi",
    "nahin": "nahi",
    "nahii": "nahi",
    "nah": "nahi",
    "nahee": "nahi",
    "nai": "nahi",
    "kbi": "kabhi",
    "kbhi": "kabhi",
    "bilkl": "bilkul",
    "blkl": "bilkul",
    "bkl": "bilkul",
    # Intensifiers / common words
    "bht": "bahut",
    "bhut": "bahut",
    "bhot": "bahut",
    "bohot": "bahut",
    "boht": "bahut",
    "bahoot": "bahut",
    "bhuut": "bahut",
    "zyada": "jyada",
    "zada": "jyada",
    "jyad": "jyada",
    "ekdm": "ekdam",
    "ekdum": "ekdam",
    "kaafi": "kafi",
    "thora": "thoda",
    "thda": "thoda",
    "sbse": "sabse",
    "kch": "kuch",
    "kuchh": "kuch",
    # Pronouns / auxiliaries
    "yeh": "ye",
    "woh": "wo",
    "mai": "main",
    "mjhe": "mujhe",
    "mujko": "mujhko",
    "hoga": "hoga",
    "haiga": "hai",
    "ha": "hai",
    "he": "he",  # Kept unchanged to avoid breaking English pronoun "he"
    "krna": "karna",
    "kr": "kar",
    "kro": "karo",
    "kiya": "kiya",
    "kya": "kya",
    "kyu": "kyun",
    "kyunki": "kyunki",
    "lgta": "lagta",
    "lga": "laga",
    "lgi": "lagi",
    # Positive / Negative / Neutral descriptors
    "acha": "achha",
    "accha": "achha",
    "achcha": "achha",
    "achaa": "achha",
    "achchha": "achha",
    "achhi": "achhi",
    "achi": "achhi",
    "acchi": "achhi",
    "achhe": "achhe",
    "ache": "achhe",
    "acche": "achhe",
    "badiya": "badhiya",
    "bdiya": "badhiya",
    "badhia": "badhiya",
    "badia": "badhiya",
    "bhadiya": "badhiya",
    "mst": "mast",
    "mastt": "mast",
    "shandar": "shandaar",
    "kamal": "kamaal",
    "zabardst": "zabardast",
    "jbrdst": "zabardast",
    "jabardast": "zabardast",
    "bekaar": "bekar",
    "bekr": "bekar",
    "kharb": "kharab",
    "kharaab": "kharab",
    "khrab": "kharab",
    "ghatia": "ghatiya",
    "ghatya": "ghatiya",
    "ganda": "ganda",
    "bakwas": "bakwaas",
    "bakvas": "bakwaas",
    "bakwaas": "bakwaas",
    "faltu": "faltu",
    "faaltu": "faltu",
    "psnd": "pasand",
    "pasnd": "pasand",
    "psand": "pasand",
    "nfrat": "nafrat",
    "pyar": "pyaar",
    "thik": "theek",
    "thk": "theek",
    "theek": "theek",
    "smjh": "samajh",
    "sahi": "sahi",
    "shi": "sahi",
    "waise": "waise",
    "wese": "waise",
    "plz": "please",
    "pls": "please",
    "thx": "thanks",
    "thnx": "thanks",
    "osm": "awesome",
    "awsm": "awesome",
    "gr8": "great",
    "gud": "good",
    "fav": "favorite",
    "favourite": "favorite",
    "behaviour": "behavior",
    "behavour": "behavior",
    "colour": "color",
    "flavour": "flavor",
    "centre": "center",
    # Informal / insult spelling variants
    "badsuraat": "badsurat",
    "bdsoorat": "badsurat",
    "badsoorat": "badsurat",
    "bewkuf": "bewakoof",
    "bewkoof": "bewakoof",
    "bewakuf": "bewakoof",
    "bevkoof": "bewakoof",
    "badtamiz": "badtameez",
    "bdtmz": "badtameez",
    "badtamez": "badtameez",
    "khoobsuraat": "khoobsurat",
    "khubsurat": "khoobsurat",
    "khubsuraat": "khoobsurat",
    "pgl": "pagal",
    "paagal": "pagal",
    "ghamndi": "ghamandi",
    "jhuta": "jhoota",
    "jhootha": "jhoota",
    "alsi": "aalasi",
    "alasi": "aalasi",
    "ulloo": "ullu",
    "insan": "insaan",
    "inshan": "insaan",
    "dimag": "dimaag",
    "dmag": "dimaag",
    "akalmnd": "akalmand",
    "sundr": "sundar",
    "pyara": "pyaara",
    "pyare": "pyaare",
    "dogle": "dogale",
    "dogla": "dogale",
    "dogala": "dogale",
    "doglee": "dogale",
    "dhokebaaz": "dhokhebaaz",
    "dhokebaz": "dhokhebaaz",
    "beshram": "besharam",
    "bshrm": "besharam",
    "ghinona": "ghinauna",
    "kamina": "kamina",
    "nalayak": "nalayak",
    "nikamma": "nikamma",
    "matlabi": "matlabi",
    "lalchi": "lalchi",
    "swarthi": "swarthi",
    "bharosha": "bharosa",
    "acche": "achhe",
    "accha": "achha",
}

# Light Devanagari normalization for frequent informal spelling differences
DEVANAGARI_NORMALIZATIONS = {
    "नही": "नहीं",
    "नहि": "नहीं",
    "अछा": "अच्छा",
    "अच्छी": "अच्छी",
    "ख़राब": "खराब",
    "ख़ुश": "खुश",
    "बहोत": "बहुत",
    "बोहोत": "बहुत",
    "ज़्यादा": "ज्यादा",
    "ज़ीरो": "जीरो",
    "फ़ोन": "फोन",
    "बिल्क़ुल": "बिल्कुल",
    "पसन्द": "पसंद",
    "अफ़सोस": "अफसोस",
    "बढ़िया": "बढ़िया",
    "बढिया": "बढ़िया",
    "चार्ज़र": "चार्जर",
    "फ़िल्म": "फिल्म",
    "यह": "यह",  # Preserve pronoun context when useful
    "बदसूरत": "बदसूरत",
    "बदसुरत": "बदसूरत",
    "बेवकूफ़": "बेवकूफ",
    "बेवकूफ": "बेवकूफ",
    "मूर्ख़": "मूर्ख",
    "बदतमीज़": "बदतमीज",
    "बदतमीज": "बदतमीज",
    "ज़बरदस्त": "जबरदस्त",
    "ग़लत": "गलत",
    "अक्ल": "अक्ल",
    "ख़ूबसूरत": "खूबसूरत",
    "खूबसूरत": "खूबसूरत",
    "इंसान": "इंसान",
    "इन्सान": "इंसान",
    "दोगला": "दोगले",
    "दोगली": "दोगले",
    "दोगले": "दोगले",
    "धोखेबाज़": "धोखेबाज",
    "बेशर्म": "बेशर्म",
    "मतलबी": "मतलबी",
    "घिनौना": "घिनौना",
    "सर्विस": "सर्विस",
}

# Distinctive Roman Hindi / Hinglish markers (avoiding ambiguous English words)
HINGLISH_MARKERS = {
    "hai", "hain", "tha", "thi", "nahi", "nahin", "nhi", "bahut", "bohot", "bht",
    "bhut", "ye", "yeh", "wo", "woh", "mera", "meri", "mere", "mujhe", "hum",
    "aap", "tum", "tera", "teri", "uska", "uski", "kya", "kaise", "kaisa", "kaisi",
    "achha", "acha", "accha", "achhi", "achi", "achhe", "acche", "kharab", "kharaab",
    "bekar", "bekaar", "badhiya", "badiya", "mast", "shandaar", "shandar", "kamaal",
    "kamal", "zabardast", "ghatiya", "ghatia", "bakwaas", "bakwas", "faltu", "faaltu",
    "pasand", "nafrat", "pyaar", "pyar", "bilkul", "kabhi", "mat", "yaar", "bhai",
    "dost", "samajh", "gaya", "gayi", "gaye", "raha", "rahi", "rahe", "kar", "karna",
    "karo", "kiya", "kiye", "wala", "wali", "wale", "mein", "bhi", "pehle", "abhi",
    "phir", "fir", "lekin", "magar", "kyunki", "kyun", "aur", "paisa", "paise",
    "khana", "jagah", "cheez", "chiz", "samaan", "lagta", "laga", "lagi", "lage",
    "hota", "hoti", "hote", "hoga", "hogi", "honge", "ekdam", "ekdum", "kafi",
    "kaafi", "jyada", "zyada", "thoda", "thodi", "thora", "theek", "thik", "sahi",
    "bura", "buri", "bure", "ganda", "gandi", "behtar", "sabse", "koi", "kuch",
    "din", "aaj", "kal", "kaam", "baat", "zyaada", "waise", "matlab", "barbaad",
    "barbad", "vasool", "wasool", "anubhav", "mahnga", "mehnga", "sasta", "chalta",
    "chala", "chal", "ruk", "toot", "tuta", "toota", "khush", "dukhi", "pareshaan",
    "pareshan", "gussa", "maza", "mazaa", "maje", "fayda", "nuksaan", "nuksan",
    "bilkl", "dikh", "dikhne", "waqt", "samay", "der", "jaldi", "dhokha", "bekaar",
    "asli", "nakli", "pakka", "sach", "jhoot", "sirf", "itna", "utna", "jaise",
    "liye", "saath", "bina", "andar", "bahar", "uppar", "neeche", "paas", "door",
    "baje", "subah", "shaam", "raat", "dopahar", "chaar", "teen", "paanch",
    "chhah", "saat", "aath", "nau", "das", "hafta", "hafte", "mahina", "mahine",
    "saal", "ghar", "dukaan", "paani", "pani", "dawai", "chai", "khane", "khelne",
    "dekh", "sun", "padh", "bol", "bhej", "mila", "mili", "mile", "hua", "hui",
    "hue", "rakha", "rakhi", "baad", "pehle", "wale", "kachra", "dhoka", "bekaar",
    "badsurat", "badsoorat", "bewakoof", "bewkuf", "bewkoof", "badtameez",
    "badtamiz", "ghamandi", "jhoota", "aalasi", "murkh", "ullu", "pagal",
    "insaan", "insan", "khoobsurat", "khubsurat", "sundar", "pyaara", "pyaare",
    "dimaag", "akalmand", "tamiz", "tameez", "baat", "lag", "rahe", "tumhara",
    "tumhari", "tumhare", "tera", "teri", "tere", "tu", "tum", "ho", "aapka",
    "aapki", "aapke", "dogale", "dogla", "dogle", "dogala", "soch", "bharosa",
    "bharosha", "dhokhebaaz", "dhokebaaz", "besharam", "nalayak", "nikamma",
    "matlabi", "lalchi", "swarthi", "ghinauna", "kamina", "bartaav", "bartav",
    "karna", "sakte", "sakta", "sakti", "raha", "nahin", "kuchh", "waqt",
}

# Distinctive Devanagari + English filler stopwords (negations strictly KEPT!)
MULTILINGUAL_STOPWORDS = [
    # English filler only (keeps: not, no, never, nothing, you, your, very, too, but, etc.)
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "it", "its", "this", "that", "these", "those", "i", "me", "my", "we", "our",
    "he", "him", "his", "she", "her", "they", "them", "their",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "about", "into", "over", "after", "before",
    "then", "there", "here", "when", "where", "which", "who", "whom", "also",
    # Hindi filler postpositions (keeps: नहीं, मत, कभी, बिल्कुल, बहुत, तुम, हो, पसंद, अच्छा, खराब, etc.)
    "का", "की", "के", "में", "से", "को", "पर", "ने", "है", "हैं", "था", "थी",
    "थे", "और", "या", "एक", "यह", "वह", "इस", "उस", "जो", "तो", "भी", "ही",
    "हुआ", "हुई", "हुए",
    # Hinglish filler (keeps: nahi, mat, kabhi, bilkul, bahut, tum, ho, pasand, achha, kharab, etc.)
    "ka", "ki", "ke", "mein", "se", "ko", "aur", "hai", "hain", "tha", "thi",
    "ye", "wo", "ek", "hi", "bhi",
]

# Keep words including single-character or Devanagari tokens with vowel marks
MULTILINGUAL_TOKEN_PATTERN = r"(?u)[\w\u0900-\u097F]+"


def _collapse_elongations(token: str) -> str:
    """Collapse excessive repeated Latin characters like 'soooo' -> 'soo'."""
    if DEVANAGARI_RE.search(token):
        return token
    return re.sub(r"([a-z])\1{2,}", r"\1\1", token)


def normalize_hindi_text(text: str) -> str:
    """Normalize common Devanagari spelling variations."""
    # Remove nukta inconsistencies carefully via targeted dictionary
    tokens = text.split()
    normalized = [DEVANAGARI_NORMALIZATIONS.get(tok, tok) for tok in tokens]
    return " ".join(normalized)


def normalize_hinglish_text(text: str) -> str:
    """Normalize common Roman Hindi spelling variants without harming English words."""
    tokens = text.split()
    out: list[str] = []
    for tok in tokens:
        tok = _collapse_elongations(tok)
        out.append(HINGLISH_NORMALIZATIONS.get(tok, tok))
    return " ".join(out)


# High-signal emojis mapped to canonical tokens inside cleaned text only (original text preserved)
EMOJI_TOKENS = {
    "😍": " love amazing ", "🥰": " love happy ", "❤️": " love ", "❤": " love ",
    "😊": " happy good ", "😁": " happy excited ", "😄": " happy great ",
    "😃": " happy great ", "🤩": " excited amazing ", "🎉": " excited celebrate ",
    "🥳": " excited celebrate ", "🔥": " amazing fire ", "👍": " good great ",
    "💯": " excellent perfect ", "👏": " great amazing ", "✨": " wonderful ",
    "😡": " angry hate ", "🤬": " angry furious ", "😠": " angry ",
    "😤": " angry frustrated ", "👿": " angry hate ", "👎": " bad terrible ",
    "😭": " sad crying ", "😢": " sad ", "😔": " sad disappointed ",
    "😞": " sad disappointed ", "💔": " sad heartbroken ", "😟": " fear worried ",
    "😱": " fear shocked ", "😨": " fear scared ", "😰": " fear anxious ",
    "😳": " surprise shocked ", "😲": " surprise shocked ", "😮": " surprise wow ",
    "🤯": " surprise amazed ", "🤢": " disgust gross ", "🤮": " disgust disgusting ",
    "🙄": " annoyed sarcastic ", "😐": " neutral ", "😑": " neutral annoyed ",
}


def _expand_emojis(text: str) -> str:
    for emoji, token in EMOJI_TOKENS.items():
        if emoji in text:
            text = text.replace(emoji, token)
    return text


def clean_text(text: str) -> str:
    """Clean and normalize English, Hindi (Devanagari), and Hinglish text.

    Preserves Devanagari characters/matras and all negation cues.
    """
    if not isinstance(text, str):
        return ""

    # Unicode NFC keeps Devanagari characters in canonical composed form
    text = unicodedata.normalize("NFC", text)
    text = text.lower()

    # Expand meaningful emojis into tokens before punctuation stripping
    text = _expand_emojis(text)

    # Remove URLs and @mentions
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)

    # Expand common English contractions before stripping apostrophes
    for pattern, replacement in ENGLISH_CONTRACTIONS:
        text = re.sub(pattern, replacement, text)

    # Replace Hindi danda punctuation (। and ॥) with spaces before filtering
    text = re.sub(r"[\u0964\u0965]", " ", text)

    # Keep ASCII letters, digits, Devanagari block (\u0900-\u097F), and spaces.
    # Replaces punctuation, emojis, etc. with spaces.
    text = re.sub(r"[^a-z0-9\u0900-\u097F\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    # Apply Hinglish & Hindi normalizations (safe for mixed-language text too)
    text = normalize_hinglish_text(text)
    text = normalize_hindi_text(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Unsupported non-Latin / non-Devanagari scripts (Unicode ranges)
UNSUPPORTED_SCRIPTS: tuple[tuple[str, str], ...] = (
    ("Arabic / Urdu", r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]"),
    ("Bengali", r"[\u0980-\u09FF]"),
    ("Gurmukhi (Punjabi)", r"[\u0A00-\u0A7F]"),
    ("Gujarati", r"[\u0A80-\u0AFF]"),
    ("Odia", r"[\u0B00-\u0B7F]"),
    ("Tamil", r"[\u0B80-\u0BFF]"),
    ("Telugu", r"[\u0C00-\u0C7F]"),
    ("Kannada", r"[\u0C80-\u0CFF]"),
    ("Malayalam", r"[\u0D00-\u0D7F]"),
    ("Thai", r"[\u0E00-\u0E7F]"),
    ("Cyrillic", r"[\u0400-\u04FF]"),
    ("Greek", r"[\u0370-\u03FF]"),
    ("Hebrew", r"[\u0590-\u05FF]"),
    ("Chinese / Japanese (CJK)", r"[\u4E00-\u9FFF\u3040-\u30FF]"),
    ("Korean (Hangul)", r"[\uAC00-\uD7AF]"),
)
_UNSUPPORTED_SCRIPT_RES = [(name, re.compile(pat)) for name, pat in UNSUPPORTED_SCRIPTS]
ACCENTED_LATIN_RE = re.compile(r"[àáâãäåçèéêëìíîïñòóôõöùúûüýÿßœæčćđšžłńśźż]", re.IGNORECASE)
NON_EN_LATIN_MARKERS = {
    "el", "la", "los", "las", "una", "pero", "muy", "está", "están", "gracias", "bueno", "malo",
    "le", "les", "des", "une", "est", "sont", "mais", "très", "merci", "bonjour", "pas", "avec",
    "der", "die", "das", "und", "ist", "nicht", "sehr", "danke", "aber", "gut", "schlecht",
    "não", "muito", "obrigado", "muito", "bom", "ruim", "você", "está", "com",
    "non", "sono", "molto", "grazie", "ciao", "buono", "cattivo", "con", "perché",
}


def detect_language(text: str, language_hint: str = "auto") -> dict[str, object]:
    """Detect whether input is English, Hindi (Devanagari), Hinglish, or unsupported.

    Returns a dict with:
    - language: 'english' | 'hindi' | 'hinglish'
    - language_label: human-readable label
    - language_mode: 'auto' | explicit override
    - is_mixed: True if both Devanagari and Latin scripts are present
    - language_supported: False if dominant script/language is outside EN/HI/HING
    - detected_script: 'latin' | 'devanagari' | 'mixed' | 'unsupported'
    - language_confidence: estimated routing confidence (0.0-1.0)
    - language_warning: explanatory message when unsupported, else None
    """
    raw = text or ""
    hint = (language_hint or "auto").strip().lower()
    if hint not in SUPPORTED_LANGUAGES:
        hint = "auto"

    dev_chars = len(DEVANAGARI_RE.findall(raw))
    latin_chars = len(LATIN_LETTER_RE.findall(raw))
    is_mixed = dev_chars > 0 and latin_chars > 0

    unsupported_hits: list[tuple[str, int]] = []
    for name, regex in _UNSUPPORTED_SCRIPT_RES:
        cnt = len(regex.findall(raw))
        if cnt > 0:
            unsupported_hits.append((name, cnt))
    unsupported_total = sum(cnt for _, cnt in unsupported_hits)
    supported_alpha = dev_chars + latin_chars
    total_alpha = supported_alpha + unsupported_total

    language_supported = True
    language_warning: str | None = None
    detected_script = "mixed" if is_mixed else ("devanagari" if dev_chars > 0 else "latin")
    language_confidence = 0.85

    if unsupported_total > 0 and unsupported_total >= max(2, supported_alpha * 0.5):
        dom_script = max(unsupported_hits, key=lambda kv: kv[1])[0]
        language_supported = False
        detected_script = "unsupported"
        language_confidence = round(unsupported_total / max(1, total_alpha), 2)
        language_warning = (
            f"Detected {dom_script} script, which is outside the trained English, Hindi (Devanagari), "
            "and Hinglish pipeline. Results may be unreliable."
        )

    if hint != "auto":
        return {
            "language": hint,
            "language_label": LANGUAGE_LABELS[hint],
            "language_mode": hint,
            "is_mixed": is_mixed,
            "language_supported": language_supported,
            "detected_script": detected_script,
            "language_confidence": 1.0 if language_supported else language_confidence,
            "language_warning": language_warning,
        }

    if dev_chars > 0 and dev_chars >= max(1, latin_chars * 0.2):
        lang = "hindi"
        if language_supported:
            language_confidence = round(min(0.99, 0.72 + (dev_chars / max(1, dev_chars + latin_chars)) * 0.27), 2)
    else:
        cleaned = clean_text(raw)
        tokens = [t for t in cleaned.split() if LATIN_LETTER_RE.search(t)]
        if not tokens:
            lang = "hindi" if dev_chars > 0 else "english"
            if language_supported:
                language_confidence = 0.5
        else:
            marker_hits = sum(1 for t in tokens if t in HINGLISH_MARKERS)
            strong_cues = {
                "nahi", "bahut", "achha", "achhi", "achhe", "kharab", "bekar",
                "badhiya", "mast", "shandaar", "kamaal", "zabardast", "ghatiya",
                "bakwaas", "faltu", "pasand", "nafrat", "mujhe", "mera", "meri",
                "hai", "hain", "yaar", "bhai", "bilkul", "kabhi", "anubhav",
                "barbaad", "wasool", "khush", "dukhi", "pareshaan",
                "badsurat", "bewakoof", "badtameez", "ghamandi", "jhoota",
                "aalasi", "khoobsurat", "tumhara", "tumhari", "tumhare", "tum",
                "insaan", "dimaag", "akalmand", "kachra", "murkh", "ullu",
                "dogale", "dhokhebaaz", "besharam", "nalayak", "nikamma",
                "matlabi", "lalchi", "bharosa", "ghinauna", "soch", "aapka",
            }
            has_strong_cue = any(t in strong_cues for t in tokens)
            ratio = marker_hits / len(tokens)
            if marker_hits >= 2 or has_strong_cue or ratio >= 0.34:
                lang = "hinglish"
                if language_supported:
                    language_confidence = round(min(0.98, 0.65 + ratio * 0.33 + (0.1 if has_strong_cue else 0.0)), 2)
            else:
                lang = "english"
                # Check for high-signal non-English Latin languages (e.g. ES/FR/DE/PT/IT)
                raw_words = re.findall(r"[a-zA-Zàáâãäåçèéêëìíîïñòóôõöùúûüýÿßœæ]+", raw.lower())
                accent_hits = len(ACCENTED_LATIN_RE.findall(raw))
                foreign_hits = sum(1 for w in raw_words if w in NON_EN_LATIN_MARKERS)
                if language_supported and len(raw_words) >= 3 and (foreign_hits >= 2 or (accent_hits >= 2 and foreign_hits >= 1)):
                    if foreign_hits / max(1, len(raw_words)) >= 0.25 or accent_hits / max(1, latin_chars) >= 0.06:
                        language_supported = False
                        language_confidence = round(min(0.95, 0.55 + (foreign_hits / max(1, len(raw_words))) * 0.4), 2)
                        language_warning = (
                            "Text appears to use an unsupported Latin-script language (not English or Hinglish). "
                            "Model predictions are trained only for English, Hindi, and Hinglish."
                        )
                elif language_supported:
                    language_confidence = round(min(0.97, 0.72 + (1 - ratio) * 0.22), 2)

    return {
        "language": lang,
        "language_label": LANGUAGE_LABELS[lang],
        "language_mode": "auto",
        "is_mixed": is_mixed,
        "language_supported": language_supported,
        "detected_script": detected_script,
        "language_confidence": language_confidence,
        "language_warning": language_warning,
    }
