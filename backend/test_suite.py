"""Automated regression test suite for English, Hindi, and Hinglish sentiment analysis.

Supports running against:
- Flask's in-process test client (default): `python test_suite.py`
- A live running Flask server:             `python test_suite.py --live http://127.0.0.1:5000`
"""

from __future__ import annotations

import json
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")

# (sentence, manual_language, expected_sentiment, expected_offensive_or_None)
REGRESSION_CASES = [
    ("तुम बेवकूफ हो।", "hindi", "negative", "offensive"),
    ("तुम किसी काम के नहीं हो।", "hindi", "negative", "offensive"),
    ("तुम दोगले हो।", "hindi", "negative", "offensive"),
    ("तुम बदसूरत हो।", "hindi", "negative", "offensive"),
    ("तुम बहुत घटिया हो।", "hindi", "negative", "offensive"),
    ("तुम बहुत अच्छे हो।", "hindi", "positive", "non-offensive"),
    ("आप बहुत सुंदर हैं।", "hindi", "positive", "non-offensive"),
    ("आज सोमवार है।", "hindi", "neutral", "non-offensive"),
    ("Tum bewakoof ho.", "hinglish", "negative", "offensive"),
    ("Tum kisi kaam ke nahi ho.", "hinglish", "negative", "offensive"),
    ("Tum dogale ho.", "hinglish", "negative", "offensive"),
    ("You are useless.", "english", "negative", "offensive"),
    ("You are a wonderful person.", "english", "positive", "non-offensive"),
    ("The meeting is tomorrow.", "english", "neutral", "non-offensive"),
]

CONTEXT_CASES = [
    ("तुम बहुत सुंदर हो।", "hindi", "positive", "non-offensive"),
    ("वह एक बदसूरत तस्वीर है।", "hindi", "negative", "non-offensive"),
    ("मुझे यह फिल्म अच्छी नहीं लगी।", "hindi", "negative", "non-offensive"),
    ("मुझे यह फिल्म बहुत अच्छी लगी।", "hindi", "positive", "non-offensive"),
    ("यह फोन दो दिन में खराब हो गया।", "hindi", "negative", "non-offensive"),
    ("Delivery was delayed and the food arrived cold.", "english", "negative", "non-offensive"),
]


def post_predict(text: str, language: str, live_url: str | None):
    if live_url:
        req = urllib.request.Request(
            f"{live_url.rstrip('/')}/api/predict",
            data=json.dumps({"text": text, "language": language}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    import app as flask_app
    client = flask_app.app.test_client()
    resp = client.post("/api/predict", json={"text": text, "language": language})
    return resp.status_code, resp.get_json()


def run_suite(live_url: str | None = None) -> int:
    target = live_url or "Flask test_client"
    print(f"=== Automated Regression Test Suite ({target}) ===")
    total = 0
    passed = 0
    failures: list[str] = []

    for idx, (text, manual_lang, exp_sent, exp_off) in enumerate(REGRESSION_CASES, start=1):
        for mode in ("auto", manual_lang):
            total += 1
            try:
                status, d = post_predict(text, mode, live_url)
            except Exception as exc:
                msg = f"#{idx} [{mode}] ERROR: {exc}"
                failures.append(msg)
                print(f"  [FAIL] {msg}")
                continue

            if status != 200:
                msg = f"#{idx} [{mode}] HTTP {status}: {d}"
                failures.append(msg)
                print(f"  [FAIL] {msg}")
                continue

            pred_s = d["sentiment"]
            det_l = d["language"]
            conf = d["confidence"]
            pred_o = d.get("offensive_status", "non-offensive")
            ok = (pred_s == exp_sent) and (det_l == manual_lang)
            if exp_off is not None and "offensive_status" in d:
                ok = ok and (pred_o == exp_off)

            if ok:
                passed += 1
                tag = "PASS"
            else:
                tag = "FAIL"
                failures.append(
                    f"#{idx} [{mode}] exp=({manual_lang}, {exp_sent}, {exp_off}) "
                    f"got=({det_l}, {pred_s}, {pred_o}) | {text}"
                )
            print(
                f"  [{tag}] #{idx:2d} mode={mode:8s} lang={det_l:8s} "
                f"sent={pred_s:8s}({conf:5.1%}) off={pred_o:13s} | {text}"
            )

    print("\n=== Context-Aware & Non-Offensive Negative Checks ===")
    for idx, (text, manual_lang, exp_sent, exp_off) in enumerate(CONTEXT_CASES, start=1):
        total += 1
        status, d = post_predict(text, "auto", live_url)
        pred_s = d["sentiment"]
        pred_o = d.get("offensive_status", "non-offensive")
        ok = (status == 200) and (pred_s == exp_sent) and (pred_o == exp_off)
        if ok:
            passed += 1
            tag = "PASS"
        else:
            tag = "FAIL"
            failures.append(f"CTX#{idx} exp=({exp_sent}, {exp_off}) got=({pred_s}, {pred_o}) | {text}")
        print(
            f"  [{tag}] CTX#{idx} lang={d['language']:8s} sent={pred_s:8s}({d['confidence']:5.1%}) "
            f"off={pred_o:13s} | {text}"
        )

    print(f"\nResult: {passed}/{total} checks passed.")
    if failures:
        print("Failures:")
        for f in failures:
            print("  -", f)
        return 1
    return 0


if __name__ == "__main__":
    url = None
    if len(sys.argv) >= 3 and sys.argv[1] == "--live":
        url = sys.argv[2]
    raise SystemExit(run_suite(url))
