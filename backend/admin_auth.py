"""Lightweight Admin Authorization for Feedback Review status changes.

Token resolution order:
1. `FEEDBACK_ADMIN_TOKEN` environment variable (recommended for deployments).
2. Local gitignored secret file `backend/.admin_token` (auto-generated on first run
   with cryptographically secure `secrets.token_urlsafe(24)`).

Verification always uses constant-time `hmac.compare_digest()`.
The token is never returned by any API endpoint.
"""

from __future__ import annotations

import hmac
import os
import re
import secrets
from pathlib import Path
from typing import Any

TOKEN_FILE = Path(__file__).resolve().parent / ".admin_token"
_ADMIN_NAME_RE = re.compile(r"[^a-zA-Z0-9 ._\-@]")


def get_expected_admin_token() -> str:
    env_tok = (os.getenv("FEEDBACK_ADMIN_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    if TOKEN_FILE.exists():
        saved = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if saved:
            return saved
    # Never attempt to write secret files on read-only serverless filesystems (Vercel)
    if os.getenv("VERCEL") or os.getenv("VERCEL_ENV"):
        return ""
    generated = secrets.token_urlsafe(24)
    try:
        TOKEN_FILE.write_text(generated, encoding="utf-8")
        return generated
    except OSError:
        return ""


def verify_admin_token(supplied: str | None) -> bool:
    candidate = (supplied or "").strip()
    if not candidate:
        return False
    expected = get_expected_admin_token()
    if not expected:
        return False
    return hmac.compare_digest(candidate, expected)


def sanitize_admin_name(raw_name: str | None) -> str:
    cleaned = _ADMIN_NAME_RE.sub("", str(raw_name or "")).strip()
    return (cleaned[:48] or "Admin")


def extract_token_from_request(flask_request: Any) -> str:
    header_tok = (flask_request.headers.get("X-Admin-Token") or "").strip()
    if header_tok:
        return header_tok
    auth_hdr = (flask_request.headers.get("Authorization") or "").strip()
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    return ""


def require_admin_request(flask_request: Any, body_admin_name: str | None = None) -> tuple[bool, str, str | None]:
    """Verify request carries a valid admin token. Returns (ok, admin_name, error_msg)."""
    supplied = extract_token_from_request(flask_request)
    if not supplied:
        return False, "", "Admin authorization required. Please sign in as Admin to change review statuses."
    if not verify_admin_token(supplied):
        return False, "", "Invalid admin token. Access denied."
    raw_name = (flask_request.headers.get("X-Admin-Name") or body_admin_name or "Admin").strip()
    return True, sanitize_admin_name(raw_name), None
