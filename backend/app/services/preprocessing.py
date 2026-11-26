"""Conservative text normalisation.

Design rules (guide section 8): keep the original text untouched, never remove
negation words, error codes, product names or meaningful numbers. We only fix
encoding artefacts, strip control characters, collapse whitespace and redact
obvious personal identifiers (emails / phone numbers) for privacy (section 18).
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

MAX_CLEAN_CHARS = 2000  # embedding models truncate long inputs anyway

_CONTROL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]")
_WS = re.compile(r"\s+")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# 10+ digit phone-like sequences, optionally with +country code / separators.
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s-]{8,}\d(?!\w)")


def redact_pii(text: str) -> str:
    text = _EMAIL.sub("<EMAIL>", text)
    return _PHONE.sub("<PHONE>", text)


def clean_text(text: str) -> str:
    """Return a normalised copy of ``text`` suitable for embedding."""
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL.sub(" ", text)
    text = redact_pii(text)
    text = _WS.sub(" ", text).strip()
    return text[:MAX_CLEAN_CHARS]


def content_hash(cleaned: str) -> str:
    """Stable key for exact-duplicate detection and the embedding cache."""
    return hashlib.sha256(cleaned.casefold().encode("utf-8")).hexdigest()
