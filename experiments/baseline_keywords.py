"""Keyword-rule baseline (guide 10.1 / 16.1 step 35).

Each message goes to the FIRST product-area group whose keywords it contains,
else to "other". The dictionary is a generic product-area list of the kind a
support team would write; it is transparent and fast but misses paraphrases.
Caveat: it was written by the same author as the synthetic generator, which
may favour it slightly (documented in docs/evaluation.md).
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np

KEYWORD_GROUPS: dict[str, list[str]] = {
    "payment": ["payment", "paid", "debit", "charged", "transaction", "upi", "billed", "deducted"],
    "refund": ["refund", "money back", "return"],
    "delivery": ["deliver", "courier", "shipping", "shipped", "transit", "package", "parcel", "arrive", "shipment"],
    "login": ["login", "log in", "sign in", "password", "otp", "logged", "verification code"],
    "crash": ["crash", "force close", "won't open", "closes", "shuts down"],
    "performance": ["slow", "lag", "freez", "hang", "load"],
    "search": ["search", "filter"],
    "notification": ["notification"],
    "quality": ["quality", "damaged", "fake", "scratched", "size", "stopped working"],
    "support": ["support", "customer care", "agent", "complaint", "ticket", "customer service"],
    "cart": ["cart", "checkout", "bag"],
    "offers": ["coupon", "promo", "discount", "offer", "voucher"],
    "account": ["account", "address", "profile", "phone number"],
    "praise": ["great", "love", "excellent", "best", "happy", "recommended", "good"],
}
GROUP_NAMES = list(KEYWORD_GROUPS) + ["other"]
_PATTERNS = [(i, re.compile("|".join(re.escape(k) for k in kws))) for i, kws in enumerate(KEYWORD_GROUPS.values())]


def keyword_groups(texts: Sequence[str]) -> np.ndarray:
    """Return a group index per text (len(KEYWORD_GROUPS) == "other")."""
    out = np.full(len(texts), len(KEYWORD_GROUPS))
    for j, t in enumerate(texts):
        low = t.lower()
        for i, pat in _PATTERNS:
            if pat.search(low):
                out[j] = i
                break
    return out
