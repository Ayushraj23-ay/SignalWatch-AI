"""TF-IDF lexical baseline (guide 10.1 / 16.3 ablation).

The vectoriser is fitted on the HISTORY period only, so the replay never uses
vocabulary statistics from the future.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from app.services.embeddings import TfidfEmbedder  # noqa: E402


def tfidf_vectors(texts: Sequence[str], fit_mask: np.ndarray, n_components: int = 128) -> np.ndarray:
    emb = TfidfEmbedder(n_components=n_components).fit([t for t, m in zip(texts, fit_mask) if m])
    return emb.encode(list(texts))
