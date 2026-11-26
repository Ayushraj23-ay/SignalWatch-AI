"""Text representations (guide section 9).

Two interchangeable embedders share one interface:
* ``TfidfEmbedder``   - lexical baseline (fit on a reference corpus).
* ``SentenceTransformerEmbedder`` - pretrained semantic sentence embeddings.

All vectors are L2-normalised, so cosine similarity == dot product. Cosine
similarity is a geometric score, NOT a probability or calibrated confidence.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

log = logging.getLogger(__name__)

TFIDF_MODEL_ID = "tfidf"


class EmbeddingModelError(RuntimeError):
    """Raised when a model cannot be loaded (e.g. offline, bad name)."""


class Embedder(Protocol):
    model_id: str

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def _l2(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


class TfidfEmbedder:
    """TF-IDF (word 1-2 grams) projected with TruncatedSVD to a dense space.

    SVD (LSA) keeps the representation dense so the same clustering code works
    for both embedders. ``fit`` must be called on reference text only (e.g.
    the training period) to avoid leaking future vocabulary in a replay.
    """

    def __init__(self, n_components: int = 128, seed: int = 42):
        self.n_components = n_components
        self.seed = seed
        self.model_id = f"{TFIDF_MODEL_ID}-svd{n_components}"
        self._vec = None
        self._svd = None

    def fit(self, texts: Sequence[str]) -> "TfidfEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, lowercase=True)
        x = self._vec.fit_transform(texts)
        k = max(1, min(self.n_components, x.shape[1] - 1, x.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(x)
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._vec is None:
            self.fit(texts)
        return _l2(self._svd.transform(self._vec.transform(texts)))


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        try:
            import sentence_transformers

            version = sentence_transformers.__version__
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise EmbeddingModelError("sentence-transformers is not installed.") from exc
        # model_id includes the library version so cache entries are invalidated on upgrades.
        self.model_id = f"{model_name}@st{version}"

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            t0 = time.perf_counter()
            try:
                self._model = SentenceTransformer(self.model_name, device="cpu")
            except Exception as exc:  # network errors, bad names, corrupt cache ...
                raise EmbeddingModelError(f"Could not load model '{self.model_name}': {type(exc).__name__}") from exc
            log.info("loaded %s in %.1fs", self.model_name, time.perf_counter() - t0)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load()
        vecs = model.encode(list(texts), batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True)
        return _l2(np.asarray(vecs))


def get_embedder(model: str) -> Embedder:
    if model.startswith(TFIDF_MODEL_ID):
        return TfidfEmbedder()
    return SentenceTransformerEmbedder(model)


class EmbeddingCache:
    """On-disk cache keyed by (exact model_id, content_hash) - guide 9.2 step 18.

    One ``.npz`` file per model id, so a model/version change never reuses
    stale vectors. TF-IDF vectors depend on the fitted corpus and are never cached.
    """

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir) / "embeddings"

    def _path(self, model_id: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-._" else "_" for c in model_id)
        return self.cache_dir / f"{safe}.npz"

    def load(self, model_id: str) -> dict[str, np.ndarray]:
        p = self._path(model_id)
        if not p.exists():
            return {}
        with np.load(p) as z:
            return dict(zip(z["keys"].tolist(), z["vectors"]))

    def save(self, model_id: str, store: dict[str, np.ndarray]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(store.keys()))
        vecs = np.stack(list(store.values())) if store else np.zeros((0, 1), np.float32)
        np.savez(self._path(model_id), keys=keys, vectors=vecs)


def embed_with_cache(
    embedder: Embedder, texts: Sequence[str], hashes: Sequence[str], cache: EmbeddingCache | None
) -> tuple[np.ndarray, dict]:
    """Encode texts, reusing cached vectors. Returns (vectors, timing metrics)."""
    t0 = time.perf_counter()
    cacheable = cache is not None and not embedder.model_id.startswith(TFIDF_MODEL_ID)
    store = cache.load(embedder.model_id) if cacheable else {}
    todo = [i for i, h in enumerate(hashes) if h not in store]
    if todo:
        new = embedder.encode([texts[i] for i in todo])
        for i, v in zip(todo, new):
            store[hashes[i]] = v
        if cacheable:
            cache.save(embedder.model_id, store)
    vecs = np.stack([store[h] for h in hashes]).astype(np.float32)
    elapsed = time.perf_counter() - t0
    return vecs, {
        "model_id": embedder.model_id,
        "n_texts": len(texts),
        "n_encoded": len(todo),
        "n_cache_hits": len(texts) - len(todo),
        "seconds": round(elapsed, 3),
    }
