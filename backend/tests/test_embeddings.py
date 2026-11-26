import numpy as np
import pytest

from app.services.embeddings import EmbeddingCache, TfidfEmbedder, embed_with_cache


class CountingEmbedder:
    model_id = "fake/model@1"

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += len(texts)
        return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)


def test_cache_reuses_vectors_and_is_keyed_by_model(tmp_path):
    cache, emb = EmbeddingCache(tmp_path), CountingEmbedder()
    v1, m1 = embed_with_cache(emb, ["a", "bb"], ["h1", "h2"], cache)
    v2, m2 = embed_with_cache(emb, ["a", "bb", "ccc"], ["h1", "h2", "h3"], cache)
    assert m1["n_encoded"] == 2 and m2["n_encoded"] == 1 and m2["n_cache_hits"] == 2
    assert np.allclose(v1, v2[:2])
    emb.model_id = "fake/model@2"  # version change must invalidate the cache
    _, m3 = embed_with_cache(emb, ["a"], ["h1"], cache)
    assert m3["n_encoded"] == 1


def test_tfidf_vectors_normalised_and_lexical():
    corpus = ["payment failed at checkout", "payment failed during checkout", "the app is slow today", "delivery is late"]
    v = TfidfEmbedder(n_components=3).fit(corpus).encode(corpus)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert v[0] @ v[1] > v[0] @ v[2]


@pytest.mark.slow
def test_sentence_model_regression():
    """Known paraphrases stay more similar than unrelated messages (guide 17)."""
    pytest.importorskip("sentence_transformers")
    from app.services.embeddings import SentenceTransformerEmbedder

    v = SentenceTransformerEmbedder().encode([
        "payment successful but order not placed", "money debited and no order was created",
        "please add dark mode to the app",
    ])
    assert v[0] @ v[1] > v[0] @ v[2] + 0.2
