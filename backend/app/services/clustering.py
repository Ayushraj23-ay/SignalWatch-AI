"""Semantic grouping (guide section 10).

``cluster_embeddings`` accepts L2-normalised vectors + config and returns
run-specific assignments, cluster summaries and noise ids. It knows nothing
about files, HTTP or UI. Cluster ids are only meaningful inside one run; use
``match_clusters`` to relate clusters across runs.

Methods
* ``hdbscan``   - density-based (scikit-learn's HDBSCAN); can label noise (-1).
* ``threshold`` - simple baseline: average-linkage agglomerative clustering
                  with a cosine distance cut-off; tiny groups become noise.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np

NOISE = -1
MAX_AGGLOMERATIVE = 20_000


@dataclass
class ClusteringConfig:
    # Default "threshold" won the comparison on our validation data (docs/evaluation.md);
    # HDBSCAN over-split template-like topics. Both stay selectable.
    method: str = "threshold"  # "threshold" | "hdbscan"
    min_cluster_size: int = 15
    min_samples: int | None = 5
    pca_components: int | None = 32  # reduce dimension before density clustering; None disables
    distance_threshold: float = 0.6  # cosine distance cut for "threshold"
    n_representatives: int = 5
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClusterSummary:
    cluster_id: int
    size: int
    label: str
    keywords: list[str]
    representative_ids: list[str]
    centroid: np.ndarray = field(repr=False)


@dataclass
class ClusteringResult:
    labels: np.ndarray  # per message: cluster id or NOISE
    clusters: list[ClusterSummary]
    noise_ids: list[str]
    config: dict


def _reduce(x: np.ndarray, cfg: ClusteringConfig) -> np.ndarray:
    if not cfg.pca_components or x.shape[1] <= cfg.pca_components or x.shape[0] <= cfg.pca_components:
        return x
    from sklearn.decomposition import PCA

    z = PCA(n_components=cfg.pca_components, random_state=cfg.seed).fit_transform(x)
    z /= np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-12)
    return z


def _fit_labels(x: np.ndarray, cfg: ClusteringConfig) -> np.ndarray:
    n = x.shape[0]
    if n < max(2, cfg.min_cluster_size):
        return np.full(n, NOISE)
    if cfg.method == "hdbscan":
        from sklearn.cluster import HDBSCAN

        z = _reduce(x, cfg)
        return HDBSCAN(min_cluster_size=cfg.min_cluster_size, min_samples=cfg.min_samples, copy=True).fit_predict(z)
    if cfg.method == "threshold":
        from sklearn.cluster import AgglomerativeClustering

        if n > MAX_AGGLOMERATIVE:  # O(n^2) memory
            raise ValueError(f"'threshold' clustering supports up to {MAX_AGGLOMERATIVE} messages; use 'hdbscan'.")

        labels = AgglomerativeClustering(
            n_clusters=None, metric="cosine", linkage="average", distance_threshold=cfg.distance_threshold
        ).fit_predict(x)
        # Keep only groups large enough; everything else is explicit noise.
        ids, counts = np.unique(labels, return_counts=True)
        keep = {i for i, c in zip(ids, counts) if c >= cfg.min_cluster_size}
        remap = {old: new for new, old in enumerate(sorted(keep))}
        return np.array([remap.get(l, NOISE) for l in labels])
    raise ValueError(f"Unknown clustering method: {cfg.method}")


def cluster_keywords(texts: Sequence[str], labels: np.ndarray, top_k: int = 5) -> dict[int, list[str]]:
    """Class-based TF-IDF: terms frequent in a cluster but rare in others."""
    from sklearn.feature_extraction.text import CountVectorizer

    ids = sorted(set(labels.tolist()) - {NOISE})
    if not ids:
        return {}
    docs = [" ".join(t for t, l in zip(texts, labels) if l == c) for c in ids]
    try:
        cv = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        tf = cv.fit_transform(docs).toarray().astype(float)
    except ValueError:  # vocabulary empty (e.g. only stop words)
        return {c: [] for c in ids}
    tf = tf / tf.sum(axis=1, keepdims=True).clip(min=1)
    idf = np.log(1 + len(ids) / (1 + (tf > 0).sum(axis=0)))
    scores = tf * idf
    vocab = np.array(cv.get_feature_names_out())
    return {c: vocab[np.argsort(-scores[j])[:top_k]].tolist() for j, c in enumerate(ids)}


def cluster_embeddings(
    embeddings: np.ndarray,
    message_ids: Sequence[str],
    texts: Sequence[str],
    config: ClusteringConfig | None = None,
) -> ClusteringResult:
    cfg = config or ClusteringConfig()
    labels = np.asarray(_fit_labels(embeddings, cfg))
    keywords = cluster_keywords(texts, labels)
    ids = np.asarray(message_ids)
    clusters: list[ClusterSummary] = []
    for c in sorted(set(labels.tolist()) - {NOISE}):
        idx = np.where(labels == c)[0]
        centroid = embeddings[idx].mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        # Representatives = members most similar to the centroid (transparent rule).
        order = idx[np.argsort(-(embeddings[idx] @ centroid))]
        kws = keywords.get(c, [])
        clusters.append(
            ClusterSummary(
                cluster_id=int(c),
                size=int(len(idx)),
                label=" / ".join(kws[:3]) if kws else f"cluster {c}",
                keywords=kws,
                representative_ids=ids[order[: cfg.n_representatives]].tolist(),
                centroid=centroid.astype(np.float32),
            )
        )
    return ClusteringResult(
        labels=labels,
        clusters=clusters,
        noise_ids=ids[labels == NOISE].tolist(),
        config=cfg.to_dict(),
    )


def match_clusters(prev: np.ndarray, curr: np.ndarray, min_similarity: float = 0.8) -> dict[int, int]:
    """Match clusters between two runs by centroid cosine similarity.

    Returns {curr_index: prev_index} using the Hungarian algorithm; pairs below
    ``min_similarity`` are treated as new / disappeared clusters.
    """
    if len(prev) == 0 or len(curr) == 0:
        return {}
    from scipy.optimize import linear_sum_assignment

    sim = curr @ prev.T
    rows, cols = linear_sum_assignment(-sim)
    return {int(r): int(c) for r, c in zip(rows, cols) if sim[r, c] >= min_similarity}


def pairwise_scores(true_labels: Sequence, pred_labels: Sequence) -> dict:
    """Pairwise precision/recall/F1 + ARI/NMI. Noise counts as singletons."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from sklearn.metrics.cluster import pair_confusion_matrix

    pred = np.asarray(pred_labels).copy()
    noise = pred == NOISE
    pred[noise] = np.arange(noise.sum()) + pred.max() + 1  # each noise point its own cluster
    (tn, fp), (fn, tp) = pair_confusion_matrix(true_labels, pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "pairwise_precision": round(float(p), 4),
        "pairwise_recall": round(float(r), 4),
        "pairwise_f1": round(float(2 * p * r / (p + r)) if p + r else 0.0, 4),
        "ari": round(float(adjusted_rand_score(true_labels, pred)), 4),
        "nmi": round(float(normalized_mutual_info_score(true_labels, pred)), 4),
        "noise_fraction": round(float(noise.mean()), 4),
    }
