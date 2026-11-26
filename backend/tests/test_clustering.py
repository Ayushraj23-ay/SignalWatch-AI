import numpy as np

from app.services.clustering import NOISE, ClusteringConfig, cluster_embeddings, match_clusters, pairwise_scores


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.eye(8)[:3]
    x = np.vstack([c + 0.05 * rng.standard_normal((30, 8)) for c in centers] + [np.eye(8)[5:8]])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    texts = ["payment failed"] * 30 + ["app crash"] * 30 + ["late delivery"] * 30 + ["random", "stuff", "here"]
    return x.astype(np.float32), [f"m{i}" for i in range(len(x))], texts


def test_threshold_and_hdbscan_find_groups_and_noise():
    x, ids, texts = blobs()
    for cfg in [ClusteringConfig(method="threshold", min_cluster_size=10, distance_threshold=0.3),
                ClusteringConfig(method="hdbscan", min_cluster_size=10, min_samples=3, pca_components=None)]:
        res = cluster_embeddings(x, ids, texts, cfg)
        assert len(res.clusters) == 3, cfg.method
        assert sorted(c.size for c in res.clusters) == [30, 30, 30]
        assert set(res.noise_ids) == {"m90", "m91", "m92"}
        for c in res.clusters:
            members = {i for i, l in zip(ids, res.labels) if l == c.cluster_id}
            assert set(c.representative_ids) <= members and len(c.representative_ids) == 5
        assert res.config["method"] == cfg.method
    labels = {c.label for c in res.clusters}
    assert any("payment" in l for l in labels)


def test_too_few_points_all_noise():
    x, ids, texts = blobs()
    res = cluster_embeddings(x[:3], ids[:3], texts[:3], ClusteringConfig(min_cluster_size=10))
    assert (res.labels == NOISE).all() and res.clusters == []


def test_match_clusters_across_runs():
    prev = np.eye(4)[:3]
    curr = np.eye(4)[[2, 0, 3]]
    assert match_clusters(prev, curr) == {0: 2, 1: 0}  # curr[2] is a new cluster


def test_pairwise_scores_perfect_and_noise():
    assert pairwise_scores([0, 0, 1, 1], [5, 5, 7, 7])["pairwise_f1"] == 1.0
    s = pairwise_scores([0, 0, 1, 1], [NOISE] * 4)
    assert s["pairwise_recall"] == 0 and s["noise_fraction"] == 1.0
