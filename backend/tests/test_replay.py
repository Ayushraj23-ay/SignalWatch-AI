"""Temporal-correctness tests for the chronological replay (experiments/replay.py)."""
import numpy as np

from app.services.clustering import ClusteringConfig
from app.services.detection import DetectorConfig
from replay import causal_cluster_replay, replay_detect, static_groups_state


def stream(seed=0, n_days=40, new_topic_day=30):
    rng = np.random.default_rng(seed)
    dims = 6
    vecs, days, texts = [], [], []
    for d in range(n_days):
        for _ in range(5):  # steady background topic on axis 0
            vecs.append(np.eye(dims)[0] + 0.05 * rng.standard_normal(dims)); days.append(d); texts.append("slow app")
        if d >= new_topic_day:  # emerging topic on axis 3
            for _ in range(12):
                vecs.append(np.eye(dims)[3] + 0.05 * rng.standard_normal(dims)); days.append(d); texts.append("payment failed")
    v = np.array(vecs, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True), np.array(days), texts


def test_new_topic_discovered_after_onset_and_alerted():
    v, days, texts = stream()
    base = ClusteringConfig(method="threshold", min_cluster_size=10, distance_threshold=0.3)
    st = causal_cluster_replay(v, days, texts, history_end=20, n_days=40, base_cfg=base, assign_sim=0.8,
                               new_cfg=ClusteringConfig(method="threshold", min_cluster_size=5, distance_threshold=0.3))
    new = [c for c, b in st.born_day.items() if b > 0]
    assert len(new) == 1 and st.born_day[new[0]] == 30  # born on the onset day, never earlier
    alerts = replay_detect(st, DetectorConfig(name="robust_mad", min_history=5), 20, 40)
    assert [(a.cluster, a.day) for a in alerts] == [(new[0], 30)]


def test_replay_past_unchanged_by_future_data():
    v, days, texts = stream()
    base = ClusteringConfig(method="threshold", min_cluster_size=10, distance_threshold=0.3)
    full = causal_cluster_replay(v, days, texts, 20, 40, base, assign_sim=0.8)
    cut = days < 32
    part = causal_cluster_replay(v[cut], days[cut], [t for t, c in zip(texts, cut) if c], 20, 40, base, assign_sim=0.8)
    assert np.array_equal(full.labels[cut], part.labels)
    assert np.array_equal(full.counts[:, :32], part.counts[:, :32])


def test_static_groups_counts():
    st = static_groups_state(np.array([0, 1, 1]), np.array([0, 0, 2]), 3)
    assert st.counts.tolist() == [[1, 0, 0], [1, 0, 1]]
