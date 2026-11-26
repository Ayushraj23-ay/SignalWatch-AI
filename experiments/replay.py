"""Chronological (causal) replay - guide 11.3 / 16.1.

At the end of each day d the system may only use messages with day <= d.

Semantic grouping during replay
1. Fit clusters on the HISTORY period only (days < history_end).
2. Each later message is assigned to the most similar existing centroid if
   cosine similarity >= ``assign_sim``; centroids are updated as running means.
3. Unassigned messages wait in a rolling buffer (last ``buffer_days`` days).
   At the end of every day the buffer is clustered; dense groups become NEW
   clusters with ``born_day = d`` (new-topic discovery, guide 10.3).
4. A detector may evaluate cluster c on day d only if born_day[c] <= d, and
   only with counts from days < d as history. Counts of days before a cluster
   was born (its buffered members) were known by day d, so using them is not
   leakage.
"""
from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from app.services.clustering import NOISE, ClusteringConfig, cluster_embeddings  # noqa: E402
from app.services.detection import DetectorConfig, score  # noqa: E402


@dataclass
class ReplayState:
    labels: np.ndarray  # final cluster per message (NOISE if never grouped)
    born_day: dict[int, int]
    counts: np.ndarray  # [n_clusters, n_days]
    n_days: int


def causal_cluster_replay(
    vecs: np.ndarray,
    days: np.ndarray,
    texts: list[str],
    history_end: int,
    n_days: int,
    base_cfg: ClusteringConfig,
    assign_sim: float = 0.5,
    buffer_days: int = 7,
    new_cfg: ClusteringConfig | None = None,
) -> ReplayState:
    ids = np.arange(len(texts)).astype(str)
    labels = np.full(len(texts), NOISE)
    hist = np.where(days < history_end)[0]
    init = cluster_embeddings(vecs[hist], ids[hist], [texts[i] for i in hist], base_cfg)
    labels[hist] = init.labels
    centroids = [c.centroid.copy() for c in init.clusters]
    sizes = [c.size for c in init.clusters]
    born = {c.cluster_id: 0 for c in init.clusters}
    buffer = [int(i) for i in hist[init.labels == NOISE]]
    new_cfg = new_cfg or ClusteringConfig(method="threshold", min_cluster_size=5, distance_threshold=0.5)

    for d in range(history_end, n_days):
        today = np.where(days == d)[0]
        if len(today) and centroids:
            sims = vecs[today] @ np.stack(centroids).T
            best, best_sim = sims.argmax(1), sims.max(1)
            for i, c, s in zip(today, best, best_sim):
                if s >= assign_sim:
                    labels[i] = c
                    sizes[c] += 1
                    centroids[c] += (vecs[i] - centroids[c]) / sizes[c]  # running mean
                else:
                    buffer.append(int(i))
        else:
            buffer.extend(int(i) for i in today)
        # End of day d: discover new topics among recent unassigned messages.
        buffer = [i for i in buffer if days[i] > d - buffer_days and labels[i] == NOISE]
        if len(buffer) >= new_cfg.min_cluster_size:
            b = np.array(buffer)
            res = cluster_embeddings(vecs[b], ids[b], [texts[i] for i in b], new_cfg)
            for c in res.clusters:
                new_id = len(centroids)
                members = b[res.labels == c.cluster_id]
                labels[members] = new_id
                centroids.append(c.centroid.copy())
                sizes.append(len(members))
                born[new_id] = d
            buffer = [i for i in buffer if labels[i] == NOISE]

    k = len(centroids)
    counts = np.zeros((k, n_days), dtype=int)
    for lab, d in zip(labels, days):
        if lab != NOISE:
            counts[lab, d] += 1
    return ReplayState(labels, born, counts, n_days)


def static_groups_state(groups: np.ndarray, days: np.ndarray, n_days: int) -> ReplayState:
    """Fixed groups (keyword baseline): every group exists from day 0."""
    k = int(groups.max()) + 1
    counts = np.zeros((k, n_days), dtype=int)
    np.add.at(counts, (groups, days), 1)
    return ReplayState(groups, {g: 0 for g in range(k)}, counts, n_days)


@dataclass
class ReplayAlert:
    cluster: int
    day: int
    observed: int
    baseline: float
    threshold: float


def replay_detect(state: ReplayState, cfg: DetectorConfig, start_day: int, end_day: int) -> list[ReplayAlert]:
    """Alert episodes fired on days in [start_day, end_day). History is strictly prior."""
    alerts = []
    for c in range(state.counts.shape[0]):
        series = state.counts[c]
        run, in_episode = 0, False
        for d in range(max(state.born_day[c], 1), end_day):
            s = score(series[:d], series[d], cfg)
            run = run + 1 if s.flagged else 0
            if not s.flagged:
                in_episode = False
            elif not in_episode and run >= cfg.persistence:
                in_episode = True
                if d >= start_day:
                    alerts.append(ReplayAlert(c, d, int(series[d]), s.baseline, s.threshold))
    return sorted(alerts, key=lambda a: (a.day, a.cluster))


def evaluate_alerts(
    alerts: list[ReplayAlert],
    state: ReplayState,
    days: np.ndarray,
    incident_ids: np.ndarray,
    incidents: list[dict],
    start_day: int,
    end_day: int,
    purity: float = 0.5,
    grace_days: int = 2,
) -> dict:
    """An alert is a TRUE positive for incident I if it fires within
    [onset, end + grace] AND messages of I explain >= ``purity`` of the alert's
    excess volume (observed - baseline; whole count for the fixed threshold,
    which has no baseline). The alert must be *about* the incident, not merely
    coincident with it."""
    in_split = [i for i in incidents if start_day <= i["onset_day"] < end_day]
    first_hit: dict[str, int] = {}
    tp = fp = 0
    fps, tps = [], []
    for a in alerts:
        mask = (state.labels == a.cluster) & (days == a.day)
        comp = Counter(incident_ids[mask])
        hit = None
        for inc in in_split:
            excess = a.observed - a.baseline if np.isfinite(a.baseline) else a.observed
            share = comp.get(inc["incident_id"], 0) / max(excess, 1)
            if inc["onset_day"] <= a.day <= inc["end_day"] + grace_days and share >= purity:
                hit = inc
                break
        if hit:
            tp += 1
            tps.append((a, hit["incident_id"]))
            first_hit.setdefault(hit["incident_id"], a.day)
        else:
            fp += 1
            fps.append(a)
    n_days = end_day - start_day
    delays = [first_hit[i["incident_id"]] - i["onset_day"] for i in in_split if i["incident_id"] in first_hit]
    precision = tp / len(alerts) if alerts else 0.0
    recall = len(first_hit) / len(in_split) if in_split else 0.0
    return {
        "n_alerts": len(alerts),
        "true_alerts": tp,
        "false_alerts": fp,
        "precision": round(precision, 3),
        "incident_recall": round(recall, 3),
        "f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0,
        "false_alerts_per_day": round(fp / n_days, 3),
        "median_delay_days": float(np.median(delays)) if delays else None,
        "delays_days": {i: first_hit[i] - next(x["onset_day"] for x in in_split if x["incident_id"] == i) for i in first_hit},
        "detected": sorted(first_hit),
        "missed": sorted(i["incident_id"] for i in in_split if i["incident_id"] not in first_hit),
        "_fp_alerts": fps,
        "_tp_alerts": tps,
    }
