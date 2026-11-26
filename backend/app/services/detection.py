"""Temporal change detection (guide section 11).

Every detector exposes ``score(history, current)``, where ``history`` contains
ONLY values strictly before the current window. ``detect_series`` walks a
series chronologically and passes ``series[:t]`` - so no detector can see the
future (tested in tests/test_detection.py). The same ``score`` function is
reused by the chronological replay in experiments/.

Detector outputs are *candidate alerts*, not proof of an incident.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

MAD_SCALE = 1.4826  # makes MAD a consistent estimator of std for normal data


@dataclass
class PointScore:
    flagged: bool
    baseline: float
    threshold: float


@dataclass
class DetectorConfig:
    name: str = "robust_mad"  # fixed_threshold | mean_std | robust_mad
    threshold: float = 10.0  # fixed_threshold only
    window: int = 14  # number of prior buckets in the baseline
    k: float = 3.0  # spread multiplier
    min_count: int = 5  # low-volume guard: never alert below this observed count
    min_history: int = 7  # need this many prior buckets before alerting (except fixed)
    min_spread: float = 1.0  # floor on std/MAD so flat baselines don't alert on +1
    seasonal_period: int | None = None  # e.g. 7 for daily data -> compare same weekday
    persistence: int = 1  # consecutive exceedances required before an alert fires

    version: str = "1.0"

    def to_dict(self) -> dict:
        return asdict(self)


def _history_window(history: np.ndarray, cfg: DetectorConfig) -> np.ndarray:
    if cfg.seasonal_period:
        # Same phase of the season, most recent first: t-p, t-2p, ...
        p = cfg.seasonal_period
        h = history[::-1][p - 1 :: p][: cfg.window]
        return h
    return history[-cfg.window :]


def score(history: np.ndarray, current: float, cfg: DetectorConfig) -> PointScore:
    history = np.asarray(history, dtype=float)
    if cfg.name == "fixed_threshold":
        return PointScore(current >= cfg.threshold, float("nan"), cfg.threshold)
    h = _history_window(history, cfg)
    if len(h) < cfg.min_history:
        return PointScore(False, float(h.mean()) if len(h) else float("nan"), float("nan"))
    if cfg.name == "mean_std":
        base, spread = float(h.mean()), float(h.std(ddof=1)) if len(h) > 1 else 0.0
    elif cfg.name == "robust_mad":
        base = float(np.median(h))
        spread = MAD_SCALE * float(np.median(np.abs(h - base)))
    else:
        raise ValueError(f"Unknown detector: {cfg.name}")
    thr = base + cfg.k * max(spread, cfg.min_spread)
    return PointScore(bool(current > thr and current >= cfg.min_count), base, thr)


@dataclass
class CandidateAlert:
    cluster_id: int
    window_start: pd.Timestamp  # first bucket of the episode (when the alert fired)
    window_end: pd.Timestamp  # end of the last exceeding bucket (exclusive)
    observed: int  # count in the bucket that fired the alert
    baseline: float
    threshold: float
    peak: int
    detector: dict[str, Any]
    baseline_period: tuple[str, str] | None


def detect_series(series: pd.Series, cfg: DetectorConfig, delta: pd.Timedelta, cluster_id: int = 0) -> list[CandidateAlert]:
    """Detect alert *episodes* in one count series (index = bucket starts).

    An episode starts when ``persistence`` consecutive buckets exceed the
    threshold and continues while buckets keep exceeding it.
    """
    values = series.to_numpy(dtype=float)
    idx = series.index
    alerts: list[CandidateAlert] = []
    run = 0
    current: CandidateAlert | None = None
    for t in range(len(values)):
        s = score(values[:t], values[t], cfg)  # strictly prior history
        run = run + 1 if s.flagged else 0
        if s.flagged and current is not None:
            current.window_end = idx[t] + delta
            current.peak = max(current.peak, int(values[t]))
        elif run >= cfg.persistence and current is None:
            lo = max(0, t - cfg.window)
            current = CandidateAlert(
                cluster_id=int(cluster_id),
                window_start=idx[t],
                window_end=idx[t] + delta,
                observed=int(values[t]),
                baseline=round(s.baseline, 3) if not np.isnan(s.baseline) else float("nan"),
                threshold=round(s.threshold, 3),
                peak=int(values[t]),
                detector=cfg.to_dict(),
                baseline_period=(idx[lo].isoformat(), idx[t].isoformat()) if t > 0 and cfg.name != "fixed_threshold" else None,
            )
            alerts.append(current)
        if not s.flagged:
            current = None
    return alerts


def detect_all(counts: pd.DataFrame, cfg: DetectorConfig, delta: pd.Timedelta) -> list[CandidateAlert]:
    out: list[CandidateAlert] = []
    for c in counts.columns:
        out.extend(detect_series(counts[c], cfg, delta, cluster_id=c))
    return sorted(out, key=lambda a: (a.window_start, a.cluster_id))
