"""Cluster time-series construction (guide section 11.1).

Counts are computed from *event* timestamps in UTC buckets. Empty windows are
filled with zero so detectors see the true sparsity of a cluster.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from app.services.clustering import NOISE

FREQ_ALIASES = {"hour": "h", "hourly": "h", "h": "h", "day": "D", "daily": "D", "d": "D", "week": "W-MON", "weekly": "W-MON"}


def normalize_freq(window: str) -> str:
    try:
        return FREQ_ALIASES[window.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported time window '{window}'. Use hour, day or week.") from exc


def build_time_series(
    timestamps: Sequence, labels: Sequence[int], window: str = "day", include_noise: bool = False
) -> pd.DataFrame:
    """Return a DataFrame: index = bucket start (UTC), columns = cluster ids, values = counts."""
    freq = normalize_freq(window)
    ts = pd.to_datetime(pd.Series(list(timestamps)), utc=True)
    lab = pd.Series(np.asarray(labels))
    if not include_noise:
        keep = lab != NOISE
        ts, lab = ts[keep], lab[keep]
    if ts.empty:
        return pd.DataFrame()
    # Weekly buckets start on Monday; floor via period conversion for "W-MON".
    if freq == "W-MON":
        buckets = ts.dt.tz_convert(None).dt.to_period("W-SUN").dt.start_time.dt.tz_localize("UTC")
    else:
        buckets = ts.dt.floor(freq)
    counts = pd.crosstab(buckets.rename("bucket"), lab.rename("cluster"))  # aligned by index, tz preserved
    full_index = pd.date_range(buckets.min(), buckets.max(), freq="7D" if freq == "W-MON" else freq, tz="UTC")
    counts = counts.reindex(full_index, fill_value=0)
    counts.index.name = "bucket_start"
    counts.columns = [int(c) for c in counts.columns]
    return counts.astype(int)


def bucket_delta(window: str) -> pd.Timedelta:
    return {"h": pd.Timedelta(hours=1), "D": pd.Timedelta(days=1), "W-MON": pd.Timedelta(days=7)}[normalize_freq(window)]
