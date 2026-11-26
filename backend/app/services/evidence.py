"""Evidence bundles for alerts (guide section 12.1).

A bundle holds everything a reviewer needs to verify an alert: the reason,
cluster/run ids, time window, observed vs baseline counts, detector config and
representative messages (with ids, timestamps and sources).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


class MissingEvidenceError(ValueError):
    pass


def build_evidence_bundle(
    alert: Any,
    run_id: int | None,
    cluster_label: str,
    members: pd.DataFrame,
    embeddings: np.ndarray | None = None,
    centroid: np.ndarray | None = None,
    k: int = 5,
) -> dict:
    """``members``: DataFrame of the cluster's messages (message_id, cleaned_text,
    timestamp, source) - rows outside the alert window are filtered here.
    ``embeddings`` (aligned with ``members``) + ``centroid`` pick the most
    central messages; otherwise the earliest messages in the window are used.
    """
    ts = pd.to_datetime(members["timestamp"], utc=True)
    in_win = ((ts >= alert.window_start) & (ts < alert.window_end)).to_numpy()
    win = members[in_win]
    if win.empty:
        raise MissingEvidenceError("No messages inside the alert window; refusing to build an unsupported alert.")
    if embeddings is not None and centroid is not None:
        sims = embeddings[in_win] @ centroid
        win = win.iloc[np.argsort(-sims)]
    else:
        win = win.sort_values("timestamp")
    reps = win.head(k)
    baseline = None if alert.baseline is None or (isinstance(alert.baseline, float) and math.isnan(alert.baseline)) else alert.baseline
    det = alert.detector
    if det["name"] == "fixed_threshold":
        reason = f"count {alert.observed} reached the fixed threshold {det['threshold']:g}"
    else:
        reason = (
            f"count {alert.observed} exceeded threshold {alert.threshold:g} "
            f"(baseline {baseline:g} over the previous {det['window']} windows, k={det['k']:g})"
        )
    return {
        "run_id": run_id,
        "cluster_id": int(alert.cluster_id),
        "cluster_label": cluster_label,
        "reason": reason,
        "window_start": pd.Timestamp(alert.window_start).isoformat(),
        "window_end": pd.Timestamp(alert.window_end).isoformat(),
        "observed": int(alert.observed),
        "peak": int(alert.peak),
        "baseline": baseline,
        "threshold": None if math.isnan(alert.threshold) else alert.threshold,
        "baseline_period": list(alert.baseline_period) if alert.baseline_period else None,
        "detector": det,
        "messages_in_window": int(len(win)),
        "representative_messages": [
            {
                "message_id": r.message_id,
                "text": r.cleaned_text,
                "timestamp": pd.Timestamp(r.timestamp).isoformat(),
                "source": r.source,
            }
            for r in reps.itertuples()
        ],
    }
