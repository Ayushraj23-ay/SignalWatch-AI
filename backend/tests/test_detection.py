import numpy as np
import pandas as pd

from app.services.detection import DetectorConfig, detect_series, score

DAY = pd.Timedelta(days=1)


def series(values):
    return pd.Series(values, index=pd.date_range("2026-01-01", periods=len(values), freq="D", tz="UTC"))


def test_fixed_threshold():
    alerts = detect_series(series([1, 2, 12, 15, 3, 11]), DetectorConfig(name="fixed_threshold", threshold=10), DAY)
    assert [(a.window_start.day, a.observed, a.peak) for a in alerts] == [(3, 12, 15), (6, 11, 11)]
    assert alerts[0].window_end == pd.Timestamp("2026-01-05", tz="UTC")


def test_robust_mad_spike_and_rationale_fields():
    vals = [3, 4, 3, 5, 4, 3, 4, 3, 4, 20]
    a = detect_series(series(vals), DetectorConfig(name="robust_mad", window=7, min_history=5), DAY, cluster_id=7)
    assert len(a) == 1 and a[0].observed == 20 and a[0].cluster_id == 7
    assert a[0].baseline == 4.0 and a[0].threshold < 20 and a[0].detector["version"] == "1.0"
    assert a[0].baseline_period is not None


def test_low_volume_and_flat_baseline_guards():
    # Zero history then 1 -> 3: not meaningful; min_spread + min_count prevent alerts.
    vals = [0] * 10 + [1, 3]
    assert detect_series(series(vals), DetectorConfig(name="robust_mad", min_history=5, min_count=5), DAY) == []


def test_min_history_required():
    assert detect_series(series([0, 0, 50]), DetectorConfig(name="robust_mad", min_history=7), DAY) == []


def test_persistence_requires_consecutive_exceedances():
    vals = [2] * 10 + [15, 2, 15, 16, 2]
    cfg = DetectorConfig(name="robust_mad", min_history=5, persistence=2)
    a = detect_series(series(vals), cfg, DAY)
    assert [x.window_start.day for x in a] == [14]  # fires on the 2nd consecutive exceedance


def test_episode_not_repeated_while_elevated():
    vals = [2] * 10 + [20, 25, 30, 2]
    assert len(detect_series(series(vals), DetectorConfig(name="mean_std", min_history=5, window=5), DAY)) == 1


def test_seasonal_baseline_compares_same_phase():
    # Weekly pattern: every 7th value is high (e.g. weekend). Seasonal detector must not alert on it.
    vals = [2, 2, 2, 2, 2, 12, 12] * 6
    plain = detect_series(series(vals), DetectorConfig(name="robust_mad", window=14, min_history=7), DAY)
    seasonal = detect_series(series(vals), DetectorConfig(name="robust_mad", seasonal_period=7, window=4, min_history=3), DAY)
    assert len(plain) > 0 and seasonal == []


def test_no_future_leakage():
    """Alerts up to day t must not change when values after t change."""
    rng = np.random.default_rng(0)
    base = rng.poisson(4, 60).astype(float)
    base[40] = 25
    cfg = DetectorConfig(name="robust_mad")
    a1 = detect_series(series(base), cfg, DAY)
    future = base.copy()
    future[45:] = 500  # wildly different future
    a2 = detect_series(series(future), cfg, DAY)
    cut = pd.Timestamp("2026-01-01", tz="UTC") + 45 * DAY
    before = lambda alerts: [(a.window_start, a.observed, a.baseline, a.threshold) for a in alerts if a.window_start < cut]
    assert before(a1) == before(a2) and len(before(a1)) >= 1


def test_score_uses_only_given_history():
    s = score(np.array([1, 1, 1, 1, 1, 1, 1]), 10, DetectorConfig(name="robust_mad", min_history=7))
    assert s.flagged and s.baseline == 1.0 and s.threshold == 4.0
