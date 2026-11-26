import pandas as pd
import pytest

from app.services.aggregation import build_time_series
from app.services.clustering import NOISE


def test_daily_counts_zero_filled_and_noise_excluded():
    ts = ["2026-01-01T10:00Z", "2026-01-01T11:00Z", "2026-01-03T09:00Z", "2026-01-03T09:00Z"]
    df = build_time_series(ts, [0, 1, 0, NOISE], "day")
    assert list(df.index.strftime("%m-%d")) == ["01-01", "01-02", "01-03"]
    assert df[0].tolist() == [1, 0, 1] and df[1].tolist() == [1, 0, 0]
    assert NOISE not in df.columns and str(df.index.tz) == "UTC"


def test_timezone_aware_bucketing_uses_utc():
    # 01:00 at +05:30 is 19:30 UTC on the previous day.
    df = build_time_series([pd.Timestamp("2026-01-02T01:00+05:30")], [0], "day")
    assert df.index[0] == pd.Timestamp("2026-01-01", tz="UTC")


def test_hourly_and_weekly_windows():
    ts = ["2026-01-05T10:15Z", "2026-01-05T12:40Z", "2026-01-14T00:00Z"]
    assert build_time_series(ts[:2], [0, 0], "hour")[0].tolist() == [1, 0, 1]
    weekly = build_time_series(ts, [0, 0, 0], "week")
    assert weekly[0].tolist() == [2, 1] and weekly.index[0].day_name() == "Monday"


def test_invalid_window():
    with pytest.raises(ValueError):
        build_time_series(["2026-01-01T00:00Z"], [0], "minute")
