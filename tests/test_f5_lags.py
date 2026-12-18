"""
tests/test_f5_lags.py

data/feature_engineering/f5_lags.py: last-year lags (same weekday, Easter-aligned, Christmas by date), smoothed
lags, nulled source days, as-of means and the trend ratio, all past-only, and a gap in F1 stopping the build.
"""
import numpy as np
import pandas as pd
import pytest

import f2_calendar_events as f2
import f5_lags as f5

STORE = "GB011054"


def make_f1(start="2023-01-01", end="2025-12-31") -> pd.DataFrame:
    dates = pd.date_range(start, end)
    v = 1000.0 + np.arange(len(dates))  # distinct value per day, so lookups are checkable
    return pd.DataFrame({"store": STORE, "date": dates, "visits": v, "transactions": v * 0.3,
                         "state": "traded", "is_target": 1})


def make_f2(start="2023-01-01", end="2026-12-31") -> pd.DataFrame:
    """Aligned dates from F2's own rule (Easter and 23-31 Dec), for one country."""
    out = f2.add_distances(pd.DataFrame({"date": pd.date_range(start, end)}))
    return out.assign(country="gb")[["country", "date", "aligned_date_1y", "aligned_date_2y"]]


def grid(start="2023-01-01", end="2026-12-31") -> pd.DataFrame:
    return pd.DataFrame({"store": STORE, "date": pd.date_range(start, end), "country": "gb"})


def build(f1=None):
    return f5.build_lags(make_f1() if f1 is None else f1, make_f2(), grid()).set_index("date")


def visits_on(f1, day):
    return f1.set_index("date").loc[pd.Timestamp(day), "visits"]


def test_lag_1y_reads_same_weekday_last_year():
    f1 = make_f1()
    row = build(f1).loc[pd.Timestamp("2025-10-15")]
    assert row["lag_1y"] == visits_on(f1, "2024-10-16")       # 364 days earlier, same weekday
    assert row["lag_1y_alt"] == visits_on(f1, "2024-10-09")   # 371
    assert row["lag_2y"] == visits_on(f1, "2023-10-18")       # 728
    assert row["lag_1y_age"] == 364


def test_easter_aligned_lag_and_its_age():
    f1 = make_f1()
    out = build(f1)
    gf25 = out.loc[pd.Timestamp("2025-04-18")]                 # Good Friday 2025
    assert gf25["lag_1y"] == visits_on(f1, "2024-03-29")      # Good Friday 2024
    assert gf25["lag_1y_age"] == 385                          # not 364
    assert out.loc[pd.Timestamp("2026-04-03"), "lag_1y_age"] == 350  # Good Friday 2026: closer than 364


def test_smooth_lag_is_the_median_of_five_same_weekdays():
    f1 = make_f1()
    day, aligned = pd.Timestamp("2025-10-15"), pd.Timestamp("2024-10-16")
    around = [aligned + pd.Timedelta(days=7 * w) for w in (-2, -1, 0, 1, 2)]
    assert build(f1).loc[day, "lag_1y_smooth"] == np.median([visits_on(f1, d) for d in around])
    f1.loc[f1["date"] == aligned, "visits"] = 1e6          # last year's day was special: the median ignores it
    row = build(f1).loc[day]
    assert row["lag_1y"] == 1e6 and row["lag_1y_smooth"] < 2000
    assert build(f1).loc[day, "lag_2y_smooth"] == visits_on(f1, "2023-10-18")   # middle of 5 rising days


def test_christmas_lags_read_the_same_date_and_its_weeks():
    f1 = make_f1()
    row = build(f1).loc[pd.Timestamp("2025-12-24")]
    assert row["lag_1y"] == visits_on(f1, "2024-12-24") and row["lag_1y_age"] == 365
    around = [pd.Timestamp("2024-12-24") + pd.Timedelta(days=7 * w) for w in (-2, -1, 0, 1, 2)]
    assert row["lag_1y_smooth"] == np.median([visits_on(f1, d) for d in around])


def test_smooth_lag_needs_three_clean_days():
    f1 = make_f1()
    gone = [pd.Timestamp("2024-10-16") + pd.Timedelta(days=7 * w) for w in (-2, -1, 0)]
    f1.loc[f1["date"].isin(gone[:2]), ["visits", "is_target"]] = [np.nan, 0]
    assert not np.isnan(build(f1).loc[pd.Timestamp("2025-10-15"), "lag_1y_smooth"])   # 3 of 5
    f1.loc[f1["date"].isin(gone), ["visits", "is_target"]] = [np.nan, 0]
    assert np.isnan(build(f1).loc[pd.Timestamp("2025-10-15"), "lag_1y_smooth"])       # 2 of 5


def test_nulled_source_day_gives_empty_lag():
    f1 = make_f1()
    f1.loc[f1["date"] == "2024-10-16", ["visits", "is_target"]] = [np.nan, 0]
    row = build(f1).loc[pd.Timestamp("2025-10-15")]
    assert np.isnan(row["lag_1y"]) and not np.isnan(row["lag_1y_alt"])


def test_as_of_means_and_minimum_counts():
    f1 = make_f1()
    out = build(f1)
    day = pd.Timestamp("2025-06-30")
    expected = f1[(f1.date > day - pd.Timedelta(days=7)) & (f1.date <= day)]["visits"].mean()
    assert out.loc[day, "as_of_mean_7d"] == pytest.approx(expected)
    assert out.loc[day, "as_of_last"] == visits_on(f1, day)
    assert np.isnan(out.loc[pd.Timestamp("2023-03-01"), "as_of_mean_364d"])   # < 180 days of history
    f1.loc[f1["date"].between("2025-06-26", "2025-06-30"), "is_target"] = 0  # 5 of 7 days unclean
    assert np.isnan(build(f1).loc[day, "as_of_mean_7d"])


def test_transactions_use_traded_days_even_when_visits_are_nulled():
    f1 = make_f1()
    window = f1["date"].between("2025-06-24", "2025-06-30")
    f1.loc[window, "is_target"] = 0                      # e.g. in/out divergence: visits nulled, store traded
    row = build(f1).loc[pd.Timestamp("2025-06-30")]
    assert np.isnan(row["as_of_mean_7d"])
    assert row["as_of_tx_mean_7d"] == pytest.approx(f1.loc[window, "transactions"].mean())
    f1.loc[window, "state"] = "closed"
    assert np.isnan(build(f1).loc[pd.Timestamp("2025-06-30"), "as_of_tx_mean_7d"])


def test_disruption_day_leaves_the_transaction_mean_too():
    f1 = make_f1().assign(state_reason="ok")
    strike = f1["date"] == "2025-06-30"
    f1.loc[strike, ["visits", "is_target", "state_reason"]] = [np.nan, 0, "disruption"]
    row = build(f1).loc[pd.Timestamp("2025-06-30")]
    window = f1["date"].between("2025-06-24", "2025-06-29")
    assert row["as_of_tx_mean_7d"] == pytest.approx(f1.loc[window, "transactions"].mean())
    assert row["as_of_mean_7d"] == pytest.approx(f1.loc[window, "visits"].mean())


def test_yoy_trend_ratio_and_cap():
    f1 = make_f1()
    f1["visits"] = 1000.0
    f1.loc[f1["date"] >= "2025-01-01", "visits"] = 900.0       # down 10% on last year
    out = build(f1)
    assert out.loc[pd.Timestamp("2025-06-30"), "as_of_yoy_28d"] == pytest.approx(0.9)
    assert out.loc[pd.Timestamp("2025-06-30"), "as_of_yoy_91d"] == pytest.approx(0.9)
    f1.loc[f1["date"].between("2025-06-01", "2025-06-30"), "visits"] = 50.0  # broken month
    assert build(f1).loc[pd.Timestamp("2025-06-30"), "as_of_yoy_28d"] == 0.5    # capped
    assert np.isnan(out.loc[pd.Timestamp("2023-12-01"), "as_of_yoy_28d"])       # no year-ago data


def test_as_of_empty_after_last_data_day_and_lags_reach_the_future():
    out = build()
    assert out.loc[pd.Timestamp("2026-03-01"), ["as_of_last", "as_of_mean_28d", "as_of_yoy_28d"]].isna().all()
    assert not np.isnan(out.loc[pd.Timestamp("2026-03-01"), "lag_1y"])


def test_as_of_ignores_the_future():
    base = make_f1()
    changed = base.copy()
    changed.loc[changed["date"] > "2025-06-30", "visits"] *= 7
    cols = [c for c in f5.OUTPUT_COLS if c.startswith("as_of")]
    a = build(base).loc[pd.Timestamp("2025-06-30"), cols]
    b = build(changed).loc[pd.Timestamp("2025-06-30"), cols]
    pd.testing.assert_series_equal(a, b)


def test_gap_in_f1_stops_the_build():
    with pytest.raises(ValueError, match="consecutive"):
        build(make_f1().drop(index=100))
