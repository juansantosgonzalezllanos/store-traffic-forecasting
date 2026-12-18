"""
tests/test_f4_seasonal_profiles.py

data/feature_engineering/f4_seasonal_profiles.py: weekday and week indices per store, pooled toward the country,
minimum history per band, no Sunday index for Sunday-closed stores, and no data after the cutoff.
"""
import numpy as np
import pandas as pd
import pytest

import f4_seasonal_profiles as f4

SAT = 5


def make_f1(store="GB011054", start="2023-01-01", end="2025-12-31", base=1000.0, closes_sundays=0) -> pd.DataFrame:
    """Clean store: Saturdays double, ISO week 51 double, everything else flat."""
    dates = pd.date_range(start, end)
    v = np.full(len(dates), base)
    v[dates.weekday == SAT] *= 2
    v[dates.isocalendar().week.to_numpy() == 51] *= 2
    df = pd.DataFrame({"store": store, "entity": store[:4], "date": dates, "visits": v,
                       "is_target": 1, "closes_sundays": closes_sundays})
    if closes_sundays:
        df.loc[df["date"].dt.weekday == 6, ["visits", "is_target"]] = [np.nan, 0]
    return df


def grid_for(f1: pd.DataFrame, end="2026-12-31") -> pd.DataFrame:
    return pd.concat([pd.DataFrame({"store": s, "date": pd.date_range(g["date"].min(), end)})
                      for s, g in f1.groupby("store")], ignore_index=True)


def build(f1, end="2026-12-31"):
    return f4.build_seasonal_profiles(f1, grid_for(f1, end)).set_index(["store", "date"])


def test_snapshot_choice():
    d = pd.Series(pd.to_datetime(["2026-04-28", "2026-04-27"]))
    assert f4.snapshot_for(d, 28).tolist() == [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-02-28")]


def test_weekday_index_reads_the_weekly_shape():
    out = build(make_f1())
    row = out.loc[("GB011054", pd.Timestamp("2025-03-15"))]  # a Saturday
    assert row["weekday_index_mid"] == pytest.approx(2 / (8 / 7), rel=0.02)  # Saturday = 2 / mean of factors
    tue = out.loc[("GB011054", pd.Timestamp("2025-03-18")), "weekday_index_mid"]
    assert tue == pytest.approx(1 / (8 / 7), rel=0.02)


def test_week_index_peaks_in_week_51():
    out = build(make_f1()).loc["GB011054"]
    peak = out.loc[pd.Timestamp("2025-12-17"), "week_index_mid"]   # ISO week 51
    normal = out.loc[pd.Timestamp("2025-10-15"), "week_index_mid"]
    assert peak == pytest.approx(2 * normal, rel=0.02)


def test_pooling_extremes_and_midpoint():
    a = make_f1("GB011054")
    b = make_f1("GB011055", base=500.0)
    b.loc[b["date"].dt.isocalendar().week.to_numpy() == 51, "visits"] /= 2  # B has no Christmas peak
    w = f4.clean_days(pd.concat([a, b]))
    w = w[w["date"].dt.year == 2025]
    own_only = f4.week_profile(w, k=0).set_index(["store", "week"])["week_index"]
    country_only = f4.week_profile(w, k=1e12).set_index(["store", "week"])["week_index"]
    n = w[w.store == "GB011054"][["iso_year", "week"]].drop_duplicates().shape[0]
    mid = f4.week_profile(w, k=n).set_index(["store", "week"])["week_index"]
    assert own_only[("GB011054", 51)] > country_only[("GB011054", 51)] > own_only[("GB011055", 51)]
    assert country_only[("GB011054", 51)] == pytest.approx(country_only[("GB011055", 51)])
    key = ("GB011054", 51)
    assert mid[key] == pytest.approx((own_only[key] + country_only[key]) / 2, rel=0.01)


def test_sunday_closed_store_has_no_sunday_index():
    out = build(make_f1(closes_sundays=1))
    assert np.isnan(out.loc[("GB011054", pd.Timestamp("2025-03-16")), "weekday_index_mid"])  # Sunday
    assert not np.isnan(out.loc[("GB011054", pd.Timestamp("2025-03-15")), "weekday_index_mid"])


def test_minimum_history_per_band():
    young = make_f1(start="2025-10-01", end="2025-12-31")
    established = make_f1("GB011055")  # gives the country a shape for weeks the young store has not seen
    out = build(pd.concat([young, established])).loc["GB011054"]
    assert out.loc[pd.Timestamp("2025-11-20"), ["weekday_index_near", "week_index_near"]].isna().all()  # < 8 weeks
    assert out.loc[pd.Timestamp("2026-01-28"), ["weekday_index_near", "week_index_near"]].notna().all()  # > 8 weeks
    assert out[["weekday_index_mid", "weekday_index_far"]].isna().all().all()  # never 26 weeks before


@pytest.mark.parametrize("band,offset", [("near", 28), ("mid", 364), ("far", 548)])
def test_profiles_ignore_data_after_the_cutoff(band, offset):
    target = pd.Timestamp("2025-12-20")
    base = make_f1()
    changed = base.copy()
    later = changed["date"] > target - pd.Timedelta(days=offset)
    changed.loc[later, "visits"] = changed.loc[later, "visits"] * np.random.default_rng(0).uniform(0.2, 5, later.sum())
    cols = [f"weekday_index_{band}", f"week_index_{band}"]
    a = build(base).loc[("GB011054", target), cols]
    b = build(changed).loc[("GB011054", target), cols]
    pd.testing.assert_series_equal(a, b)
