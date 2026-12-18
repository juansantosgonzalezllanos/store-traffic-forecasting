"""
tests/test_design_matrix.py

modelling/design_matrix.py: the forecast frame (1-548 days ahead, band edges), no same-day facts reaching a model,
lags nulled once older than what is known at the forecast date, profiles per band, and training rows cut at the
forecast date.
"""
import numpy as np
import pandas as pd
import pytest

from conftest import BANDS
from modelling.design_matrix import LABEL, NEVER_INPUTS, band_of, forecast_frame, training_frame

O = pd.Timestamp("2025-06-30")


def frame_for(canonical, o=O):
    return forecast_frame(canonical, o, BANDS, ["GB011054"])


def row(frame, h):
    return frame[frame["h"] == h].iloc[0]


def test_covers_one_to_548_days_after_the_forecast_date(canonical):
    f = frame_for(canonical)
    assert f["h"].min() == 1 and f["date"].min() == O + pd.Timedelta(days=1)
    assert f["h"].max() == min(548, (canonical["date"].max() - O).days)


def input_columns(frame: pd.DataFrame) -> list[str]:
    """The columns a model may use as inputs: all but the keys (store and h are inputs) and the label."""
    return [c for c in frame.columns if c not in {"entity", "date", "forecast_date", "band", LABEL}]


def test_last_date_cuts_the_frame(canonical):
    f = forecast_frame(canonical, O, BANDS, ["GB011054"], last_date=O + pd.Timedelta(days=10))
    assert f["h"].max() == 10


def test_band_edges():
    h = pd.Series([1, 28, 29, 364, 365, 548])
    assert band_of(h, BANDS).tolist() == ["near", "near", "mid", "mid", "far", "far"]


def test_no_same_day_facts_or_helpers_reach_the_model(canonical):
    cols = input_columns(frame_for(canonical))
    assert not set(cols) & set(NEVER_INPUTS)
    assert not [c for c in cols if c.startswith("qflag_") or c.endswith("_age") or c.startswith("aligned_date")]
    assert {"store", "h", "weekday", "promo_active"} <= set(cols)


def test_lags_are_nulled_once_older_than_known(canonical):
    f = frame_for(canonical)
    r = row(f, 364)
    assert r["lag_1y"] == 900 and r["lag_1y_alt"] == 910 and r["lag_1y_promo_active"] == 1
    r = row(f, 365)   # last year's day not yet happened; the 7-day-older alt has
    assert pd.isna(r["lag_1y"]) and pd.isna(r["lag_1y_promo_active"]) and r["lag_1y_alt"] == 910
    r = row(f, 372)
    assert pd.isna(r["lag_1y_alt"]) and r["lag_2y"] == 800 and r["lag_2y_alt"] == 810


def test_smooth_lags_are_gated_on_their_newest_day(canonical):
    f = frame_for(canonical)
    assert row(f, 350)["lag_1y_smooth"] == 905   # 364 - 14: its newest day is known
    assert pd.isna(row(f, 351)["lag_1y_smooth"]) and row(f, 351)["lag_1y"] == 900
    assert row(f, 548)["lag_2y_smooth"] == 805   # 728 - 14 >= 548


def test_smooth_gate_follows_easter_and_christmas_ages(canonical):
    c = canonical.copy()
    day = lambda h: c["date"] == O + pd.Timedelta(days=h)
    c.loc[day(343) | day(344), "lag_1y_age"] = 357    # Easter-aligned: the source day only 357 days back
    c.loc[day(351) | day(352), "lag_1y_age"] = 365    # 23-31 Dec: the same date a year back
    f = frame_for(c)
    assert row(f, 343)["lag_1y_smooth"] == 905 and pd.isna(row(f, 344)["lag_1y_smooth"])   # 357 - 14 = 343
    assert row(f, 351)["lag_1y_smooth"] == 905 and pd.isna(row(f, 352)["lag_1y_smooth"])   # 365 - 14 = 351
    assert row(f, 352)["lag_1y"] == 900                                                     # the raw lag still is


def test_every_lag_column_has_a_gate_rule(canonical):
    c = canonical.assign(lag_2y_promo_active=1.0)
    f = frame_for(c)
    assert pd.isna(row(f, 548)["lag_1y_promo_active"]) and row(f, 548)["lag_2y_promo_active"] == 1
    with pytest.raises(ValueError, match="lag_7d"):
        frame_for(canonical.assign(lag_7d=1.0))


def test_training_needs_a_known_store_before_the_forecast_date(canonical):
    with pytest.raises(ValueError, match="nothing to train on"):
        training_frame(canonical, pd.Timestamp("2024-01-15"), BANDS)


def test_last_years_calendar_is_never_gated(canonical):
    f = frame_for(canonical)
    assert (f["cal_1y_is_public_holiday"] == 1).all() and "cal_1y_is_public_holiday" in input_columns(f)


def test_easter_aligned_lag_closer_than_364_days_is_gated(canonical):
    c = canonical.copy()
    target = O + pd.Timedelta(days=360)
    c.loc[c["date"] == target, "lag_1y_age"] = 357   # aligned day only 357 days back
    r = row(frame_for(c), 360)
    assert pd.isna(r["lag_1y"]) and r["lag_1y_alt"] == 910   # 357 + 7 >= 360


def test_profiles_follow_the_band(canonical):
    f = frame_for(canonical)
    assert (row(f, 28)["weekday_index"], row(f, 28)["week_index"]) == (1.1, 0.9)
    assert (row(f, 29)["weekday_index"], row(f, 29)["week_index"]) == (1.2, 0.8)
    assert (row(f, 365)["weekday_index"], row(f, 365)["week_index"]) == (1.3, 0.7)
    assert not [c for c in f.columns if c.startswith(("weekday_index_", "week_index_"))]


def test_as_of_comes_from_the_forecast_date(canonical):
    f = frame_for(canonical)
    assert (f["as_of_mean_28d"] == 20250630).all() and (f["as_of_mean_7d"] == 20250630).all()


# ── training_frame (global models) ────────────────────────────────────────────

def test_training_origins_are_past_month_ends_and_targets_end_at_the_forecast_date(canonical):
    t = training_frame(canonical, O, BANDS)
    origins = pd.DatetimeIndex(t["forecast_date"].unique())
    assert origins.is_month_end.all() and origins.max() == pd.Timestamp("2025-05-31")
    assert t["date"].max() == O and (t["h"] == (t["date"] - t["forecast_date"]).dt.days).all()


def test_training_rows_are_the_origin_frame_cut_at_the_forecast_date(canonical):
    origin = pd.Timestamp("2025-01-31")
    t = training_frame(canonical, O, BANDS)
    got = t[t["forecast_date"] == origin].drop(columns=LABEL).reset_index(drop=True)
    want = forecast_frame(canonical, origin, BANDS, ["GB011054"], last_date=O)
    pd.testing.assert_frame_equal(got, want, check_dtype=False)


def test_training_keeps_target_days_with_their_label(canonical):
    c = canonical.copy()
    c["visits"] = np.arange(len(c)) + 100.0
    closed = c["date"] == pd.Timestamp("2025-03-10")
    c.loc[closed, ["is_target", "visits"]] = [0, np.nan]
    t = training_frame(c, O, BANDS)
    assert pd.Timestamp("2025-03-10") not in set(t["date"])
    merged = t.merge(c[["date", "visits"]], on="date")
    assert np.allclose(merged[LABEL], np.log(merged["visits"]))
    assert LABEL not in input_columns(t)
