"""
tests/test_m1_mstl_ets.py

modelling/m1_mstl_ets.py: gap filling, the history gate, the weekly and yearly shape recovered, Easter and
Christmas taken from the right source day, the bias factor on target days only, and components adding up.
"""
import numpy as np
import pandas as pd
import pytest

from modelling.m1_mstl_ets import MstlEts, aligned_sources, fill_gaps, shape_sources, store_series

O = pd.Timestamp("2025-06-30")
WEEKLY = np.array([0.9, 0.9, 1.0, 1.0, 1.1, 1.4, 0.7])   # Monday ... Sunday


def history(store="GB011054", start="2023-07-03", seed=0):
    """Weekly shape x a yearly wave around 1,000 visits, a little noise, up to O."""
    dates = pd.date_range(start, O, freq="D")
    rng = np.random.default_rng(seed)
    yearly = 1 + 0.3 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
    visits = 1000 * WEEKLY[dates.weekday] * yearly * np.exp(rng.normal(0, 0.02, len(dates)))
    return pd.DataFrame({"store": store, "date": dates, "visits": visits, "is_target": 1.0})


def fit(h, **params):
    return MstlEts(n_jobs=1, **params).fit(h, O)


def frame(store="GB011054", days=(1, 100, 400)):
    return pd.DataFrame({"store": store, "date": [O + pd.Timedelta(days=d) for d in days]})


def test_fill_uses_the_same_weekday():
    days = pd.date_range("2025-01-06", periods=21, freq="D")   # three Mon-Sun weeks
    y = pd.Series(np.tile(np.arange(7.0), 3), index=days)
    y.iloc[[9, 16]] = np.nan                                    # both later Wednesdays missing
    assert fill_gaps(y).iloc[[9, 16]].tolist() == [2.0, 2.0]


def test_long_gap_takes_last_year_moved_to_the_current_level():
    days = pd.date_range("2024-01-01", periods=800, freq="D")
    y = pd.Series(np.sin(np.arange(800) * 2 * np.pi / 364) + np.r_[np.zeros(364), np.full(436, 0.5)], index=days)
    truth = y.copy()
    y.iloc[500:560] = np.nan                                     # 60-day gap, one level step (+0.5) after a year
    filled = fill_gaps(y)
    assert np.allclose(filled.iloc[500:560], truth.iloc[500:560])   # last year's shape, at this year's level


def test_long_gap_without_an_earlier_year_takes_the_next_one():
    days = pd.date_range("2024-01-01", periods=800, freq="D")
    y = pd.Series(np.sin(np.arange(800) * 2 * np.pi / 364), index=days)
    truth = y.copy()
    y.iloc[100:140] = np.nan                                     # in the first year: nothing 52 weeks earlier
    assert np.allclose(fill_gaps(y).iloc[100:140], truth.iloc[100:140])


def test_short_gap_keeps_the_weekday_fill():
    days = pd.date_range("2024-01-01", periods=800, freq="D")
    y = pd.Series(np.arange(800.0), index=days)
    y.iloc[500:510] = np.nan
    assert fill_gaps(y).iloc[505] == y.iloc[498]                 # same weekday, one week earlier


def test_a_weekday_never_traded_is_interpolated():
    days = pd.date_range("2025-01-06", periods=14, freq="D")
    y = pd.Series(np.arange(14.0), index=days)
    y[days.weekday == 6] = np.nan                               # closed on Sundays
    assert fill_gaps(y).iloc[6] == pytest.approx(6.0)


def test_series_starts_at_first_target_day_and_flags_filled_days():
    h = history()
    h.loc[h["date"] == "2025-01-01", "is_target"] = 0.0
    s = store_series(h, O, 365)
    assert s["ds"].min() == pd.Timestamp("2023-07-03") and s["ds"].max() == O
    assert not s.loc[s["ds"] == "2025-01-01", "observed"].iloc[0]
    assert s["y"].notna().all()
    assert h.loc[h["date"] == "2025-01-01", "visits"].notna().all()   # the history itself is untouched


def test_short_history_is_not_forecast():
    m = fit(history(start="2024-09-01"))   # 303 days by O
    out = m.predict(frame())
    assert out["yhat"].isna().all() and out["source"].isna().all()


def test_recovers_weekly_and_yearly_shape():
    m = fit(history())
    days = np.arange(1, 400)
    out = m.predict(frame(days=days))
    dates = O + pd.to_timedelta(days, unit="D")
    truth = 1000 * WEEKLY[dates.weekday] * (1 + 0.3 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365.25))
    assert (out["source"] == "model").all()
    assert np.abs(out["yhat"].to_numpy() / truth - 1).mean() < 0.05


def test_bias_factor_is_learned_on_target_days_only():
    h = history()
    h.loc[h["date"].dt.month == 3, ["visits", "is_target"]] = [1e6, 0.0]   # absurd values on non-target days
    m = fit(h)
    assert m.bias_factor_.loc["GB011054"] == pytest.approx(1.0, abs=0.02)


def sources(o, days, align, start="2023-01-01"):
    days = pd.DatetimeIndex(days)
    return shape_sources(days, pd.Timestamp(o), pd.Timestamp(start), aligned_sources(days, align))


def test_plain_shape_is_52_or_104_weeks_back():
    src = sources("2025-06-30", ["2025-07-10", "2026-07-10"], [])
    assert list(src) == [pd.Timestamp("2024-07-11"), pd.Timestamp("2024-07-12")]


def test_easter_takes_the_same_distance_to_last_easter():
    # Good Friday 2026 (3 Apr) <- Good Friday 2025 (18 Apr), not 4 Apr 2025
    assert sources("2025-12-31", ["2026-04-03"], ["easter"])[0] == pd.Timestamp("2025-04-18")
    assert sources("2025-12-31", ["2026-04-03"], [])[0] == pd.Timestamp("2025-04-04")


def test_easter_source_not_yet_known_uses_two_years_back():
    # Forecast on 2025-04-10 for Easter Monday 2026: last year's Easter Monday (21 Apr 2025) is
    # still in the future, so it takes 2024's (1 Apr 2024)
    assert sources("2025-04-10", ["2026-04-06"], ["easter"])[0] == pd.Timestamp("2024-04-01")


def test_christmas_takes_the_same_calendar_date():
    assert sources("2025-11-30", ["2025-12-27"], ["christmas"])[0] == pd.Timestamp("2024-12-27")
    assert sources("2025-11-30", ["2025-12-20"], ["christmas"])[0] == pd.Timestamp("2024-12-21")   # outside 23-31 Dec


def test_components_add_up_to_the_forecast():
    m = fit(history())
    c = m.components("GB011054")
    fc = c[c["part"] == "forecast"]
    out = m.predict(frame(days=(1, 100, 400)))
    pick = fc.set_index("date").loc[[O + pd.Timedelta(days=d) for d in (1, 100, 400)], "yhat"]
    assert np.allclose(pick.to_numpy(), out["yhat"].to_numpy())
    assert (fc["shape_source"] <= O).all()                        # every shape comes from a known day
    assert 0.8 <= m.ets_.loc["GB011054", "phi"] <= 0.98            # damped


def test_store_not_fitted_gets_no_forecast():
    m = fit(history())
    out = m.predict(frame(store="GB011057"))
    assert out["yhat"].isna().all()
