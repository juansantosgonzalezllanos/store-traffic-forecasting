"""
tests/test_m2_arima_fourier.py

modelling/m2_arima_fourier.py: holidays as Sundays, the history gates (required in the config), the shape and
Easter learned, non-target days teaching nothing, no forecast beyond the horizon, and components adding up.
"""
import numpy as np
import pandas as pd
import pytest

from data.feature_engineering.f2_calendar_events import add_distances
from modelling.m2_arima_fourier import ArimaFourier, design

O = pd.Timestamp("2025-01-31")
GATES = {"min_history_days": 730, "min_days_per_month": 7}   # as in config/models.yaml
WEEKLY = np.array([0.9, 0.9, 1.0, 1.0, 1.1, 1.4, 0.7])   # Monday ... Sunday


def rows(start="2023-01-02", end="2026-07-31", store="GB011054", seed=0, easter_lift=0.5):
    """Calendar + promotion columns as in the canonical table, and visits with a weekly and yearly
    shape and Easter Saturday 50% busier."""
    dates = pd.date_range(start, end, freq="D")
    cal = add_distances(pd.DataFrame({"date": dates}))
    rng = np.random.default_rng(seed)
    yearly = 1 + 0.3 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365.25)
    visits = 1000 * WEEKLY[dates.weekday] * yearly * np.exp(rng.normal(0, 0.02, len(dates)))
    visits = visits * np.where(cal["days_to_easter"].eq(-1).fillna(False), 1 + easter_lift, 1.0)
    return cal.assign(store=store, visits=visits, is_target=1.0, is_public_holiday=0, is_regional_holiday=0,
                      holiday_name="none", shopping_event="none", day_before_holiday=0, day_after_holiday=0,
                      bridge_day=0, school_holiday="none", promo_active=0, promo_tier=0)


def fit(r, **params):
    return ArimaFourier(n_jobs=1, **{**GATES, **params}).fit(r[r["date"] <= O], O)


def future(r, store="GB011054"):
    f = r[(r["date"] > O) & (r["date"] <= O + pd.Timedelta(days=548))].copy()
    return f.assign(store=store).drop(columns=["visits", "is_target"]).reset_index(drop=True)


def test_a_holiday_counts_as_a_sunday():
    cal = rows("2025-04-21", "2025-04-22").assign(is_public_holiday=[1, 0])   # Easter Monday, then a Tuesday
    X = design(cal, holiday_as_sunday=True)
    assert X.loc[0, "wd6"] == 1 and X.loc[0, ["wd1", "wd2", "wd3", "wd4", "wd5"]].sum() == 0   # Monday -> Sunday
    assert X.loc[1, "wd1"] == 1
    assert design(cal, holiday_as_sunday=False).loc[0, "wd6"] == 0


def test_short_history_is_not_forecast():
    r = rows(start="2024-06-01")
    out = fit(r).predict(future(r))
    assert out["yhat"].isna().all() and out["source"].isna().all()


def test_a_store_never_seen_in_part_of_the_year_is_not_forecast():
    r = rows()
    # Never traded in Sep-Oct: the waves would be free there
    r.loc[r["date"].dt.month.isin([9, 10]), "is_target"] = 0.0
    out = fit(r).predict(future(r))
    assert out["yhat"].isna().all()


def test_learns_the_shape_and_easter():
    r = rows()
    f = future(r)
    out = fit(r).predict(f)
    truth = r.set_index("date").loc[f["date"], "visits"].to_numpy()
    assert (out["source"] == "model").all()
    assert np.abs(out["yhat"].to_numpy() / truth - 1).mean() < 0.05
    easter_sat = f.index[f["date"] == pd.Timestamp("2025-04-19")][0]
    assert out.loc[easter_sat, "yhat"] / truth[easter_sat] == pytest.approx(1, abs=0.08)   # +50% learned from 2023-24


def test_components_add_up_to_the_forecast():
    r = rows()
    f = future(r)
    m = fit(r)
    c = m.components(f)
    drivers = [col for col in c.columns if col not in ("store", "date", "factor", "yhat")]
    assert np.allclose(np.exp(c[drivers].sum(axis=1)) * c["factor"], c["yhat"])
    assert np.allclose(c["yhat"].to_numpy(), m.predict(f)["yhat"].to_numpy())
    assert {"yearly", "weekday", "easter", "arima"} <= set(drivers)
    d = m.components(f, detail=True)                       # every input on its own adds up to the same forecast
    assert np.allclose(d["yhat"], c["yhat"]) and {"sin1", "cos1", "easter_-1"} <= set(d.columns)
    past = r[r["date"].between("2024-03-01", "2024-03-31")].drop(columns=["visits", "is_target"])
    assert m.components(past)["yhat"].notna().all()       # the in-sample fit, for the notebook's charts


def test_non_target_days_teach_nothing():
    r = rows()
    bad = r.copy()
    # Half the month: still enough to pass the coverage gate
    march = (bad["date"].dt.month == 3) & (bad["date"].dt.day <= 14)
    bad.loc[march, "visits"] = 1e6
    bad.loc[march, "is_target"] = 0.0
    a = fit(r.assign(is_target=np.where(march, 0.0, 1.0))).predict(future(r))["yhat"]
    b = fit(bad).predict(future(r))["yhat"]
    assert np.allclose(a, b)


def test_beyond_the_horizon_is_an_error_not_a_repeated_last_step():
    r = rows(end="2026-12-31")
    f = r[r["date"] > O].assign(store="GB011054").drop(columns=["visits", "is_target"]).head(549)   # h = 1 ... 549
    with pytest.raises(ValueError, match="horizon is 548"):
        fit(r).predict(f)


@pytest.mark.parametrize("key", ["min_history_days", "min_days_per_month"])
def test_the_history_gates_must_be_set(key):
    """C7: a missing min_history_days once fell back to 365 days (agreed 730); now it stops."""
    r = rows()
    with pytest.raises(KeyError, match=key):
        ArimaFourier(n_jobs=1, **{k: v for k, v in GATES.items() if k != key}).fit(r[r["date"] <= O], O)


def test_unknown_store_gets_no_forecast():
    r = rows()
    out = fit(r).predict(future(r, store="GB011057"))
    assert out["yhat"].isna().all()
