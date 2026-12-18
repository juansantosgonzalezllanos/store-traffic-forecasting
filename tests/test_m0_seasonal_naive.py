"""
tests/test_m0_seasonal_naive.py

modelling/m0_seasonal_naive.py: the first usable lag wins, moved like the country moved a year earlier; without a
lag, the recent level moved like the country or times the weekday index; nothing known, no forecast.
"""
import numpy as np
import pandas as pd
import pytest

from conftest import make_canonical
from modelling.m0_seasonal_naive import SeasonalNaive, country_moves

O = pd.Timestamp("2025-06-30")


def frame(**cols):
    base = {"lag_1y": np.nan, "lag_1y_alt": np.nan, "lag_2y": np.nan, "lag_2y_alt": np.nan,
            "as_of_mean_28d": np.nan, "as_of_mean_91d": np.nan, "as_of_mean_364d": np.nan,
            "as_of_mean_7d": np.nan, "weekday_index": np.nan,
            "country": "gb", "date": O + pd.Timedelta(days=10), "h": 10}
    base.update(cols)
    return pd.DataFrame({k: [v] for k, v in base.items()})


def predict(model=None, **cols):
    return (model or SeasonalNaive()).predict(frame(**cols)).iloc[0]


def history(stores=("GB011054", "GB011055", "GB011056")):
    """Every store: 28-day level 1,000 everywhere, and twice that on one day a year before O + 10."""
    h = make_canonical(stores=stores)
    h["as_of_mean_28d"] = 1000.0
    h.loc[h["date"] == O + pd.Timedelta(days=10 - 364), "visits"] = 2000.0
    return h[h["date"] <= O]


def test_first_usable_lag_wins():
    assert predict(lag_1y=900, lag_1y_alt=910, lag_2y=800)[["yhat", "source"]].tolist() == [900, "lag_1y"]
    assert predict(lag_1y_alt=910, lag_2y=800)[["yhat", "source"]].tolist() == [910, "lag_1y_alt"]
    assert predict(lag_2y=800, lag_2y_alt=810)[["yhat", "source"]].tolist() == [800, "lag_2y"]
    assert predict(lag_2y_alt=810)[["yhat", "source"]].tolist() == [810, "lag_2y_alt"]


def test_country_move_from_a_year_earlier():
    m = country_moves(history(), O)
    day = m[(m["k"] == 1) & (m["source_date"] == O + pd.Timedelta(days=10 - 364))]
    assert day["move"].tolist() == [2.0]
    assert m["source_date"].max() <= O   # only days known on the forecast date


def test_no_lag_uses_level_moved_like_the_country():
    model = SeasonalNaive().fit(history(), O)
    r = predict(model, as_of_mean_28d=500, weekday_index=1.2)
    assert r["yhat"] == pytest.approx(1000) and r["source"] == "level_country"


def test_too_few_stores_for_a_country_move():
    model = SeasonalNaive().fit(history(stores=("GB011054", "GB011055")), O)
    r = predict(model, as_of_mean_28d=500, weekday_index=1.2)
    assert r["yhat"] == pytest.approx(600) and r["source"] == "level"


def test_no_country_move_uses_level_times_weekday_index():
    out = predict(as_of_mean_28d=1000, as_of_mean_91d=500, weekday_index=1.2)
    assert out[["yhat", "source"]].tolist() == [1200, "level"]
    assert predict(as_of_mean_91d=500)[["yhat", "source"]].tolist() == [500, "level"]   # no index yet: 1.0


def test_nothing_known_gives_no_forecast():
    r = predict()
    assert pd.isna(r["yhat"]) and pd.isna(r["source"])
