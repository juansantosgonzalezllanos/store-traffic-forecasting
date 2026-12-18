"""
tests/test_m3_ridge.py

modelling/m3_ridge.py: the correction to last year learned, alpha from the validation set, interactions, full
shrinkage giving last year, the fallbacks without a lag or a recent level, and components adding up.
"""
import numpy as np
import pandas as pd
import pytest

from conftest import BANDS
from modelling.backtest import make_model
from modelling.design_matrix import forecast_frame
from modelling.m3_ridge import RidgeGlobal

O = pd.Timestamp("2025-06-30")
WEEKLY = np.array([0.9, 0.9, 1.0, 1.0, 1.1, 1.4, 0.7])   # Monday ... Sunday
LEVEL = {"GB011054": 1000.0, "GB011055": 500.0, "DK011020": 2000.0}
PARAMS = {"bands": BANDS, "alphas": [1e-6, 1e-4], "holdout_days": 91,
          "anchor": {"near": ["lag_1y"], "mid": ["lag_1y"], "far": ["lag_2y"]},
          "log_inputs": ["lag_1y", "lag_2y", "as_of_mean_28d", "as_of_mean_7d", "as_of_mean_91d", "as_of_mean_364d"],
          "numeric_inputs": ["h"], "categorical_inputs": ["store", "weekday"]}


# Every store's traffic falls 20% from here: for targets after O until SHIFT + 1 year, last year is 25% too high,
# and Ridge has seen six months of such examples (Jan-Jun 2025) before O
SHIFT = pd.Timestamp("2025-01-01")


def canonical(seed: int = 0) -> pd.DataFrame:
    """Three stores with their own level and a shared weekly shape, all falling 20% from SHIFT; lags are the
    same weekday 52 and 104 weeks back, as_of levels the trailing means."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", "2026-12-31", freq="D")
    parts = []
    for s, level in LEVEL.items():
        level = level * np.where(dates >= SHIFT, 0.8, 1.0)
        v = pd.Series(level * WEEKLY[dates.weekday] * np.exp(rng.normal(0, 0.03, len(dates))), index=dates)
        parts.append(pd.DataFrame({
            "store": s, "entity": s[:4], "date": dates, "weekday": dates.weekday,
            "visits": v.to_numpy(), "is_target": 1.0,
            "lag_1y": v.shift(364).to_numpy(), "lag_1y_age": 364, "lag_2y": v.shift(728).to_numpy(), "lag_2y_age": 728,
            "weekday_index_near": 1.0, "weekday_index_mid": 1.0, "weekday_index_far": 1.0,
            "week_index_near": 1.0, "week_index_mid": 1.0, "week_index_far": 1.0,
            **{f"as_of_mean_{n}d": v.rolling(n).mean().to_numpy() for n in (7, 28, 91, 364)},
        }))
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def data():
    c = canonical()
    m = RidgeGlobal(**PARAMS).fit(c[c["date"] <= O], O)
    return c, m, forecast_frame(c, O, BANDS, list(LEVEL))


def test_learns_the_correction_last_year_misses(data):
    # Near/Mid targets after O: last year (before SHIFT) is 25% too high; the recent level knows it
    c, m, f = data
    out = m.predict(f)
    truth = f.merge(c[["store", "date", "visits"]], on=["store", "date"])["visits"].to_numpy()
    assert (out["source"] == "model").all() and set(m.fits_) == {"near", "mid", "far"}
    rows = (f["band"] != "far").to_numpy() & (f["date"] < SHIFT + pd.Timedelta(days=364)).to_numpy()
    anchor_err = np.abs(f.loc[rows, "lag_1y"].to_numpy() / truth[rows] - 1).mean()
    model_err = np.abs(out.loc[rows, "yhat"].to_numpy() / truth[rows] - 1).mean()
    assert anchor_err > 0.2 and model_err < 0.06


def test_alpha_is_the_holdout_best_or_the_strongest_without_one(data):
    _, m, _ = data
    for fb in m.fits_.values():
        assert fb["scores"] and fb["alpha"] == min(fb["scores"], key=fb["scores"].get)
    c = canonical()
    no_holdout = RidgeGlobal(**{**PARAMS, "holdout_days": 0}).fit(c[c["date"] <= O], O)
    assert all(fb["alpha"] == max(PARAMS["alphas"]) and not fb["scores"] for fb in no_holdout.fits_.values())


def test_a_mixed_interaction_is_refused():
    with pytest.raises(ValueError, match="store x h"):
        RidgeGlobal(**{**PARAMS, "interactions": [["store", "h"]]})._cols()


def test_components_add_up_to_the_forecast(data):
    _, m, f = data
    c = m.components(f)
    drivers = [col for col in c.columns if col not in ("factor", "yhat")]
    assert np.allclose(np.exp(c[drivers].sum(axis=1)) * c["factor"], c["yhat"])
    assert np.allclose(c["yhat"], m.predict(f)["yhat"])
    assert {"anchor", "last_year", "level", "store_effect", "calendar", "horizon", "intercept"} <= set(drivers)
    d = m.components(f, detail=True)
    assert np.allclose(d["yhat"], c["yhat"]) and {"anchor", "lag_1y", "store", "weekday"} <= set(d.columns)


def test_interactions_enter_and_still_add_up(data):
    c, _, f = data
    pairs = [["h", "as_of_mean_28d"], ["store", "weekday"]]
    m = RidgeGlobal(**{**PARAMS, "interactions": pairs}).fit(c[c["date"] <= O], O)
    out = m.components(f)
    drivers = [col for col in out.columns if col not in ("factor", "yhat")]
    assert np.allclose(np.exp(out[drivers].sum(axis=1)) * out["factor"], m.predict(f)["yhat"])
    names = m.fits_["near"]["encoder"].get_feature_names_out()
    assert any(n.startswith("store*weekday__") and "GB011054|5" in n for n in names)
    d = m.components(f, detail=True)   # each interaction counts under its second part's driver
    assert {"h*as_of_mean_28d", "store*weekday"} <= set(d.columns)
    assert np.allclose(out["calendar"], d["weekday"] + d["store*weekday"])


def test_full_shrinkage_is_last_year(data):
    # Every correction shrunk to 0: the forecast is the anchor (m0's lag) x the bias factor
    c, _, f = data
    m = RidgeGlobal(**{**PARAMS, "alphas": [1e6]}).fit(c[c["date"] <= O], O)
    out = m.components(f)
    last_year = np.where(f["band"] == "far", f["lag_2y"], f["lag_1y"])
    assert np.allclose(out["yhat"] / out["factor"] / np.exp(out["intercept"]), last_year, rtol=1e-3)


def test_rows_without_their_bands_lag_fall_back(data):
    _, m, f = data
    g = f.copy()
    g.loc[g["band"] == "mid", "lag_1y"] = np.nan
    out = m.predict(g)
    assert out.loc[g["band"] == "mid", "yhat"].isna().all() and out.loc[g["band"] == "mid", "source"].isna().all()
    assert out.loc[g["band"] != "mid", "yhat"].notna().all()


def test_no_recent_level_falls_back(data):
    _, m, f = data
    g = f.copy()
    gone = g["store"] == "GB011055"
    g.loc[gone, ["as_of_mean_7d", "as_of_mean_28d", "as_of_mean_91d", "as_of_mean_364d"]] = np.nan
    assert m.predict(g).loc[gone, "yhat"].isna().all()


def test_non_target_days_teach_nothing():
    c = canonical()
    march = c["date"].between("2024-03-01", "2024-03-14")
    clean = c.assign(is_target=np.where(march, 0.0, 1.0))
    bad = clean.copy()
    bad.loc[march, "visits"] = 1e6
    f = forecast_frame(c, O, BANDS, list(LEVEL))
    a = RidgeGlobal(**PARAMS).fit(clean[clean["date"] <= O], O).predict(f)["yhat"]
    b = RidgeGlobal(**PARAMS).fit(bad[bad["date"] <= O], O).predict(f)["yhat"]
    assert np.allclose(a, b)


def test_backtest_passes_the_bands_to_global_models_only():
    cfg = {"bands": BANDS, "models": {
        "ridge": {"class": "modelling.m3_ridge.RidgeGlobal"},
        "seasonal_naive": {"class": "modelling.m0_seasonal_naive.SeasonalNaive"}}}
    assert make_model("ridge", cfg).params["bands"] == BANDS
    assert "bands" not in make_model("seasonal_naive", cfg).params
