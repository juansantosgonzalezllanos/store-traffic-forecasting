"""
tests/test_m4_lightgbm.py

modelling/m4_lightgbm.py: the correction to last year learned, trees picked by early stopping, the same fit twice
giving the same forecast, unseen stores, fallbacks, the bias factor (required in the config), and components adding up.
"""
import numpy as np
import pandas as pd
import pytest

from conftest import BANDS
from modelling.design_matrix import forecast_frame
from modelling.m4_lightgbm import LightGBMGlobal

O = pd.Timestamp("2025-06-30")
WEEKLY = np.array([0.9, 0.9, 1.0, 1.0, 1.1, 1.4, 0.7])   # Monday ... Sunday
LEVEL = {"GB011054": 1000.0, "GB011055": 500.0, "DK011020": 2000.0}
PARAMS = {"bands": BANDS, "holdout_days": 91, "max_trees": 2000, "patience": 30, "bias_factor": True,
          "anchor": {"near": ["lag_1y"], "mid": ["lag_1y"], "far": ["lag_2y"]},
          "params": {"objective": "regression", "num_leaves": 7, "min_child_samples": 20, "learning_rate": 0.1,
                     "seed": 0, "deterministic": True, "force_col_wise": True, "num_threads": 1},
          "numeric_inputs": ["h", "weekday", "lag_1y", "lag_2y", "as_of_mean_28d", "as_of_mean_91d", "as_of_mean_364d"],
          "categorical_inputs": ["store"]}

# Every store's traffic falls 20% from here: for targets after O until SHIFT + 1 year, last year is 25% too high,
# and the model has seen six months of such examples (Jan-Jun 2025) before O
SHIFT = pd.Timestamp("2025-01-01")


def canonical(seed: int = 0) -> pd.DataFrame:
    """Three stores with their own level and a shared weekly shape, all falling 20% from SHIFT (as in m3's tests)."""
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
    m = LightGBMGlobal(**PARAMS).fit(c[c["date"] <= O], O)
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


def test_trees_picked_by_early_stopping_on_the_holdout(data):
    _, m, _ = data
    for fb in m.fits_.values():
        assert 0 < fb["trees"] < PARAMS["max_trees"] and fb["holdout_rows"] > 0
        assert fb["wape_train_early"] <= fb["wape_holdout"] + 0.05


def test_the_same_fit_twice_gives_the_same_forecast(data):
    c, m, f = data
    again = LightGBMGlobal(**PARAMS).fit(c[c["date"] <= O], O)
    assert np.allclose(m.predict(f)["yhat"], again.predict(f)["yhat"])


def test_a_store_never_seen_in_training_still_gets_a_forecast(data):
    # Its category counts as empty, the rest of its inputs still speak
    _, m, f = data
    g = f.copy()
    g["store"] = g["store"].replace({"GB011055": "GB091001"})
    assert m.predict(g)["yhat"].notna().all()


def test_rows_without_their_bands_lag_fall_back(data):
    _, m, f = data
    g = f.copy()
    g.loc[g["band"] == "mid", "lag_1y"] = np.nan
    out = m.predict(g)
    assert out.loc[g["band"] == "mid", "yhat"].isna().all() and out.loc[g["band"] == "mid", "source"].isna().all()
    assert out.loc[g["band"] != "mid", "yhat"].notna().all()


def test_no_starting_point_learns_visits_and_needs_no_last_year(data):
    # Target C (empty anchor list): log(visits) itself, so a row without last year is still forecast
    c, _, f = data
    m = LightGBMGlobal(**{**PARAMS, "anchor": {"near": [], "mid": [], "far": ["lag_2y"]}}).fit(c[c["date"] <= O], O)
    g = f.copy()
    g.loc[g["band"] == "mid", "lag_1y"] = np.nan
    out = m.predict(g)
    truth = f.merge(c[["store", "date", "visits"]], on=["store", "date"])["visits"].to_numpy()
    rows = (f["band"] != "far").to_numpy()
    assert (out.loc[rows, "source"] == "model").all()
    assert np.abs(out.loc[rows, "yhat"].to_numpy() / truth[rows] - 1).mean() < 0.08


def test_bias_factor_is_kept_as_diagnostic_and_applied_only_when_on(data):
    c, on, f = data   # PARAMS has bias_factor on
    off = LightGBMGlobal(**{**PARAMS, "bias_factor": False}).fit(c[c["date"] <= O], O)
    for band, fb in off.fits_.items():
        assert fb["factor"] == 1.0 and fb["factor_seen"] == pytest.approx(on.fits_[band]["factor"])
    ratio = (on.predict(f)["yhat"] / off.predict(f)["yhat"]).groupby(f["band"]).first()
    assert all(ratio[b] == pytest.approx(on.fits_[b]["factor"]) for b in ratio.index)


def test_ratio_input_is_empty_where_either_side_is():
    m = LightGBMGlobal(**{**PARAMS, "numeric_inputs": [], "categorical_inputs": [],
                          "ratio_inputs": {"lag_2y_vs_smooth": ["lag_2y", "lag_2y_smooth"]}})
    f = pd.DataFrame({"lag_2y": [1300.0, np.nan, 1000.0, 1000.0], "lag_2y_smooth": [1000.0, 1000.0, np.nan, 0.0]})
    r = m.inputs(f, {})["lag_2y_vs_smooth"]
    assert r.iloc[0] == pytest.approx(1.3) and r.iloc[1:].isna().all()


def test_components_add_up_to_the_forecast(data):
    # SHAP pushes + base value + starting point = log forecast, by driver and input by input
    _, m, f = data
    yhat = m.predict(f)["yhat"]
    by_driver, by_input = m.components(f), m.components(f, detail=True)
    assert np.allclose(by_driver["yhat"], yhat) and np.allclose(by_input["yhat"], yhat)
    assert {"anchor", "base_value", "last_year", "level", "store_effect"} <= set(by_driver.columns)
    assert set(PARAMS["numeric_inputs"]) <= set(by_input.columns)
    drivers = by_driver.drop(columns=["anchor", "base_value", "factor", "yhat"]).sum(axis=1)
    inputs = by_input.drop(columns=["anchor", "base_value", "factor", "yhat"]).sum(axis=1)
    assert np.allclose(drivers, inputs)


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
    a = LightGBMGlobal(**PARAMS).fit(clean[clean["date"] <= O], O).predict(f)["yhat"]
    b = LightGBMGlobal(**PARAMS).fit(bad[bad["date"] <= O], O).predict(f)["yhat"]
    assert np.allclose(a, b)


def test_bias_factor_must_be_set(data):
    """C7: a missing key once meant bias factor on, against the agreed off; now it stops."""
    c, _, _ = data
    with pytest.raises(KeyError, match="bias_factor"):
        LightGBMGlobal(**{k: v for k, v in PARAMS.items() if k != "bias_factor"}).fit(c[c["date"] <= O], O)
