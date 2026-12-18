"""
tests/test_combine.py

The production combination: which forecast each band and type of day takes (Near/Mid m5, m5/m2 on Easter and
public holidays; Far m5/m2/m3 thirds), gaps filled by seasonal-naive before averaging, and the backtest from saved
runs equal to predict().
"""
import numpy as np
import pandas as pd
import pytest
import yaml

from modelling.backtest import load_config, make_model
from modelling.combine import Combination
from modelling.design_matrix import KEYS
from modelling.interface import ForecastModel

HALF = {"xgboost": 0.5, "arima_fourier": 0.5}
RECIPE = {"members": ["xgboost", "arima_fourier", "ridge"],
          "weights": {"near": HALF, "mid": HALF, "far": {"xgboost": 1 / 3, "arima_fourier": 1 / 3, "ridge": 1 / 3}},
          "blend_on": {"near": ["easter", "public_holiday"], "mid": ["easter", "public_holiday"], "far": "all"}}


class Const(ForecastModel):
    """A member that forecasts one value, and nothing (NaN) for the stores in `gaps`."""

    def __init__(self, value: float, gaps: tuple[str, ...] = (), source: str = "model") -> None:
        super().__init__()
        self.value, self.gaps, self.source = value, gaps, source

    def fit(self, history, forecast_date):
        return self

    def predict(self, frame):
        gap = frame["store"].isin(self.gaps)
        return pd.DataFrame({"yhat": np.where(gap, np.nan, self.value),
                             "source": np.where(gap, None, self.source)}, index=frame.index)


def frame() -> pd.DataFrame:
    """One row per case: (band, days_to_easter, is_public_holiday, store)."""
    cases = [("near", 30, 0, "A"), ("near", 30, 1, "A"), ("near", 7, 0, "A"), ("near", -8, 0, "A"),
             ("mid", 30, 1, "A"), ("mid", 0, 0, "A"), ("mid", 30, 0, "A"), ("far", 30, 0, "A"),
             ("near", 30, 1, "B"), ("near", 30, 0, "C"), ("near", np.nan, np.nan, "A"), ("near", 30, 1, "D"),
             ("far", 30, 0, "D")]
    f = pd.DataFrame(cases, columns=["band", "days_to_easter", "is_public_holiday", "store"])
    f["entity"], f["forecast_date"] = "GB01", pd.Timestamp("2025-09-30")
    f["date"] = pd.Timestamp("2025-10-01") + pd.to_timedelta(np.arange(len(f)), unit="D")
    f["h"] = (f["date"] - f["forecast_date"]).dt.days
    return f


def model(m5_gaps=(), m2_gaps=(), m3_gaps=()) -> Combination:
    c = Combination(**RECIPE)
    c.members_ = {"xgboost": Const(100.0, m5_gaps), "arima_fourier": Const(200.0, m2_gaps),
                  "ridge": Const(300.0, m3_gaps)}
    c.fallback_ = Const(50.0, source="lag_1y")   # seasonal-naive names its basis; with_fallback adds "naive:"
    return c


def test_each_band_and_day_type_takes_its_forecast():
    out = model().predict(frame())
    # near/mid: m5 on ordinary days, the m5/m2 average on holidays and within 7 days of Easter (m3 has no weight);
    # far: always the thirds
    assert out["yhat"].tolist()[:8] == pytest.approx([100, 150, 150, 100, 150, 150, 100, 200])
    assert out["rule"].tolist()[:8] == ["main", "blend", "blend", "main", "blend", "blend", "main", "blend"]
    assert out.loc[10, "yhat"] == 100   # no calendar facts: an ordinary day
    assert (out["source"].iloc[:8] == "model").all()
    assert out[["yhat_xgboost", "yhat_arima_fourier", "yhat_ridge"]].iloc[0].tolist() == [100, 200, 300]


def test_christmas_holidays_stay_with_the_main_model():
    f = frame().iloc[[1, 4, 7]].reset_index(drop=True)   # a near and a mid holiday, a far ordinary day
    f["date"] = pd.Timestamp("2025-12-26")
    assert model().predict(f)["yhat"].tolist() == pytest.approx([100, 100, 200])


def test_member_gaps_are_filled_by_seasonal_naive_before_averaging():
    out = model(m5_gaps=("C",), m2_gaps=("B",)).predict(frame())
    # B on a holiday: m2 has no forecast -> last year's 50 for its half
    assert out.loc[8, "yhat"] == pytest.approx(0.5 * 100 + 0.5 * 50) and out.loc[8, "source"] == "part_naive"
    # C on an ordinary day: m5 has no forecast -> seasonal-naive, named as such
    assert out.loc[9, "yhat"] == 50 and out.loc[9, "source"] == "naive:lag_1y"


def test_a_member_without_weight_does_not_count_in_the_source():
    out = model(m3_gaps=("D",)).predict(frame())
    # D near holiday: m3 fell back but has no weight in near, so the row is still the models' own
    assert out.loc[11, "yhat"] == 150 and out.loc[11, "source"] == "model"
    # D far: m3 fell back and has a third -> last year's 50 for its share
    assert out.loc[12, "yhat"] == pytest.approx((100 + 200 + 50) / 3) and out.loc[12, "source"] == "part_naive"


def test_a_member_with_no_forecast_at_all_leaves_the_blend_to_the_others():
    c = Combination(**RECIPE)
    f = frame().iloc[[1, 0, 7]].reset_index(drop=True)   # a near holiday (blend), an ordinary day (main), far
    preds = {"xgboost": pd.DataFrame({"yhat": [100.0, np.nan, 100.0], "source": ["model", None, "model"]}),
             "arima_fourier": pd.DataFrame({"yhat": [np.nan, 200.0, np.nan], "source": [None, "model", None]}),
             "ridge": pd.DataFrame({"yhat": [300.0, 300.0, 400.0], "source": ["model"] * 3})}
    out = c.combine(preds, f)
    assert out.loc[0, "yhat"] == 100 and out.loc[0, "source"] == "part_naive"   # m3 has no near weight
    assert np.isnan(out.loc[1, "yhat"])   # the main model has nothing: the backtest's own fallback gets the row
    assert out.loc[2, "yhat"] == pytest.approx(250)   # far: m5 and m3 share m2's third


def test_bad_recipes_are_refused():
    bad = [{"weights": {**RECIPE["weights"], "near": {"xgboost": 0.5, "arima_fourier": 0.6}}},   # sum != 1
           {"weights": {**RECIPE["weights"], "far": {"xgboost": 0.5, "lightgbm": 0.5}}},          # not a member
           {"weights": {"near": HALF, "mid": HALF}},                                    # far blends, no weights
           {"weights": {**RECIPE["weights"], "near": {"xgboost": 1.5, "arima_fourier": -0.5}}},   # negative
           {"blend_on": {"near": ["christmas"]}}]
    for change in bad:
        with pytest.raises(ValueError):
            Combination(**{**RECIPE, **change})


def test_the_config_block_builds_the_production_recipe():
    m = make_model("production", load_config())
    assert isinstance(m, Combination) and m.members == RECIPE["members"] and m.config is not None
    assert m.blend_on == RECIPE["blend_on"] and m.easter_window == 7
    assert m.weights["near"] == HALF and m.weights["mid"] == HALF
    assert m.weights["far"] == pytest.approx(RECIPE["weights"]["far"])


def test_saved_runs_give_what_predict_gives(tmp_path):
    f = frame()
    c = model(m5_gaps=("C",), m2_gaps=("B",), m3_gaps=("D",))
    expected = c.predict(f)
    naive = c.fallback_.predict(f)
    from modelling.backtest import with_fallback
    truth = pd.DataFrame({"visits": np.arange(len(f), dtype=float), "is_target": 1.0})
    dirs = {}
    for name, member in c.members_.items():
        d = tmp_path / name
        d.mkdir()
        run = f[KEYS].join(with_fallback(member.predict(f), naive)).join(truth)
        run.sample(frac=1, random_state=0).to_parquet(d / "predictions.parquet")   # row order must not matter
        (d / "run.yaml").write_text(yaml.safe_dump({"data_end": "2025-12-31"}))
        dirs[name] = d
    out, end = Combination(**RECIPE).combine_saved_runs(dirs, f[["store", "date", "days_to_easter",
                                                                 "is_public_holiday"]])
    got = f[KEYS].merge(out, on=KEYS)
    assert end == "2025-12-31" and len(got) == len(f)
    np.testing.assert_allclose(got["yhat"], expected["yhat"])
    assert got["source"].tolist() == expected["source"].tolist()
    assert got["visits"].tolist() == truth["visits"].tolist()


def test_saved_runs_must_cover_the_same_rows(tmp_path):
    f = frame()
    for name, rows in [("xgboost", f), ("arima_fourier", f), ("ridge", f.iloc[:-1])]:
        d = tmp_path / name
        d.mkdir()
        rows[KEYS].assign(yhat=1.0, source="model", visits=1.0, is_target=1.0).to_parquet(d / "predictions.parquet")
        (d / "run.yaml").write_text(yaml.safe_dump({"data_end": "2025-12-31"}))
    with pytest.raises(ValueError):
        Combination(**RECIPE).combine_saved_runs({n: tmp_path / n for n in RECIPE["members"]},
                                                 f[["store", "date", "days_to_easter", "is_public_holiday"]])


def test_save_and_load_keep_the_recipe(tmp_path):
    c = model()
    c.save(tmp_path / "m.pkl")
    back = ForecastModel.load(tmp_path / "m.pkl")
    pd.testing.assert_frame_equal(back.predict(frame()), c.predict(frame()))
