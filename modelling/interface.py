"""
modelling/interface.py

The one interface every model follows, so the backtest can run any of them the same way.

    fit(history, forecast_date)   history = canonical rows dated <= forecast_date (nothing later)
    predict(frame)                frame = design_matrix.forecast_frame(...): one row per store x
                                  target date, inputs already gated for that row's horizon.
                                  Returns the frame's index with two columns:
                                      yhat    forecast visits; NaN where the model cannot forecast
                                              (the backtest then falls back to seasonal-naive)
                                      source  what the forecast is based on ("model" for most models)
    save(path) / load(path)       pickle
    components(...)               optional, for the model's explainer notebook only: the forecast split into its
                                  parts, adding up to yhat. Its arguments follow the model (m1: a store; m2-m5: a
                                  frame and detail), so the pipeline never calls it (review fix D6, 2026-12-14)

GlobalModel: what m3 Ridge, m4 LightGBM and m5 XGBoost do the same way (review fix F4, 2026-12-16): one fit per band on
all stores together, on past forecasts replayed, from the band's last-year value. A model adds its own _fit_band() (how
it learns) and _correction() (what it has learned says for new rows).
"""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from modelling.design_matrix import training_frame

# The store's recent level on the forecast date; a store with none of them is left to seasonal-naive
LEVEL_COLS = ["as_of_mean_7d", "as_of_mean_28d", "as_of_mean_91d", "as_of_mean_364d"]


def as_prediction(yhat: np.ndarray | pd.Series, index: pd.Index) -> pd.DataFrame:
    """What predict() returns: yhat, and source = "model" where there is a forecast (empty where there is none)."""
    out = pd.DataFrame({"yhat": np.asarray(yhat, dtype=float)}, index=index)
    out["source"] = np.where(out["yhat"].notna(), "model", pd.NA)
    return out


class ForecastModel(ABC):
    name: str = ""

    def __init__(self, **params) -> None:
        self.params = params

    @abstractmethod
    def fit(self, history: pd.DataFrame, forecast_date: pd.Timestamp) -> ForecastModel:
        ...

    @abstractmethod
    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        ...

    def components(self, *args, **kwargs) -> pd.DataFrame:
        """The forecast split into its parts (explainer notebooks only; arguments per model, see the docstring)."""
        raise NotImplementedError(f"{type(self).__name__} has no components()")

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> ForecastModel:
        with open(path, "rb") as f:
            return pickle.load(f)


class GlobalModel(ForecastModel):
    """One model per band (near, mid, far), all stores in one fit, retrained at each forecast date:
    forecast = exp(anchor + correction) x factor. The anchor is the band's last-year value, the correction is what the
    model learned, the factor its bias correction."""
    needs_bands = True   # backtest.make_model passes the band edges: training_frame needs them

    @abstractmethod
    def _fit_band(self, rows: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
        """One band's fit, with at least "factor" and what _correction() needs. cutoff: the last day before the
        holdout."""

    @abstractmethod
    def _correction(self, fitted: dict, rows: pd.DataFrame) -> np.ndarray:
        """The learned correction (log scale) for each row of one band; fitted = what _fit_band returned."""

    def anchor(self, frame: pd.DataFrame) -> pd.Series:
        """log of the band's last-year value (the first of config anchor present); NaN where none is.
        0 for every row of a band with an empty list (no starting point)."""
        out = pd.Series(np.nan, index=frame.index)
        for band, cols in self.params["anchor"].items():
            rows = frame["band"] == band
            if not cols:
                out[rows] = 0.0
                continue
            first = frame.loc[rows, cols].astype(float).bfill(axis=1).iloc[:, 0]
            out[rows] = np.log(first.where(first > 0))
        return out

    def _trainable(self, train: pd.DataFrame) -> pd.Series:
        """The rows the model learns from, the same ones predict() forecasts: a starting point and a recent level on
        the origin (m3 too since 2026-12-16)."""
        return self.anchor(train).notna() & train[LEVEL_COLS].notna().any(axis=1)

    def fit(self, history: pd.DataFrame, forecast_date: pd.Timestamp) -> GlobalModel:
        o = pd.Timestamp(forecast_date)
        train = training_frame(history, o, self.params["bands"], freq=self.params.get("origin_freq", "ME"))
        train = train[self._trainable(train)]
        cutoff = o - pd.Timedelta(days=self.params.get("holdout_days", 91))
        self.forecast_date_ = o
        self.fits_ = {band: self._fit_band(rows, cutoff) for band, rows in train.groupby("band", sort=False)}
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        yhat = pd.Series(np.nan, index=frame.index)
        base = self.anchor(frame)
        for band, rows in frame.groupby("band", sort=False):
            f = self.fits_.get(band)
            if f is not None:
                yhat[rows.index] = np.exp(self._correction(f, rows) + base[rows.index]) * f["factor"]
        return as_prediction(yhat.where(frame[LEVEL_COLS].notna().any(axis=1)), frame.index)
