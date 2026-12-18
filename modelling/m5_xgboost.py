"""
modelling/m5_xgboost.py

m5: XGBoost, the swap for m4. Teaching log and every decision behind it: docs/XGBOOST.md.

m4's design as it is (Juan, 2026-11-12): the same training rows, starting point per band, inputs, two fits
(early stopping on the last holdout_days, then a refit on all rows with that number of trees), no bias factor,
fallback to m0, SHAP components. This class inherits all of it from LightGBMGlobal, _fit_band included, and
replaces only the library calls: _pick_trees (early stopping) and _train (the refit). What differs is XGBoost's own
settings (step 3):

    params          shared by every band (config)
    params_by_band  per-band overrides (config): Near and Mid depth-wise depth 8, Far leaf-wise 15 leaves;
                    the soft brake (100 rows per leaf, lambda 100) in all bands

The fitted XGBoost booster is wrapped in _Booster, which answers predict(X, pred_contrib=...) like a LightGBM
booster, so m4's predict() and components() run unchanged.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import xgboost as xgb

from modelling.m4_lightgbm import LightGBMGlobal


class _Booster:
    """An XGBoost booster cut at `trees`, with LightGBM's predict signature."""

    def __init__(self, booster: xgb.Booster, trees: int) -> None:
        self.booster = booster
        self.trees = trees

    def predict(self, X: pd.DataFrame, pred_contrib: bool = False) -> np.ndarray:
        # pred_contribs: one column per input (its SHAP push) and a last one, the base value, as LightGBM's
        d = xgb.DMatrix(X, enable_categorical=True)
        return self.booster.predict(d, iteration_range=(0, self.trees), pred_contribs=pred_contrib)


class XGBoostGlobal(LightGBMGlobal):
    name = "xgboost"

    def band_params(self, band: str) -> dict:
        p = {**self.params["params"], **self.params.get("params_by_band", {}).get(band, {})}
        # Otherwise XGBoost also tracks RMSE on the holdout and may stop on it instead of our WAPE
        return {**p, "disable_default_eval_metric": 1}

    def _matrix(self, params: dict, X: pd.DataFrame, y: np.ndarray,
                ref: xgb.QuantileDMatrix | None = None) -> xgb.QuantileDMatrix:
        # Builds the histograms (max_bin per input) directly; the holdout reuses the training bins via ref
        return xgb.QuantileDMatrix(X, y, enable_categorical=True, max_bin=params["max_bin"], ref=ref)   # required (C7)

    def _pick_trees(self, params: dict, X: pd.DataFrame, y: np.ndarray, X_hold: pd.DataFrame, y_hold: np.ndarray,
                    holdout_wape: Callable[[np.ndarray], float]) -> tuple[int, np.ndarray, dict]:
        train = self._matrix(params, X, y)
        log: dict = {}
        probe = xgb.train(params, train, num_boost_round=self.params["max_trees"],
                          evals=[(self._matrix(params, X_hold, y_hold, ref=train), "holdout")],
                          custom_metric=lambda pred, _data: ("wape", holdout_wape(pred)),
                          early_stopping_rounds=self.params["patience"], evals_result=log, verbose_eval=False)
        trees = probe.best_iteration + 1   # XGBoost counts trees from 0, LightGBM from 1
        curve = np.asarray(log["holdout"]["wape"])   # after each tree: to see where early stopping stopped
        return trees, _Booster(probe, trees).predict(X), {"wape_holdout": float(curve[trees - 1]),
                                                          "holdout_curve": curve}

    def _train(self, params: dict, X: pd.DataFrame, y: np.ndarray, trees: int) -> _Booster:
        return _Booster(xgb.train(params, self._matrix(params, X, y), num_boost_round=trees), trees)
