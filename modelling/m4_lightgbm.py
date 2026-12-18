"""
modelling/m4_lightgbm.py

m4: the main model until 2026-11-13, when m5 XGBoost (modelling/m5_xgboost.py, which inherits this class) took
over. One global LightGBM per band (near, mid, far), all stores in one fit, retrained at
each forecast date. Teaching log and every decision behind it: docs/LIGHTGBM.md.

    training rows  design_matrix.training_frame (shared with m3): past month-end origins replayed,
                   inputs gated exactly as at forecast time, target days only
    target         per band (config anchor, step 5 test 2): with anchor columns, the forecast starts from
                   the first one present (A: last year's value) and the trees learn only the correction,
                   log(visits / anchor); rows without one are not trained on and go to m0. An empty
                   list means no starting point (C): the trees learn log(visits) itself, with last
                   year and the levels as inputs only
    inputs         the forecast frame's columns as they are (config): no scaling, no missing flags, no
                   interactions; categories as pandas categories, their list fixed at fit time (a value
                   never seen in training counts as empty); plus config ratio_inputs, one column divided
                   by another (step 5 test 4)
    trees          number picked by early stopping on the last holdout_days of targets before the forecast
                   date, scored by WAPE in visits; then refitted on all rows with that number
    back to visits anchor x exp(correction); without a starting point exp(trees). A per-band bias
                   factor (actual / fitted on the training rows: log runs low) is always computed as a
                   diagnostic and applied only with config bias_factor: true (step 5 test 5: off)
    components     SHAP per row (LightGBM's pred_contrib): each input's push on the log forecast,
                   grouped into m3's drivers; they add up exactly to the forecast (step 6b)

Not forecast (m0 fallback): rows without an anchor, and rows of a store with no as_of level on the
forecast date (no recent data), the same rule as m3.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluation.metrics import wape
from modelling.design_matrix import LABEL
from modelling.interface import GlobalModel
from modelling.m3_ridge import driver

TREES_WITHOUT_HOLDOUT = 100   # LightGBM's own default; only for a band with no holdout rows (tiny tests)


class LightGBMGlobal(GlobalModel):
    name = "lightgbm"

    def inputs(self, frame: pd.DataFrame, categories: dict[str, list]) -> pd.DataFrame:
        """The model's input table: numbers as float (nullable ints and flags -> NaN where empty),
        categories with the list seen in training, so the codes mean the same at fit and predict."""
        X = pd.DataFrame(index=frame.index)
        for c in self.params["numeric_inputs"]:
            X[c] = pd.to_numeric(frame[c], errors="coerce").astype(float)
        # Trees cannot divide, so a ratio the model needs is given as an input; empty where either side is,
        # which keeps the horizon gate of both columns
        for c, (num, den) in self.params.get("ratio_inputs", {}).items():
            d = pd.to_numeric(frame[den], errors="coerce").astype(float)
            X[c] = pd.to_numeric(frame[num], errors="coerce").astype(float) / d.where(d > 0)
        for c in self.params["categorical_inputs"]:
            X[c] = pd.Categorical(frame[c].astype("object"), categories=categories[c])
        return X

    def band_params(self, band: str) -> dict:
        """The library's settings for one band (m4: the same for all). Only our WAPE is tracked on the holdout."""
        return {**self.params["params"], "metric": "None", "verbose": -1}

    def _pick_trees(self, params: dict, X: pd.DataFrame, y: np.ndarray, X_hold: pd.DataFrame, y_hold: np.ndarray,
                    holdout_wape: Callable[[np.ndarray], float]) -> tuple[int, np.ndarray, dict]:
        """Grow on the early rows until the holdout WAPE stops improving. Returns the number of trees, the fitted
        values on the early rows with that many, and what to record."""
        train = lgb.Dataset(X, y, free_raw_data=False)
        probe = lgb.train(params, train, num_boost_round=self.params["max_trees"],
                          valid_sets=[lgb.Dataset(X_hold, y_hold, reference=train)],
                          feval=lambda pred, _data: ("wape", holdout_wape(pred), False),   # False: lower is better
                          callbacks=[lgb.early_stopping(self.params["patience"], verbose=False)])
        trees = probe.best_iteration
        return trees, probe.predict(X, num_iteration=trees), {"wape_holdout": probe.best_score["valid_0"]["wape"]}

    def _train(self, params: dict, X: pd.DataFrame, y: np.ndarray, trees: int) -> lgb.Booster:
        """The final fit: every row, exactly that many trees."""
        return lgb.train(params, lgb.Dataset(X, y), num_boost_round=trees)

    def _fit_band(self, rows: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
        """The two fits of one band. m5 runs this as it is, with its own band_params(), _pick_trees() and _train()."""
        start = time.time()
        base = self.anchor(rows).to_numpy()
        y = rows[LABEL].to_numpy() - base
        actual = np.exp(rows[LABEL].to_numpy())
        categories = {c: sorted(rows[c].dropna().unique()) for c in self.params["categorical_inputs"]}
        X = self.inputs(rows, categories)
        params = self.band_params(rows["band"].iloc[0])
        early = (rows["date"] <= cutoff).to_numpy()
        hold = ~early

        # 1. Number of trees: grow on the early rows, score each added tree on the holdout in visits
        trees, diag = TREES_WITHOUT_HOLDOUT, {}
        if early.any() and hold.any():
            trees, fitted_early, seen = self._pick_trees(
                params, X[early], y[early], X[hold], y[hold],
                holdout_wape=lambda pred: wape(np.exp(y[hold] + base[hold]), np.exp(pred + base[hold])))
            diag = {"wape_train_early": wape(np.exp(y[early] + base[early]), np.exp(fitted_early + base[early])),
                    "holdout_rows": int(hold.sum()), **seen}

        # 2. Refit on every row with that number of trees, then the bias factor on the same rows
        model = self._train(params, X, y, trees)
        fitted = np.exp(model.predict(X) + base)
        factor_seen = actual.sum() / fitted.sum()
        factor = factor_seen if self.params["bias_factor"] else 1.0   # required (C7): agreed off
        return {"model": model, "categories": categories, "trees": trees, "factor": factor,
                "factor_seen": factor_seen, "rows": len(rows),
                "wape_train": wape(actual, fitted * factor), "seconds": round(time.time() - start), **diag}

    def _correction(self, fitted: dict, rows: pd.DataFrame) -> np.ndarray:
        return fitted["model"].predict(self.inputs(rows, fitted["categories"]))

    def components(self, frame: pd.DataFrame, detail: bool = False) -> pd.DataFrame:
        """What each forecast is made of (log scale), per row, by SHAP: the starting point, the trees'
        average output (base_value) and each driver's push away from that average, plus the forecast:
        yhat = exp(anchor + base_value + sum of drivers) x factor. Drivers use m3's groups, so the two
        notebooks compare; detail=True gives every input on its own. Rows without an anchor get NaN."""
        parts = []
        base = self.anchor(frame)
        for band, rows in frame.groupby("band", sort=False):
            f = self.fits_.get(band)
            if f is None:
                continue
            X = self.inputs(rows, f["categories"])
            # pred_contrib: one column per input (its SHAP push) and a last one, the base value; they add up
            # to the trees' raw output for the row
            shap = f["model"].predict(X, pred_contrib=True)
            contrib = pd.DataFrame(shap[:, :-1], index=rows.index, columns=X.columns)
            out = contrib if detail else contrib.T.groupby(contrib.columns.map(driver)).sum().T
            out.insert(0, "anchor", base[rows.index])
            out["base_value"] = shap[:, -1]
            out["factor"] = f["factor"]
            out["yhat"] = np.exp(out.drop(columns="factor").sum(axis=1, skipna=False)) * f["factor"]
            parts.append(out)
        if not parts:
            return pd.DataFrame({"yhat": np.nan}, index=frame.index)
        return pd.concat(parts).reindex(frame.index)
