"""
modelling/m3_ridge.py

m3: the basic ML benchmark. One global linear model per band (near, mid, far), all stores in one fit,
retrained at each forecast date (docs/DECISIONS.md §6, 2026-10-26/30).

    anchor         the forecast starts from the band's last-year value (config: anchor, the first one
                   present; Easter-aligned, same date on 23-31 Dec), and Ridge learns only the
                   correction: target = log(visits) - log(anchor). With every coefficient at 0 the
                   forecast is m0's lag forecast, so the penalty pulls toward the floor (2026-10-30, Juan).
                   Without it, Ridge gave last year ~30% weight and took the rest from a fixed store
                   effect averaged over 2023-25, which carried the old level forward (Mid +6%)
    training rows  design_matrix.training_frame: past month-end origins replayed, inputs gated exactly
                   as at forecast time, target days only, and only rows with an anchor and a recent level
                   (the rows it forecasts). A linear model
                   cannot mix rows with and without last year: the missing flag shifts the level only,
                   so on 2025-09-30 Christmas was counted twice (Mid Oct-Dec +20-31%). The F4 profiles
                   are left out for the same reason (they exist from 2025 only)
    inputs         the forecast frame's columns, encoded inside the model only (config/models.yaml):
                       log      level-like numbers (lags, as_of levels, yoy)
                       numeric  standardised as they are
                       one-hot  store, country, weekday, holiday name, event distances, ...
                   numeric nulls -> 0 after standardising, plus a missing-flag column
                   interactions (config): category x category as one joint category (country x
                   holiday name: one effect per country), number x number as a product
    pooling        the store one-hot is shrunk by the ridge penalty toward zero (= no store-specific
                   correction), so a store with little history leans on the panel
    alpha          per band, from a grid (per training row, so its strength is the same at every
                   forecast date): fitted on targets up to holdout_days before the forecast date,
                   scored by WAPE on the rest, then refitted on all
    back to visits anchor x exp(correction) x a per-band bias factor learned on the training rows

Not forecast (m0 fallback): rows without an anchor, and rows of a store with no as_of level on the
forecast date (no recent data). Design rounds: experiments/m3_design.py.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from evaluation.metrics import wape
from modelling.design_matrix import LABEL
from modelling.interface import GlobalModel

GROUPS = {   # input -> driver shown in components() (see driver(): interactions and cal_* too)
    "lag_1y": "last_year", "lag_1y_alt": "last_year", "lag_1y_smooth": "last_year",
    "lag_1y_promo_active": "last_year", "lag_1y_promo_tier": "last_year",
    "lag_2y": "two_years", "lag_2y_alt": "two_years", "lag_2y_smooth": "two_years",
    "lag_2y_promo_active": "two_years", "lag_2y_promo_tier": "two_years",
    "as_of_last": "level", "as_of_mean_7d": "level", "as_of_mean_28d": "level", "as_of_mean_91d": "level",
    "as_of_mean_364d": "level", "as_of_tx_mean_7d": "level", "as_of_tx_mean_28d": "level",
    "as_of_yoy_28d": "trend", "as_of_yoy_91d": "trend", "as_of_yoy_364d": "trend",
    "weekday_index": "profiles", "week_index": "profiles",
    # not "store": that is the key column next to the components
    "store": "store_effect", "country": "store_effect", "location_type": "store_effect", "nsqm": "store_effect",
    "latitude": "store_effect", "longitude": "store_effect", "days_since_opening": "store_effect",
    "closes_sundays": "store_effect",
    "weekday": "calendar", "month": "calendar", "school_holiday": "calendar",
    # m4 and m5 only (they use driver() too)
    "iso_week": "calendar", "day_of_year": "calendar", "lag_2y_vs_smooth": "two_years",
    "is_public_holiday": "holidays", "is_regional_holiday": "holidays", "holiday_name": "holidays",
    "day_before_holiday": "holidays", "day_after_holiday": "holidays", "bridge_day": "holidays",
    "shopping_event": "holidays",
    "days_to_easter": "events", "days_to_christmas": "events", "days_to_black_friday": "events",
    "promo_active": "promotions", "promo_tier": "promotions", "promo_offer": "promotions",
    "h": "horizon",
}


def driver(col: str) -> str:
    """The driver an input belongs to. An interaction counts under its second part (country x holiday
    name is a holiday effect, per country); last year's calendar is its own driver."""
    if "*" in col:
        return driver(col.split("*")[1])
    if col.startswith(("cal_1y_", "cal_2y_")):
        return "last_year_calendar"
    return GROUPS.get(col, "other")


def safe_log(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x > 0, np.log(x), np.nan)


def prepare(frame: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Plain dtypes for the encoder: numbers as float (nullable ints -> NaN), categories as text ("none" for null)."""
    out = pd.DataFrame(index=frame.index)
    for c in numeric:
        out[c] = pd.to_numeric(frame[c], errors="coerce").astype(float)
    for c in categorical:
        out[c] = frame[c].astype("object").where(frame[c].notna(), "none").astype(str)
    return out


def encoder(log_cols: list[str], num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """One transformer per input, named after it, so every encoded column traces back to its input."""
    def numeric(log: bool) -> Pipeline:
        steps = [("log", FunctionTransformer(safe_log, feature_names_out="one-to-one"))] if log else []
        return Pipeline([*steps, ("scale", StandardScaler()),
                         ("fill", SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True,
                                                keep_empty_features=True))])
    parts = [(c, numeric(True), [c]) for c in log_cols] + [(c, numeric(False), [c]) for c in num_cols]
    parts += [(c, OneHotEncoder(handle_unknown="ignore"), [c]) for c in cat_cols]
    return ColumnTransformer(parts, sparse_threshold=1.0)


class RidgeGlobal(GlobalModel):
    name = "ridge"

    def _pairs(self) -> list[tuple[str, str]]:
        return [tuple(p) for p in self.params.get("interactions", [])]

    def _cols(self) -> tuple[list[str], list[str], list[str]]:
        """Encoder column lists; an interaction joins the list of its parts (number x number, or category x
        category)."""
        p = self.params
        log_cols, num_cols, cat_cols = p["log_inputs"], list(p["numeric_inputs"]), list(p["categorical_inputs"])
        numbers = set(p["log_inputs"]) | set(p["numeric_inputs"])
        for a, b in self._pairs():
            both_cat = {a, b} <= set(p["categorical_inputs"])
            if not (both_cat or {a, b} <= numbers):
                raise ValueError(f"interaction {a} x {b}: both parts must be categorical, or both numeric inputs")
            (cat_cols if both_cat else num_cols).append(f"{a}*{b}")
        return log_cols, num_cols, cat_cols

    def _prepared(self, frame: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        X = prepare(frame, p["log_inputs"] + p["numeric_inputs"], p["categorical_inputs"])
        for a, b in self._pairs():
            if a in p["categorical_inputs"]:
                X[f"{a}*{b}"] = X[a] + "|" + X[b]
            else:   # on the scale the model sees them: log for level-like inputs
                va, vb = (safe_log(X[c]) if c in p["log_inputs"] else X[c].to_numpy() for c in (a, b))
                X[f"{a}*{b}"] = va * vb
        return X

    def _matrix(self, frame: pd.DataFrame, enc: ColumnTransformer, fit: bool = False):
        X = self._prepared(frame)
        # An input can be empty in a band (lag_1y in far, by construction): it becomes all 0 + its flag
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return enc.fit_transform(X) if fit else enc.transform(X)

    def _fit_band(self, rows: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
        base = self.anchor(rows).to_numpy()
        y = rows[LABEL].to_numpy() - base
        early = (rows["date"] <= cutoff).to_numpy()
        alphas = self.params.get("alphas", [1e-3])
        scores = {}
        if early.any() and (~early).any() and len(alphas) > 1:
            enc = encoder(*self._cols())
            X_early = self._matrix(rows[early], enc, fit=True)
            X_late = self._matrix(rows[~early], enc)
            for a in alphas:
                m = Ridge(alpha=a * early.sum()).fit(X_early, y[early])
                scores[a] = wape(np.exp(y[~early] + base[~early]), np.exp(m.predict(X_late) + base[~early]))
        # No holdout to choose on: the strongest penalty, i.e. closest to last year (m0)
        alpha = min(scores, key=scores.get) if scores else max(alphas)
        enc = encoder(*self._cols())
        X = self._matrix(rows, enc, fit=True)
        model = Ridge(alpha=alpha * len(rows)).fit(X, y)
        factor = np.exp(rows[LABEL]).sum() / np.exp(model.predict(X) + base).sum()
        return {"encoder": enc, "model": model, "alpha": alpha, "factor": factor, "scores": scores,
                "rows": len(rows)}

    def _correction(self, fitted: dict, rows: pd.DataFrame) -> np.ndarray:
        # The same sum as components(), without spelling out every input (that matrix is dense and large)
        return fitted["model"].predict(self._matrix(rows, fitted["encoder"]))

    def components(self, frame: pd.DataFrame, detail: bool = False) -> pd.DataFrame:
        """The anchor and each driver's correction (log scale) for every row, plus the forecast:
        yhat = exp(anchor + intercept + sum of drivers) x factor. detail=True gives every input on its own.
        A correction is coefficient x encoded value, so it is measured from the training average
        (an input at its average contributes 0). Rows without an anchor get NaN."""
        parts = []
        base = self.anchor(frame)
        for band, rows in frame.groupby("band", sort=False):
            f = self.fits_.get(band)
            if f is None:
                continue
            X = self._matrix(rows, f["encoder"]).tocsr()
            contrib = pd.DataFrame(X.multiply(f["model"].coef_).toarray(), index=rows.index,
                                   columns=f["encoder"].get_feature_names_out())
            inputs = contrib.columns.str.split("__").str[0]
            out = contrib.T.groupby(inputs if detail else inputs.map(driver)).sum().T
            out.insert(0, "anchor", base[rows.index])
            out["intercept"] = f["model"].intercept_
            out["factor"] = f["factor"]
            out["yhat"] = np.exp(out.drop(columns="factor").sum(axis=1, skipna=False)) * f["factor"]
            parts.append(out)
        if not parts:
            return pd.DataFrame({"yhat": np.nan}, index=frame.index)
        return pd.concat(parts).reindex(frame.index)
