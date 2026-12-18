"""
evaluation/metrics.py

Scores backtest predictions, the same way for every model.

    Scored rows   is_target = 1 and a forecast exists. Every model falls back to seasonal-naive,
                  so the uncovered rows are the same for all models
    WAPE          sum |actual - forecast| / sum actual   (primary)
    bias          sum (forecast - actual) / sum actual   (+ = forecast too high)
    RMSE          sqrt(mean (actual - forecast)^2), in visits
    Levels        store-day as forecast; entity-day and total-day sum the scored store-days
                  first (bottom-up), per forecast date
    Fallback      pct_naive = share of scored days not forecast by the model itself
                  (source != "model"); pct_level = share forecast from the recent level
                  (level or level_country)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = {
    "store": None,
    "entity": ["forecast_date", "band", "entity", "date"],
    "total": ["forecast_date", "band", "date"],
}


def wape(actual: pd.Series | np.ndarray, forecast: pd.Series | np.ndarray) -> float:
    return float(np.abs(actual - forecast).sum() / actual.sum())


def bias(actual: pd.Series, forecast: pd.Series) -> float:
    return float((forecast - actual).sum() / actual.sum())


def rmse(actual: pd.Series, forecast: pd.Series) -> float:
    return float(np.sqrt(((actual - forecast) ** 2).mean()))


def scored(pred: pd.DataFrame) -> pd.DataFrame:
    return pred[(pred["is_target"] == 1) & pred["yhat"].notna()]


def at_level(rows: pd.DataFrame, level: str) -> pd.DataFrame:
    keys = LEVELS[level]
    if keys is None:
        return rows
    return rows.groupby(keys, observed=True)[["visits", "yhat"]].sum().reset_index()


def leaderboard_rows(pred: pd.DataFrame, run_id: str, model: str) -> pd.DataFrame:
    """One row per band x level."""
    out = []
    for band, b in pred.groupby("band", sort=False):
        targets = b[b["is_target"] == 1]
        s = scored(b)
        for level in LEVELS:
            agg = at_level(s, level)
            out.append({
                "run_id": run_id, "model": model, "band": band, "level": level,
                "wape": wape(agg["visits"], agg["yhat"]), "bias": bias(agg["visits"], agg["yhat"]),
                "rmse": rmse(agg["visits"], agg["yhat"]),
                "target_days": len(targets), "coverage": len(s) / max(len(targets), 1),
                "pct_naive": float((s["source"] != "model").mean()),
                "pct_level": float(s["source"].astype(str).str.contains("level").mean()),
                "forecast_dates": s["forecast_date"].nunique(),
            })
    order = {"near": 0, "mid": 1, "far": 2, **{lv: i for i, lv in enumerate(LEVELS)}}
    return pd.DataFrame(out).sort_values(["band", "level"], key=lambda c: c.map(order)).reset_index(drop=True)
