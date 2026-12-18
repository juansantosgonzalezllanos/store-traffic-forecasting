"""
modelling/reliability.py

Reliability ranges (plan step 7d, 2026-11-25): how far actual traffic has landed from the forecast in the backtest,
per level, grain and horizon band. Config block `reliability` in config/models.yaml.

    ratio  actual / forecast, summed over target days per (forecast date, band, level keys, period), from the model's
           backtest (production: the corrected forecast) on forecast dates from `from_forecast_date` (closer to
           production: earlier dates trained on too little history); periods with fewer than min_days days left out
    low    the (1 - coverage) / 2 quantile of the ratio, high the (1 + coverage) / 2 quantile: with coverage 0.8,
           8 of 10 past periods landed between forecast x low and forecast x high
    pooled one range per level x grain x band, the same for every entity (and every store): per-entity ranges rest on
           too few forecast dates (experiments/step7_ranges.py: learned on Apr-Oct 2025 forecast dates, the pooled
           80% ranges held 78-85% of the later dates' periods; per entity 53-84%)
Levels Total, Entity, Store; grains day, week (ISO), month (longer periods use the month range).
"""

from __future__ import annotations

import pandas as pd

LEVEL_KEYS = {"Total": [], "Entity": ["entity"], "Store": ["entity", "store"]}
GRAINS = ("day", "week", "month")


def iso_week(dates: pd.Series) -> pd.Series:
    """2026-W05: also the Excel's week label, so a week's range and its row always match."""
    iso = dates.dt.isocalendar()
    return iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)


def period_of(dates: pd.Series, grain: str) -> pd.Series:
    if grain == "day":
        return dates
    if grain == "week":
        return iso_week(dates)
    return dates.dt.strftime("%Y-%m")


def range_table(pred: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """pred: a backtest's predictions (store, forecast_date, date, band, yhat, visits, is_target).
    Returns level, grain, band, low, high (multipliers of the forecast), periods (how many past periods)."""
    p = pred[(pred["is_target"] == 1) & (pred["forecast_date"] >= pd.Timestamp(cfg["from_forecast_date"]))]
    p = p.assign(entity=p["store"].str[:4])
    lo_q, hi_q = (1 - cfg["coverage"]) / 2, (1 + cfg["coverage"]) / 2
    rows = []
    for level, keys in LEVEL_KEYS.items():
        for grain in GRAINS:
            g = p.assign(period=period_of(p["date"], grain)).groupby(
                ["forecast_date", "band"] + keys + ["period"], as_index=False).agg(
                visits=("visits", "sum"), yhat=("yhat", "sum"), days=("date", "nunique"))
            g = g[(g["days"] >= cfg["min_days"][grain]) & (g["yhat"] > 0)]
            ratio = g["visits"] / g["yhat"]
            for band, r in ratio.groupby(g["band"]):
                rows.append({"level": level, "grain": grain, "band": band, "low": round(float(r.quantile(lo_q)), 4),
                             "high": round(float(r.quantile(hi_q)), 4), "periods": len(r)})
    return pd.DataFrame(rows)


def lookup(ranges: pd.DataFrame, level: str, grain: str) -> dict[str, tuple[float, float]]:
    """band -> (low, high) for one level and grain."""
    r = ranges[(ranges["level"] == level) & (ranges["grain"] == grain)]
    return {b: (lo, hi) for b, lo, hi in zip(r["band"], r["low"], r["high"])}
