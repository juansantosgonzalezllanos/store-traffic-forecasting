"""
modelling/design_matrix.py

The only code that turns canonical rows into model inputs. It applies the contract in
data/canonical/build_canonical.py for a forecast made on day o for target day d, h = d - o:

    never inputs   visits, visits_raw, visits_out_raw, transactions, state, state_reason,
                   is_target, qflag_* (same-day facts)
    lag_1y*        only when lag_1y_age >= h (lag_1y_alt: age + 7 >= h; lag_1y_smooth: age - 14 >= h); else null
    lag_2y*        only when lag_2y_age >= h (lag_2y_smooth: age - 14 >= h); else null
    cal_1y_*/2y_*  last year's calendar (F2): known in advance, used as they are
    F4 profiles    the band's version, renamed to weekday_index / week_index
    as_of_*, closes_sundays   taken from the store's row on the forecast date, never the target row
    the rest       calendar, store facts, promotions: known in advance, used as they are
                   (except the raw-date HELPERS below)

Each model then picks the columns it needs (config/models.yaml). The global models (m3-m5) learn
from training_frame: the same frames replayed on past origins, so training inputs follow the same rules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.feature_engineering.f5_lags import ALT_SHIFT_DAYS, SMOOTH_WEEKS

NEVER_INPUTS = ["visits", "visits_raw", "visits_out_raw", "transactions", "state", "state_reason", "is_target"]
NEVER_INPUT_PREFIXES = ("qflag_",)
# Kept out of the inputs: raw dates and duplicates of other columns (entity = country here)
HELPERS = ["opening_date", "aligned_date_1y", "aligned_date_2y"]
KEYS = ["store", "entity", "date", "forecast_date", "h", "band"]
LABEL = "log_visits"   # added by training_frame only

AGE_COLS = ["lag_1y_age", "lag_2y_age"]
# Column prefix: (age column, extra age). Longest prefix first, so lag_1y_alt is not read as lag_1y
# The extra ages come from how F5 builds each lag (one definition, C8): _alt is ALT_SHIFT_DAYS older, _smooth's
# newest day is SMOOTH_WEEKS weeks younger than the aligned day
SMOOTH_AGE = -7 * SMOOTH_WEEKS
LAG_RULES = {
    "lag_1y_alt": ("lag_1y_age", ALT_SHIFT_DAYS),
    "lag_1y_smooth": ("lag_1y_age", SMOOTH_AGE),
    "lag_1y": ("lag_1y_age", 0),   # lag_1y, lag_1y_promo_*
    "lag_2y_smooth": ("lag_2y_age", SMOOTH_AGE),
    "lag_2y": ("lag_2y_age", 0),   # lag_2y, lag_2y_alt, lag_2y_promo_*: the contract allows no +7 here
}
PROFILES = ["weekday_index", "week_index"]
AS_OF_PREFIX = "as_of_"
AS_OF_COLS = ["closes_sundays"]   # what the store does lately, known only up to the forecast date (C5)


def is_band_profile(col: str) -> bool:
    return any(col.startswith(f"{p}_") for p in PROFILES)


def is_input(col: str) -> bool:
    """A canonical column that enters the frame as it is (keys and band profiles are added separately)."""
    return not (col in NEVER_INPUTS or col.startswith(NEVER_INPUT_PREFIXES) or col in HELPERS
                or col in AGE_COLS or col in KEYS or is_band_profile(col))


def band_of(h: pd.Series, bands: dict[str, list[int]]) -> pd.Series:
    out = pd.Series(pd.NA, index=h.index, dtype="object")
    for name, (lo, hi) in bands.items():
        out[(h >= lo) & (h <= hi)] = name
    return out


def gate_lags(frame: pd.DataFrame) -> pd.DataFrame:
    """Null every lag whose source day was not yet known on the forecast date."""
    out = frame.copy()
    lag_cols = [c for c in out.columns if c.startswith("lag_") and c not in AGE_COLS]
    for col in lag_cols:
        prefix = next((p for p in LAG_RULES if col.startswith(p)), None)
        if prefix is None:   # a new lag family must get its own gate rule, never pass ungated
            raise ValueError(f"{col}: no gate rule in design_matrix.LAG_RULES")
        age_col, extra = LAG_RULES[prefix]
        known = (out[age_col].astype("float") + extra >= out["h"]).fillna(False).astype(bool)
        out[col] = out[col].where(known)
    return out


def pick_profiles(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the F4 version valid for each row's band, under one name."""
    out = frame.copy()
    for p in PROFILES:
        out[p] = float("nan")
        for band in out["band"].dropna().unique():
            rows = out["band"] == band
            out.loc[rows, p] = out.loc[rows, f"{p}_{band}"]
    return out.drop(columns=[c for c in out.columns if is_band_profile(c)])


def as_of_from_forecast_date(frame: pd.DataFrame, canonical: pd.DataFrame, forecast_date: pd.Timestamp) -> pd.DataFrame:
    """Replace as_of_* and AS_OF_COLS with what was known on the forecast date (the target row's values come later)."""
    cols = [c for c in canonical.columns if c.startswith(AS_OF_PREFIX) or c in AS_OF_COLS]
    origin = canonical.loc[canonical["date"] == forecast_date, ["store", *cols]]
    return frame.drop(columns=cols).merge(origin, on="store", how="left")


def forecast_frame(canonical: pd.DataFrame, forecast_date: pd.Timestamp, bands: dict[str, list[int]],
                   stores: list[str], last_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Every (store, target date) the forecast made on forecast_date covers, with its inputs."""
    o = pd.Timestamp(forecast_date)
    end = o + pd.Timedelta(days=max(hi for _, hi in bands.values()))
    if last_date is not None:
        end = min(end, pd.Timestamp(last_date))
    rows = canonical[(canonical["date"] > o) & (canonical["date"] <= end) & canonical["store"].isin(stores)]
    keep = ["store", "entity", "date", *AGE_COLS,
            *[c for c in canonical.columns if is_band_profile(c)],
            *[c for c in canonical.columns if is_input(c)]]
    frame = rows[keep].copy()
    frame.insert(3, "forecast_date", o)
    frame.insert(4, "h", (frame["date"] - o).dt.days)
    frame.insert(5, "band", band_of(frame["h"], bands))
    frame = gate_lags(frame)
    frame = pick_profiles(frame)
    frame = as_of_from_forecast_date(frame, canonical, o)
    return frame.drop(columns=AGE_COLS).reset_index(drop=True)


def training_frame(history: pd.DataFrame, forecast_date: pd.Timestamp, bands: dict[str, list[int]],
                   freq: str = "ME") -> pd.DataFrame:
    """Past forecasts replayed, for the global models (m3-m5): on each origin before forecast_date
    (month-ends by default), the forecast frame that origin would have had, cut at forecast_date and
    kept on target days, with the label log_visits. Built with forecast_frame, so every input is
    gated exactly as at forecast time."""
    o = pd.Timestamp(forecast_date)
    history = history[history["date"] <= o]
    truth = history.loc[(history["is_target"] == 1) & history["visits"].notna(), ["store", "date", "visits"]]
    parts = []
    for origin in pd.date_range(history["date"].min(), o - pd.Timedelta(days=1), freq=freq):
        # Stores known on the origin, the same rule as the backtest (a target day by then)
        stores = sorted(truth.loc[truth["date"] <= origin, "store"].unique())
        if stores:
            frame = forecast_frame(history, origin, bands, stores, last_date=o)
            parts.append(frame.merge(truth, on=["store", "date"], how="inner"))
    if not parts:
        raise ValueError(f"No origin with a known store before {o.date()}: nothing to train on")
    out = pd.concat(parts, ignore_index=True)
    out["log_visits"] = np.log(out.pop("visits"))
    return out
