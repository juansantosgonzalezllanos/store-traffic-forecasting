"""
data/feature_engineering/f5_lags.py

F5 lags: the store's level and recent momentum (F4 is shape), on F3's store x
date grid. Writes processed/features/lags.parquet and a manifest row.

    python data/feature_engineering/f5_lags.py

Two families (decided 2026-10-21, docs/DECISIONS.md). Each training row at the model
stage is (store, forecast date o, target date d), horizon h = d - o:

    lag_*    joined on the TARGET date d: clean visits on the comparable day before d
        lag_1y      F2 aligned_date_1y: d - 364 (same weekday); within +-28 days of Easter
                    the same distance to last year's Easter; on 23-31 Dec the same calendar date
        lag_1y_alt  aligned_date_1y - 7 (the 371-day fallback)
        lag_2y, lag_2y_alt   the same from aligned_date_2y (Far band)
        lag_1y_smooth, lag_2y_smooth   median of the aligned day and the same weekday 1 and 2
                    weeks before and after it (at least 3 of the 5 clean). Added 2026-10-30 (Juan):
                    one day last year is noisy (m3 no better than m0 on normal days). Next to the
                    raw lags, never instead: the median ignores one special day, so it is last
                    year's normal level, and the raw lag keeps the event. Centred, so it does not
                    run low in a rising season; its newest day is 14 days younger than the aligned
                    day, so it may be used only when age - 14 >= h
        lag_1y_age, lag_2y_age   d - source day. Around Easter the aligned day can be
                    closer than 364 days, and on 23-31 Dec it is 365-366 days back, so a lag
                    may be used only when age >= h (the _alt versions are 7 days older)
    as_of_*  joined on the FORECAST date o: what was known about the store that day
        as_of_last                clean visits on o
        as_of_mean_7d/28d/91d/364d  mean of clean visits in the window ending on o
                                    (minimum clean days 4 / 14 / 45 / 180)
        as_of_tx_mean_7d/28d      mean transactions over every traded day with
                                  transactions (also days whose visits were nulled:
                                  that is when they are most useful), except F1 disruption
                                  days (strike, storm, flood): minimum 4 / 14
        as_of_yoy_28d/91d/364d    store trend: as_of_mean_Wd on o / the same mean 364 days
                                  earlier (same weekdays). Three speeds, so the model learns
                                  from history how much a short dip persists at each horizon
                                  (that is the damping); capped at 0.5-2.0 so a broken window
                                  cannot dominate. Added 2026-10-21 (Juan): trend is a
                                  feature; the model stage still tests whether it helps
Only clean target days (F1 is_target = 1) feed the visit columns. Empty where the
source is empty or the window too thin; never filled in.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.io import append_manifest, feature_path  # noqa: E402

FEATURE = "lags"
CADENCE = "daily, with each traffic extract (after F1, F2, F3)"

VISIT_WINDOWS = {7: 4, 28: 14, 91: 45, 364: 180}   # window days: minimum clean days
TX_WINDOWS = {7: 4, 28: 14}
YOY_WINDOWS = [28, 91, 364]
YOY_SHIFT_DAYS = 364
YOY_CAP = (0.5, 2.0)
ALT_SHIFT_DAYS = 7
SMOOTH_WEEKS = 2       # the aligned day +- 1 and 2 weeks, same weekday: 5 days
SMOOTH_MIN_DAYS = 3    # clean days needed of the 5

OUTPUT_COLS = ["store", "date",
               "lag_1y", "lag_1y_alt", "lag_1y_smooth", "lag_1y_age",
               "lag_2y", "lag_2y_alt", "lag_2y_smooth", "lag_2y_age",
               "as_of_last", *[f"as_of_mean_{w}d" for w in VISIT_WINDOWS], *[f"as_of_tx_mean_{w}d" for w in TX_WINDOWS],
               *[f"as_of_yoy_{w}d" for w in YOY_WINDOWS]]


# ── seasonal lags (target date) ───────────────────────────────────────────────

def seasonal_lags(grid: pd.DataFrame, f1: pd.DataFrame, aligned: pd.DataFrame) -> pd.DataFrame:
    clean = f1.loc[f1["is_target"] == 1, ["store", "date", "visits"]]
    out = grid[["store", "date", "country"]].merge(aligned, on=["country", "date"], how="left")
    weeks = range(-SMOOTH_WEEKS, SMOOTH_WEEKS + 1)
    for k in ("1y", "2y"):
        shifts = [(f"lag_{k}", 0), (f"lag_{k}_alt", ALT_SHIFT_DAYS), *[(f"_w{w}", -7 * w) for w in weeks if w]]
        for name, shift in shifts:
            out["_src"] = out[f"aligned_date_{k}"] - pd.Timedelta(days=shift)
            look = clean.rename(columns={"date": "_src", "visits": name})
            out = out.merge(look, on=["store", "_src"], how="left").drop(columns="_src")
        window = out[[f"lag_{k}", *[f"_w{w}" for w in weeks if w]]]
        out[f"lag_{k}_smooth"] = window.median(axis=1).where(window.notna().sum(axis=1) >= SMOOTH_MIN_DAYS)
        out = out.drop(columns=[f"_w{w}" for w in weeks if w])
        out[f"lag_{k}_age"] = (out["date"] - out[f"aligned_date_{k}"]).dt.days.astype("Int16")
    return out


# ── recent state (forecast date) ──────────────────────────────────────────────

def rolling_mean(values: pd.Series, store: pd.Series, window: int, min_count: int) -> pd.Series:
    # F1 has one row per store per calendar day, so a row window equals a day window
    return values.groupby(store).transform(lambda s: s.rolling(window, min_periods=min_count).mean())


def recent_state(f1: pd.DataFrame) -> pd.DataFrame:
    f1 = f1.sort_values(["store", "date"]).reset_index(drop=True)
    gaps = f1.groupby("store")["date"].diff().dt.days.dropna()
    if (gaps != 1).any():
        raise ValueError("F1 must have one row per store per consecutive day")
    visits = f1["visits"].where(f1["is_target"] == 1)
    traded = f1["state"] == "traded"
    if "state_reason" in f1:   # a disrupted day's transactions are as unusual as its visits (2026-11-20)
        traded &= f1["state_reason"] != "disruption"
    tx = f1["transactions"].where(traded)
    s = f1[["store", "date"]].copy()
    s["as_of_last"] = visits
    for w, m in VISIT_WINDOWS.items():
        s[f"as_of_mean_{w}d"] = rolling_mean(visits, f1["store"], w, m)
    for w, m in TX_WINDOWS.items():
        s[f"as_of_tx_mean_{w}d"] = rolling_mean(tx, f1["store"], w, m)
    for w in YOY_WINDOWS:
        now = s[f"as_of_mean_{w}d"]
        year_ago = now.groupby(s["store"]).shift(YOY_SHIFT_DAYS)
        s[f"as_of_yoy_{w}d"] = (now / year_ago).clip(*YOY_CAP)
    return s


def build_lags(f1: pd.DataFrame, f2: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    aligned = f2[["country", "date", "aligned_date_1y", "aligned_date_2y"]]
    out = seasonal_lags(grid, f1, aligned).merge(recent_state(f1), on=["store", "date"], how="left")
    return out[OUTPUT_COLS].sort_values(["store", "date"]).reset_index(drop=True)


# ── reporting ─────────────────────────────────────────────────────────────────

def summarise(df: pd.DataFrame, last_data_day: pd.Timestamp) -> None:
    print(f"Rows: {len(df):,} | stores: {df['store'].nunique()} | "
          f"{df['date'].min().date()} to {df['date'].max().date()}\n")
    cols = [c for c in OUTPUT_COLS[2:] if not c.endswith("_age")]
    print("Share of rows with a value, by year:")
    coverage = df.groupby(df["date"].dt.year)[cols].apply(lambda g: g.notna().mean())
    print(coverage.map("{:.0%}".format).T.to_string(), "\n")
    hist = df[(df["date"] >= "2025-01-01") & (df["date"] <= last_data_day)]
    cov = hist.groupby("store")["lag_1y"].apply(lambda s: s.notna().mean()).sort_values()
    print("lag_1y coverage per store, 2025-01-01 to last data day (backlog g), lowest 12:")
    print(cov.head(12).map("{:.0%}".format).to_string())
    ages = df["lag_1y_age"].dropna()
    print(f"\nlag_1y_age: min {ages.min()}, max {ages.max()}, share of rows != 364: {(ages != 364).mean():.1%}")


def main() -> None:
    f1 = pd.read_parquet(feature_path("operational_clean"),
                         columns=["store", "date", "visits", "transactions", "state", "state_reason", "is_target"])
    f2 = pd.read_parquet(feature_path("calendar_events"),
                         columns=["country", "date", "aligned_date_1y", "aligned_date_2y"])
    grid = pd.read_parquet(feature_path("store_attributes"), columns=["store", "date", "country"])
    df = build_lags(f1, f2, grid)
    summarise(df, f1["date"].max())
    out = feature_path(FEATURE)
    df.to_parquet(out, index=False)
    sources = [feature_path(n) for n in ("operational_clean", "calendar_events", "store_attributes")]
    manifest = append_manifest(FEATURE, df, sources, CADENCE)
    print(f"\nSaved → {out}\nManifest → {manifest}")


if __name__ == "__main__":
    main()
