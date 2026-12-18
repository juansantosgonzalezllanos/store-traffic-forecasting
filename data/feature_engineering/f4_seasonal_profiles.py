"""
data/feature_engineering/f4_seasonal_profiles.py

F4 seasonal_profiles: each store's seasonal shape as indices around 1.0, on
F3's store x date grid (2023-2028). Shape only; level and recent momentum are F5.
Writes processed/features/seasonal_profiles.parquet and a manifest row.

    python data/feature_engineering/f4_seasonal_profiles.py

Decisions 2026-10-21 (docs/DECISIONS.md; evidence in experiments/f4_pooling_strength.py):
    weekday_index_*   store's mean visits on that weekday / mean of its weekday means,
                      over 52 weeks. Store's own shape (stable: 3.4% year-on-year error)
    week_index_*      store's ISO-week index (week mean / mean of its weekly means),
                      pooled toward the country: (n*store + K*country) / (n + K),
                      n = weeks of data the store has, K = 26 (best of 0-104 and
                      country-only). No smoothing, no holiday or Easter exclusions
                      (both measured: no gain or worse)
    Each in three versions, one per horizon band (config/models.yaml `bands`), so a profile is always known
    when the forecast is made:
        _near  window ends >= 28 days before the date   (Near band, <= 28d); needs 8 weeks of data
        _mid   window ends >= 364 days before            (Mid band, <= 364d); needs 26 weeks
        _far   window ends >= 548 days before            (Far band, <= 548d); needs 26 weeks
    Computed from month-end snapshots: a date uses the latest month-end at least
    the offset before it. Only clean target days (F1 is_target = 1) enter.
    Stores that close on Sundays at the window's end (F1 closes_sundays) get no Sunday index.
    Empty where history is too short; never filled in.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.io import append_manifest, bands, feature_path  # noqa: E402

FEATURE = "seasonal_profiles"
CADENCE = "daily, with each traffic extract (after F1 and F3)"

POOLING_K = 26
WINDOW_DAYS = 364                 # 52 weeks
MIN_DAYS_IN_WEEK = 4              # a week counts towards the week index with >= 4 clean days
MIN_OBS_PER_WEEKDAY = 4
MIN_WEEKS = {"near": 8, "mid": 26, "far": 26}   # weeks of data a store needs for each version
# Offset days per version = the band's last day (config/models.yaml `bands`, C8): the profile is known for every h
# of its band
BANDS = {b: (hi, MIN_WEEKS[b]) for b, (_, hi) in bands().items()}   # offset days, min weeks of data

OUTPUT_COLS = ["store", "date", *[f"{kind}_index_{b}" for kind in ("weekday", "week") for b in BANDS]]


# ── inputs ────────────────────────────────────────────────────────────────────

def clean_days(f1: pd.DataFrame) -> pd.DataFrame:
    d = f1[f1["is_target"] == 1].copy()
    d["country"] = d["entity"].str[:2].str.lower()
    d["weekday"] = d["date"].dt.weekday
    iso = d["date"].dt.isocalendar()
    d["iso_year"] = iso["year"].astype(int)
    d["week"] = iso["week"].clip(upper=52).astype(int)  # week 53 folds into 52
    return d[["store", "country", "date", "visits", "weekday", "iso_year", "week", "closes_sundays"]]


def month_ends(first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
    """Month-ends with complete data: the last one is on or before the last data day."""
    return list(pd.date_range(first, last, freq="ME"))


# ── one snapshot ──────────────────────────────────────────────────────────────

def weekday_profile(w: pd.DataFrame) -> pd.DataFrame:
    g = w.groupby(["store", "weekday"])["visits"].agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= MIN_OBS_PER_WEEKDAY]
    shut = w.sort_values("date").groupby("store")["closes_sundays"].last()
    g = g[~((g["weekday"] == 6) & g["store"].map(shut).eq(1))]
    g["weekday_index"] = g["mean"] / g.groupby("store")["mean"].transform("mean")
    return g[["store", "weekday", "weekday_index"]]


def week_profile(w: pd.DataFrame, k: float = POOLING_K) -> pd.DataFrame:
    g = w.groupby(["store", "country", "iso_year", "week"])["visits"].agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= MIN_DAYS_IN_WEEK]
    # A 52-week window can hold a week twice at its edges
    g = g.groupby(["store", "country", "week"], as_index=False)["mean"].mean()
    g["own"] = g["mean"] / g.groupby("store")["mean"].transform("mean")
    country = g.groupby(["country", "week"])["own"].mean().rename("country_idx")
    n = g.groupby("store")["own"].count().rename("n")
    stores = g[["store", "country"]].drop_duplicates()
    grid = stores.merge(pd.DataFrame({"week": range(1, 53)}), how="cross")
    p = grid.merge(g[["store", "week", "own"]], how="left").join(country, on=["country", "week"]).join(n, on="store")
    own = p["own"].fillna(p["country_idx"])  # weeks without the store's own data take the country's
    p["week_index"] = (p["n"] * own + k * p["country_idx"]) / (p["n"] + k)
    return p[["store", "week", "week_index"]]


def snapshot(days: pd.DataFrame, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    w = days[(days["date"] > end - pd.Timedelta(days=WINDOW_DAYS)) & (days["date"] <= end)]
    weeks_of_data = w.groupby("store").apply(lambda s: s[["iso_year", "week"]].drop_duplicates().shape[0],
                                             include_groups=False)
    return weekday_profile(w), week_profile(w), weeks_of_data


# ── assign to the grid ────────────────────────────────────────────────────────

def snapshot_for(dates: pd.Series, offset_days: int) -> pd.Series:
    """Latest month-end on or before date - offset."""
    cutoff = dates - pd.Timedelta(days=offset_days)
    return (cutoff + pd.Timedelta(days=1)).dt.to_period("M").dt.to_timestamp() - pd.Timedelta(days=1)


def build_seasonal_profiles(f1: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    days = clean_days(f1)
    ends = month_ends(days["date"].min(), days["date"].max())
    snaps = {e: snapshot(days, e) for e in ends}

    weekday_rows, week_rows, n_rows = [], [], []
    for e, (wd, wk, n) in snaps.items():
        weekday_rows.append(wd.assign(snap=e))
        week_rows.append(wk.assign(snap=e))
        n_rows.append(n.rename("weeks_of_data").reset_index().assign(snap=e))
    weekday_all, week_all, n_all = (pd.concat(x, ignore_index=True) for x in (weekday_rows, week_rows, n_rows))

    out = grid[["store", "date"]].copy()
    out["weekday"] = out["date"].dt.weekday
    out["week"] = out["date"].dt.isocalendar()["week"].clip(upper=52).astype(int).to_numpy()
    for band, (offset, min_weeks) in BANDS.items():
        out["snap"] = snapshot_for(out["date"], offset)
        enough = out.merge(n_all, on=["store", "snap"], how="left")["weeks_of_data"].ge(min_weeks).to_numpy()
        wd = out.merge(weekday_all, on=["store", "snap", "weekday"], how="left")["weekday_index"].to_numpy()
        wk = out.merge(week_all, on=["store", "snap", "week"], how="left")["week_index"].to_numpy()
        out[f"weekday_index_{band}"] = np.where(enough, wd, np.nan)
        out[f"week_index_{band}"] = np.where(enough, wk, np.nan)
    return out[OUTPUT_COLS]


# ── reporting ─────────────────────────────────────────────────────────────────

def summarise(df: pd.DataFrame, last_data_day: pd.Timestamp) -> None:
    print(f"Rows: {len(df):,} | stores: {df['store'].nunique()} | "
          f"{df['date'].min().date()} to {df['date'].max().date()}\n")
    cols = OUTPUT_COLS[2:]
    by_year = df.groupby(df["date"].dt.year)[cols].apply(lambda g: g.notna().mean()).map("{:.0%}".format)
    print("Share of rows with a value, by year:")
    print(by_year.to_string(), "\n")
    print("Value ranges (all rows):")
    print(df[cols].describe().loc[["min", "25%", "50%", "75%", "max"]].round(2).to_string(), "\n")
    hist = df[df["date"] <= last_data_day]
    print("Median weekday_index_mid by weekday (Mon=0):",
          hist.groupby(hist["date"].dt.weekday)["weekday_index_mid"].median().round(2).to_dict())


def main() -> None:
    f1 = pd.read_parquet(feature_path("operational_clean"),
                         columns=["store", "entity", "date", "visits", "is_target", "closes_sundays"])
    grid = pd.read_parquet(feature_path("store_attributes"), columns=["store", "date"])
    df = build_seasonal_profiles(f1, grid)
    summarise(df, f1["date"].max())
    out = feature_path(FEATURE)
    df.to_parquet(out, index=False)
    manifest = append_manifest(FEATURE, df, [feature_path("operational_clean"), feature_path("store_attributes")],
                               CADENCE)
    print(f"\nSaved → {out}\nManifest → {manifest}")


if __name__ == "__main__":
    main()
