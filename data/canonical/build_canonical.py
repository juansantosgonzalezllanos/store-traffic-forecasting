"""
data/canonical/build_canonical.py

Step 4: the canonical modelling table. One row per store per day, history and
forecast period together, with every column of the six features left-joined.
No feature logic here: only joins, one row filter (below) and checks.
Writes processed/canonical/canonical.parquet and a manifest row.

    python data/canonical/build_canonical.py

Rows (decided 2026-10-21, Juan):
    every F1 row (all traffic history, 2023 to the last data day)
    + F3's store-days after the last data day (the forecast period, to 2028-12-31),
      except stores on F1's broken-sensor list (history kept, not forecast; 2026-10-23)
    - future Sundays of stores with closes_sundays = 1 (they are not forecast)
    - future holidays (F2 holiday_name, so the holiday's real date each year: every
      25 December, every Easter Sunday wherever it falls) on which the store was
      holiday_closed in every past year seen, with at least 2 years (2026-10-21)
    - ES01 and DK01 future Sundays whose matching Sunday a year back (F2 aligned_date_1y, Easter-aligned;
      two years back where one year back is itself in the future) the store was closed: no transactions and
      <= 20 visits. Ordinary Sundays only (neither day a public holiday: the rule above covers holidays).
      2026-11-25, Juan (open item j): ES seasonal and Christmas-only Sunday openings, DK every-other-Sunday
      stores. On the last 52 Sundays it caught ES 298 of 303 closed Sundays (15 open ones wrongly closed) and
      DK 42 of 67 (18); not used for GB, IT, SE, whose closed Sundays change from year to year (10 of 112)
Joins: F1 and F3, F4, F5 on (store, date); F2 on (country, date); F6 on date.
closes_sundays is F1's flag as of each day; the store's future rows carry its last one.

Contract for step 5 (which columns a model may use for horizon h = target - forecast date):
    never as inputs: visits, visits_raw, visits_out_raw, transactions, state,
        state_reason, is_target, qflag_* (same-day facts; visits is the target)
    lag_1y*, lag_1y_promo_*  only when lag_1y_age >= h (lag_1y_alt: age + 7 >= h;
                             lag_1y_smooth: age - 14 >= h, its newest day is 2 weeks younger)
    lag_2y*, lag_2y_promo_*  only when lag_2y_age >= h (lag_2y_smooth: age - 14 >= h)
    F4 *_<band> for the h's band (config/models.yaml `bands`: near <= 28, mid <= 364, far <= 548)
    as_of_*, closes_sundays  taken from the FORECAST-date row of the same store, never the target row
    aligned_date_*, opening_date  helpers, not inputs (raw dates)
    everything else (F2 calendar incl. last year's cal_1y_*/cal_2y_*, F3 store facts,
        F6 promotions on the target day) is known in advance and usable at any h
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.io import (  # noqa: E402
    append_manifest, calendar_path, canonical_path, disruptions_path, feature_path, operational_path, panel_path,
    promotions_path, store_events_path, store_master_path,
)
from data.feature_engineering.f1_operational_clean import EXCLUDED_STORES, MIN_VISITS  # noqa: E402

MIN_HOLIDAY_YEARS = 2
# Days the store could not open for its own reasons say nothing about its holiday habit
NOT_A_HOLIDAY_OBSERVATION = {"store_closed", "pre_opening", "refurb"}
# Entities whose future Sundays follow last year's (open item j); days outside the store's life say nothing
SUNDAY_LAST_YEAR_ENTITIES = ("ES01", "DK01")
OUT_OF_LIFE = {"store_closed", "pre_opening", "excluded_store", "before_history_start"}
STAFF_FLOOR = MIN_VISITS   # F1's staff floor (one definition, C8): <= 20 visits is not trading

NAME = "canonical"
CADENCE = "after every feature rebuild"
FEATURES = ["operational_clean", "calendar_events", "store_attributes", "seasonal_profiles", "lags", "promotions"]

# What each feature is built from, to catch a feature older than its inputs
DEPENDS_ON = {
    "operational_clean": ["raw:operational", "raw:panel", "raw:store_events", "raw:calendar", "raw:store_master",
                          "raw:disruptions"],
    "calendar_events": ["raw:calendar"],
    "store_attributes": ["raw:store_master", "raw:panel"],
    "seasonal_profiles": ["operational_clean", "store_attributes"],
    "lags": ["operational_clean", "calendar_events", "store_attributes"],
    "promotions": ["raw:promotions", "calendar_events"],
}
RAW_PATHS = {"raw:operational": operational_path, "raw:panel": panel_path, "raw:store_master": store_master_path,
             "raw:store_events": store_events_path, "raw:calendar": calendar_path,
             "raw:disruptions": disruptions_path, "raw:promotions": promotions_path}


def source_path(name: str) -> Path:
    return RAW_PATHS[name]() if name.startswith("raw:") else feature_path(name)


def check_fresh(depends_on: dict[str, list[str]] = DEPENDS_ON, path_of: Callable[[str], Path] = feature_path,
                source_of: Callable[[str], Path] = source_path) -> None:
    """Stop if a feature file is older than any of its inputs: it would be stale."""
    stale = []
    for feature, inputs in depends_on.items():
        built = path_of(feature).stat().st_mtime
        stale += [f"{feature} is older than {i}" for i in inputs if source_of(i).stat().st_mtime > built]
    if stale:
        raise RuntimeError("Rebuild before the canonical step: " + "; ".join(stale))


# ── joins ─────────────────────────────────────────────────────────────────────

def check_unique(df: pd.DataFrame, keys: list[str], name: str) -> None:
    if df.duplicated(keys).any():
        raise ValueError(f"{name} is not unique on {keys}")


def base_rows(f1: pd.DataFrame, f3: pd.DataFrame) -> pd.DataFrame:
    last = f1["date"].max()
    # Excluded (broken-sensor) stores keep their history but are not forecast (Juan, 2026-10-23)
    future = f3.loc[(f3["date"] > last) & ~f3["store"].isin(EXCLUDED_STORES), ["store", "date"]]
    base = pd.concat([f1[["store", "date"]], future], ignore_index=True)
    check_unique(base, ["store", "date"], "base rows")
    return base


def drop_closed_sundays(df: pd.DataFrame, last_data_day: pd.Timestamp) -> pd.DataFrame:
    drop = (df["date"] > last_data_day) & (df["date"].dt.weekday == 6) & (df["closes_sundays"] == 1)
    return df[~drop]


def always_closed_holidays(df: pd.DataFrame, last_data_day: pd.Timestamp) -> pd.DataFrame:
    """store x holiday_name pairs where the store was holiday_closed in every past year seen."""
    h = df[(df["date"] <= last_data_day) & (df["holiday_name"] != "none")
           & ~df["state_reason"].isin(NOT_A_HOLIDAY_OBSERVATION)]
    h = h.assign(year=h["date"].dt.year, shut=h["state_reason"].eq("holiday_closed"))
    per = (h.groupby(["store", "holiday_name"], observed=True)
           .agg(years=("year", "nunique"), all_shut=("shut", "all")).reset_index())
    return per.loc[(per["years"] >= MIN_HOLIDAY_YEARS) & per["all_shut"], ["store", "holiday_name"]]


def drop_closed_holidays(df: pd.DataFrame, last_data_day: pd.Timestamp) -> pd.DataFrame:
    pairs = always_closed_holidays(df, last_data_day)
    key = pd.MultiIndex.from_arrays([df["store"], df["holiday_name"].astype(str)])
    shut = key.isin(pd.MultiIndex.from_arrays([pairs["store"], pairs["holiday_name"].astype(str)]))
    return df[~((df["date"] > last_data_day) & shut)]


def closed_sundays(df: pd.DataFrame, last_data_day: pd.Timestamp) -> pd.MultiIndex:
    """(store, date) of past ordinary Sundays (not a public holiday) the store, then open for business, did not
    trade: no transactions and at most the staff floor of visits. A day with no data at all counts as closed."""
    h = df[(df["date"] <= last_data_day) & (df["date"].dt.weekday == 6)
           & (df["is_public_holiday"].astype(float) != 1) & ~df["state_reason"].isin(OUT_OF_LIFE)]
    shut = (h["transactions"].fillna(0) == 0) & (h["visits_raw"].fillna(0) <= STAFF_FLOOR)
    return pd.MultiIndex.from_frame(h.loc[shut, ["store", "date"]])


def drop_sundays_closed_last_year(df: pd.DataFrame, last_data_day: pd.Timestamp,
                                  entities: tuple[str, ...] = SUNDAY_LAST_YEAR_ENTITIES) -> pd.DataFrame:
    """Leave out future ordinary Sundays of `entities` whose matching Sunday a year back (two years back when one
    year back is still in the future) the store did not trade."""
    future = ((df["date"] > last_data_day) & (df["date"].dt.weekday == 6) & df["entity"].isin(entities)
              & (df["is_public_holiday"].astype(float) != 1))
    ref = df["aligned_date_1y"].where(df["aligned_date_1y"] <= last_data_day, df["aligned_date_2y"])
    was_closed = pd.MultiIndex.from_arrays([df["store"], ref]).isin(closed_sundays(df, last_data_day))
    return df[~(future & was_closed)]


def build_canonical(f1: pd.DataFrame, f2: pd.DataFrame, f3: pd.DataFrame, f4: pd.DataFrame, f5: pd.DataFrame,
                    f6: pd.DataFrame) -> pd.DataFrame:
    for df, keys, name in [(f1, ["store", "date"], "F1"), (f2, ["country", "date"], "F2"),
                           (f3, ["store", "date"], "F3"),
                           (f4, ["store", "date"], "F4"), (f5, ["store", "date"], "F5"), (f6, ["date"], "F6")]:
        check_unique(df, keys, name)
    last = f1["date"].max()
    df = base_rows(f1, f3)

    df = df.merge(f1, on=["store", "date"], how="left")
    df = df.merge(f3.drop(columns=["entity"]), on=["store", "date"], how="left", suffixes=("", "_f3"))
    # Entity and country come from the store code, so rows outside F3's grid have them too
    df["entity"] = df["store"].str[:4]
    df["country"] = df["store"].str[:2].str.lower()
    latest = df["store"].map(f1.sort_values("date").groupby("store")["closes_sundays"].last())
    df["closes_sundays"] = df["closes_sundays"].fillna(latest).fillna(0).astype("int8")

    n = len(df)
    for other, keys in [(f2, ["country", "date"]), (f4, ["store", "date"]), (f5, ["store", "date"]), (f6, ["date"])]:
        clash = (set(other.columns) - set(keys)) & set(df.columns)
        if clash:
            raise ValueError(f"Column names appear in two features: {sorted(clash)}")
        df = df.merge(other, on=keys, how="left")
    if len(df) != n:
        raise ValueError("A join duplicated rows")
    for name, col in [("F2", "weekday"), ("F6", "promo_active")]:
        if df[col].isna().any():
            raise ValueError(f"{name} has no match for {int(df[col].isna().sum())} rows")

    df = drop_sundays_closed_last_year(drop_closed_holidays(drop_closed_sundays(df, last), last), last)
    return df.sort_values(["store", "date"]).reset_index(drop=True)


# ── reporting ─────────────────────────────────────────────────────────────────

def summarise(df: pd.DataFrame, last_data_day: pd.Timestamp, dropped: int) -> None:
    hist = df["date"] <= last_data_day
    print(f"Rows: {len(df):,} | columns: {df.shape[1]} | stores: {df['store'].nunique()} | "
          f"{df['date'].min().date()} to {df['date'].max().date()}")
    print(f"History rows: {int(hist.sum()):,} (targets {int(df['is_target'].eq(1).sum()):,}) | "
          f"forecast rows: {int((~hist).sum()):,} for {df.loc[~hist, 'store'].nunique()} stores")
    print(f"Future days left out (closed Sundays, always-closed holidays, ES/DK Sundays closed last year): {dropped:,}")
    fut = df[(df["date"] > last_data_day) & (df["date"].dt.weekday == 6)]
    print("Future Sundays kept per entity:", fut.groupby("entity").size().to_dict())
    pairs = always_closed_holidays(df, last_data_day)
    print(f"Always-closed store x holiday pairs: {len(pairs)}; by holiday:",
          pairs["holiday_name"].astype(str).value_counts().head(8).to_dict())
    print("History rows without F3 store facts (pre-opening / post-closing): "
          f"{int((hist & df['nsqm'].isna()).sum())}\n")
    empty = df.isna().mean().sort_values(ascending=False)
    print("Most-empty columns (share of rows):")
    print(empty[empty > 0].head(15).map("{:.0%}".format).to_string())


def main() -> None:
    check_fresh()
    f1, f2, f3, f4, f5, f6 = (pd.read_parquet(feature_path(n)) for n in FEATURES)
    last = f1["date"].max()
    before_drop = len(base_rows(f1, f3))
    df = build_canonical(f1, f2, f3, f4, f5, f6)
    summarise(df, last, before_drop - len(df))
    out = canonical_path()
    df.to_parquet(out, index=False)
    manifest = append_manifest(NAME, df, [feature_path(n) for n in FEATURES], CADENCE, folder="canonical")
    print(f"\nSaved → {out}\nManifest → {manifest}")


if __name__ == "__main__":
    main()
