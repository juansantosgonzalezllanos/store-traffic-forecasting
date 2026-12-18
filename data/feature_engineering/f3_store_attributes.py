"""
data/feature_engineering/f3_store_attributes.py

F3 store_attributes: store facts from the store master, one row per panel store
per day. Each store runs from max(Opening date, 2023-01-01) to min(Closing date,
2028-12-31), so the table also gives the forecast grid its store x date frame.
Writes processed/features/store_attributes.parquet and a manifest row.

    python data/feature_engineering/f3_store_attributes.py

Decisions 2026-10-21 (docs/DECISIONS.md, docs/VARIABLE_DECISIONS.md):
    location_type       street / mall / terminal
    nsqm                net selling area; gSQM is not used
    latitude, longitude
    opening_date        the master's Opening date. "Latest opening date" marks the
                        reopening after a refurbishment, and refurbishment is not a feature
    days_since_opening  recomputed per row (the master's own column is a frozen snapshot)
    The Closing date (the last trading day) only ends a store's rows; no days_to_closing.
The master is a snapshot of today: a store whose size changed keeps today's nSQM
on its history too.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.io import (  # noqa: E402
    append_manifest, feature_path, load_panel_stores, load_store_master, panel_path, store_master_path,
)

FEATURE = "store_attributes"
CADENCE = "with each store master extract"
START, END = pd.Timestamp("2023-01-01"), pd.Timestamp("2028-12-31")
CLOSED_STATUSES = {"Closed", "Cancelled"}

OUTPUT_COLS = ["store", "date", "entity", "country", "location_type", "nsqm",
               "latitude", "longitude", "opening_date", "days_since_opening"]


def select_panel(master: pd.DataFrame, stores: list[str]) -> pd.DataFrame:
    panel = master[master["Store"].isin(stores)]
    missing = sorted(set(stores) - set(panel["Store"]))
    if missing:
        raise ValueError(f"Panel stores not in the store master: {missing}")
    no_opening = panel.loc[panel["Opening date"].isna(), "Store"].tolist()
    # A closed store without a Closing date would have no end to its rows
    undated = panel.loc[panel["Store Status"].isin(CLOSED_STATUSES) & panel["Closing date"].isna(), "Store"].tolist()
    if no_opening or undated:
        raise ValueError(f"No Opening date: {no_opening}. Closed without a Closing date: {undated}")
    return panel


def store_table(panel: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "store": panel["Store"].to_numpy(),
        "entity": panel["Entity"].to_numpy(),
        "country": panel["Store"].str[:2].str.lower().to_numpy(),
        "location_type": panel["LocationType"].str.strip().str.lower().to_numpy(),
        "nsqm": pd.to_numeric(panel["nSQM"], errors="coerce").to_numpy(),
        "latitude": pd.to_numeric(panel["Latitude"], errors="coerce").to_numpy(),
        "longitude": pd.to_numeric(panel["Longitude"], errors="coerce").to_numpy(),
        "opening_date": panel["Opening date"].to_numpy(),
        "closing_date": panel["Closing date"].to_numpy(),
    })


def expand_to_days(stores: pd.DataFrame, start: pd.Timestamp = START, end: pd.Timestamp = END) -> pd.DataFrame:
    first = stores["opening_date"].clip(lower=start)
    last = stores["closing_date"].fillna(end).clip(upper=end)
    frames = [pd.DataFrame({"store": s, "date": pd.date_range(a, b, freq="D")})
              for s, a, b in zip(stores["store"], first, last) if a <= b]
    days = pd.concat(frames, ignore_index=True).merge(stores, on="store")
    days["days_since_opening"] = (days["date"] - days["opening_date"]).dt.days.astype("int32")
    return days


def build_store_attributes(master: pd.DataFrame, stores: list[str]) -> pd.DataFrame:
    df = expand_to_days(store_table(select_panel(master, stores)))
    df["location_type"] = df["location_type"].astype("category")
    return df[OUTPUT_COLS].sort_values(["store", "date"]).reset_index(drop=True)


# ── reporting ─────────────────────────────────────────────────────────────────

def summarise(df: pd.DataFrame) -> None:
    per_store = df.groupby("store").agg(first=("date", "min"), last=("date", "max"), opening=("opening_date", "first"),
                                        nsqm=("nsqm", "first"), location_type=("location_type", "first"))
    print(f"Rows: {len(df):,} | stores: {len(per_store)} | {df['date'].min().date()} to {df['date'].max().date()}")
    print("location_type:", per_store["location_type"].value_counts().to_dict())
    sqm = per_store["nsqm"]
    print(f"nsqm: min {sqm.min():g}, median {sqm.median():g}, max {sqm.max():g}")
    new = per_store[per_store["opening"] >= START]
    print(f"Opened on or after {START.date()}: {len(new)} ({', '.join(new.index)})")
    ended = per_store[per_store["last"] < END]
    print("Rows end before", END.date(), "(Closing date):", {s: str(d.date()) for s, d in ended["last"].items()})


def main() -> None:
    df = build_store_attributes(load_store_master(), load_panel_stores())
    summarise(df)
    out = feature_path(FEATURE)
    df.to_parquet(out, index=False)
    manifest = append_manifest(FEATURE, df, [store_master_path(), panel_path()], CADENCE)
    print(f"\nSaved → {out}\nManifest → {manifest}")


if __name__ == "__main__":
    main()
