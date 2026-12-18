"""
data/sources/build_store_events.py

Step 3 source builder: the store master -> StoreEvents, the open/closed and refurbishment calendar per store.
Runs alone, or from run_monthly.py (step `store_events`) when StoreMasterData.xlsx is newer than StoreEvents.

Rebuilds StoreEvents in raw/store_master/ (paths.yaml) from StoreMasterData.xlsx.
Schema (one row per store per day):
    year               int     calendar year
    date               date    calendar date
    store              str     store number (e.g. ES011003)
    entity             str     entity / market code (e.g. ES01)
    refurbishment_flag int     1 if the store is under renovation on that date
    store_closed_flag  int     1 after the store's Closing date, or on every
                               day if the master status is Closed/Cancelled
                               with no Closing date

Rules (agreed 2026-10-19):
- Closure comes from the master's Closing date and Store Status ONLY. A store
  whose status is Closed or Cancelled but has no Closing date is closed on every
  row: the master says it is not trading and gives no date to start from
  (e.g. ES011030, cancelled and recoded as ES011031).
- The Closing date is the last trading day (agreed 2026-10-19): on it, every
  closed panel store with a row trades fully, often a closing-sale peak, while
  the days after show only a few visits and no transactions. Closed = date > Closing date.
  Opening-hours columns are never used:
  many stores have every weekday blank yet record traffic, so reading a blank
  as "closed" wrongly removed open, trading stores from the sample. Weekly and
  holiday closures belong to the calendar, not to this file.
- StoreMasterData keeps only the latest renovation per store, so refurbishment
  days already in the previous StoreEvents are carried forward and unioned with
  the master's current Renovation start..end (inclusive).
- Renovations longer than MAX_REFURB_DAYS are treated as data-entry errors
  (e.g. NO011001 2017-2025) and ignored.
- Universe: every store already in the previous StoreEvents, plus O&O stores
  with a trading status and an Opening date on or before the extract date.
  Stores that have dropped out of the master keep their previous rows untouched.
- Rows run from max(Opening date, START_DATE) to the master's print date, so
  the file never claims knowledge beyond the extract.
- The previous file is backed up as StoreEvents_backup_<last date>.parquet
  before it is overwritten.

Usage:
    python build_store_events.py            # parquet only
    python build_store_events.py --xlsx     # also write StoreEvents.xlsx (one sheet per year, slow)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.io import store_events_path, store_master_path  # noqa: E402

# ── Config ────────────────────────────────────────────────────────────────────
START_DATE = pd.Timestamp("2023-01-01")
MAX_REFURB_DAYS = 365
OWNERSHIP_IN_SCOPE = {"O&O"}
TRADING_STATUSES = {"Open", "Closing", "Closed"}
CLOSED_STATUSES = {"Closed", "Cancelled"}

OUTPUT_COLS = ["year", "date", "store", "entity", "refurbishment_flag", "store_closed_flag"]
_DATE_COLS = ("Opening date", "Renovation start", "Renovation end", "Closing date")


# ── Loading ───────────────────────────────────────────────────────────────────

def load_master(path: Path) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Read the HQ report export, whose header row moves with the report banner."""
    raw = pd.read_excel(path, header=None)
    header_row = raw.index[raw.iloc[:, 0].map(lambda v: str(v).strip()).eq("Entity")]
    if header_row.empty:
        raise ValueError(f"No 'Entity' header row found in {path.name}")
    df = raw.iloc[header_row[0] + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[header_row[0]]]
    df = df.loc[:, [c != "nan" for c in df.columns]].dropna(how="all")
    df = df[df["Store"].notna()]
    for col in _DATE_COLS:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df.reset_index(drop=True), extract_date(raw)


def extract_date(raw: pd.DataFrame) -> pd.Timestamp:
    """The banner's 'Printed: YYYY-MM-DD' line is the as-of date of the export."""
    banner = raw.iloc[:5].to_numpy().ravel()
    for cell in banner:
        m = re.search(r"Printed:\s*(\d{4}-\d{2}-\d{2})", str(cell))
        if m:
            return pd.Timestamp(m.group(1))
    print("WARNING: no 'Printed:' date in master banner, using today")
    return pd.Timestamp.today().normalize()


def load_previous(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=OUTPUT_COLS)
    return pd.read_parquet(path)


# ── Transformations ───────────────────────────────────────────────────────────

def select_stores(master: pd.DataFrame, previous_stores: set[str], end: pd.Timestamp) -> pd.DataFrame:
    in_scope = master["Ownership"].isin(OWNERSHIP_IN_SCOPE) & master["Store Status"].isin(TRADING_STATUSES)
    keep = master[master["Store"].isin(previous_stores) | in_scope]
    return keep[keep["Opening date"].notna() & (keep["Opening date"] <= end)].copy()


def build_spine(stores: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    starts = stores["Opening date"].clip(lower=START_DATE)
    frames = [
        pd.DataFrame({"date": pd.date_range(s, end, freq="D"), "store": store, "entity": entity})
        for store, entity, s in zip(stores["Store"], stores["Entity"], starts)
    ]
    spine = pd.concat(frames, ignore_index=True)
    return (spine.merge(stores[["Store", "Store Status", *_DATE_COLS]], left_on="store", right_on="Store")
            .drop(columns="Store"))


def flag_closed(panel: pd.DataFrame) -> pd.Series:
    after_closing = panel["Closing date"].notna() & (panel["date"] > panel["Closing date"])
    undated_closure = panel["Closing date"].isna() & panel["Store Status"].isin(CLOSED_STATUSES)
    return (after_closing | undated_closure).astype("int64")


def report_undated_closures(stores: pd.DataFrame) -> None:
    undated = stores[stores["Closing date"].isna() & stores["Store Status"].isin(CLOSED_STATUSES)]
    for _, r in undated.iterrows():
        print(f"  {r['Store']} is {r['Store Status']} with no Closing date: flagged closed on all rows")


def flag_refurb_from_master(panel: pd.DataFrame) -> pd.Series:
    start = panel["Renovation start"]
    end = panel["Renovation end"].fillna(start)  # start-only entries count as one day
    plausible = (end - start).dt.days.le(MAX_REFURB_DAYS)
    return (start.notna() & plausible & (panel["date"] >= start) & (panel["date"] <= end)).astype("int64")


def carry_forward_refurb(panel: pd.DataFrame, previous: pd.DataFrame) -> pd.Series:
    old = previous.loc[previous["refurbishment_flag"] == 1, ["store", "date"]].assign(_old=1)
    merged = panel[["store", "date"]].merge(old, on=["store", "date"], how="left")
    return merged["_old"].fillna(0).astype("int64").set_axis(panel.index)


def report_implausible_refurbs(master: pd.DataFrame) -> None:
    span = (master["Renovation end"] - master["Renovation start"]).dt.days
    bad = master[span.gt(MAX_REFURB_DAYS) & master["Renovation end"].ge(START_DATE)]
    for _, r in bad.iterrows():
        print(f"  ignored refurb {r['Store']}: {r['Renovation start'].date()} → {r['Renovation end'].date()}")


# ── Main ──────────────────────────────────────────────────────────────────────

def build_store_events(master: pd.DataFrame, previous: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    stores = select_stores(master, set(previous["store"]), end)
    report_undated_closures(stores)
    panel = build_spine(stores, end)
    panel["store_closed_flag"] = flag_closed(panel)
    panel["refurbishment_flag"] = flag_refurb_from_master(panel) | carry_forward_refurb(panel, previous)

    # Stores no longer in the master: nothing new is known, keep their history as is
    dropped = previous[~previous["store"].isin(stores["Store"])]

    result = pd.concat([panel, dropped], ignore_index=True)
    result["year"] = result["date"].dt.year.astype("int32")
    return result[OUTPUT_COLS].sort_values(["store", "date"]).reset_index(drop=True)


def backup_previous(previous: pd.DataFrame, out_dir: Path) -> None:
    if previous.empty:
        return
    backup = out_dir / f"StoreEvents_backup_{previous['date'].max():%Y-%m-%d}.parquet"
    if not backup.exists():
        previous.to_parquet(backup, index=False)
        print(f"Backup → {backup}")


def summarise(new: pd.DataFrame, previous: pd.DataFrame) -> None:
    print(
        f"Rows: {len(new):,} | Stores: {new['store'].nunique()} | "
        f"refurbishment_flag=1: {new['refurbishment_flag'].sum():,} | "
        f"store_closed_flag=1: {new['store_closed_flag'].sum():,}"
    )
    if previous.empty:
        return
    j = previous.merge(new, on=["store", "date"], suffixes=("_old", "_new"))
    print(
        f"vs previous: new stores {sorted(set(new['store']) - set(previous['store']))} | "
        f"closed 1→0 {((j.store_closed_flag_old == 1) & (j.store_closed_flag_new == 0)).sum():,} | "
        f"closed 0→1 {((j.store_closed_flag_old == 0) & (j.store_closed_flag_new == 1)).sum():,} | "
        f"refurb changed {(j.refurbishment_flag_old != j.refurbishment_flag_new).sum():,} | "
        f"previous rows lost {len(previous) - len(j):,}"
    )


def write_xlsx(df: pd.DataFrame, path: Path) -> None:
    # Excel caps a sheet at ~1.05M rows, so one sheet per year
    with pd.ExcelWriter(path, datetime_format="yyyy-mm-dd") as writer:
        for year, part in df.groupby("year"):
            part.to_excel(writer, sheet_name=str(year), index=False)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")   # the "→" below; cp1252 on a Windows console has no such character
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xlsx", action="store_true", help="also write StoreEvents.xlsx")
    args = parser.parse_args()

    out = store_events_path()
    master, end = load_master(store_master_path())
    previous = load_previous(out)
    print(f"Building store events: {START_DATE.date()} → {end.date()} (master extract date)")
    report_implausible_refurbs(master)

    result = build_store_events(master, previous, end)
    summarise(result, previous)

    backup_previous(previous, out.parent)
    result.to_parquet(out, index=False)
    print(f"Saved → {out}")
    if args.xlsx:
        xlsx = out.with_suffix(".xlsx")
        write_xlsx(result, xlsx)
        print(f"Saved → {xlsx}")


if __name__ == "__main__":
    main()
