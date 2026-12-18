"""
modelling/adjustments.py

Announced disruptions (plan step 7e, Juan 2026-11-25/26): a judgement adjustment after the model, from the `adjust`
column of raw/calendar/disruptions.xlsx (people decide it; data/sources/build_disruptions.py suggests it from
comparable past events, for general strikes, floods and heavy rain only). The model's forecast is never changed:
store_day.parquet keeps yhat, the run folder gets adjustments.csv (one row per adjusted store-day), and the business
Excel shows visits (the model), adjusted_visits, adjustment and adjustment_type.

Rules
    an event with `adjust` filled (any status: a run made before the event keeps its adjustment once the event is
    marked Observed) adjusts the run's forecast days between date_from and date_to, on its stores (the `stores`
    column, filled by build_disruptions.py for Region / City events; blank = every store of the entity)
    adjusted = yhat x (1 + adjust); adjustment = adjusted - yhat
    two events on the same store-day: the larger |adjust| only, never compounded

forecast.py applies it after each forecast. After editing the file (strikes are announced weeks ahead, the forecast
is refreshed every few months), re-apply to an existing run without refitting; the Excel is rebuilt:
    python data/sources/build_disruptions.py
    python modelling/adjustments.py --run 2026-11-25_1544
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.io import disruptions_path, output_dir, split_list  # noqa: E402
from modelling.runs import find_run  # noqa: E402

COLS = ["event_id", "cause", "entity", "store", "date", "adjust", "yhat", "adjustment", "adjustment_type"]
FILE = "adjustments.csv"


def load_events(path: Path | None = None) -> pd.DataFrame:
    """Events with `adjust` filled: event_id, entity, date_from, date_to, cause, stores, adjust."""
    ev = pd.read_excel(path or disruptions_path(), sheet_name="Events")
    if "adjust" not in ev:
        return pd.DataFrame(columns=["event_id", "entity", "date_from", "date_to", "cause", "stores", "adjust"])
    ev["adjust"] = pd.to_numeric(ev["adjust"], errors="coerce")
    ev = ev[ev["adjust"].notna()].copy()
    bad = ev.loc[ev["adjust"].abs() >= 1, "event_id"].tolist()
    if bad:
        raise ValueError(f"adjust must be between -100% and +100%: {bad} (run data/sources/build_disruptions.py)")
    # A Region / City event without stores would hit the whole entity: its stores are filled by build_disruptions.py
    unfilled = ev.loc[ev["scope"].isin(["Region", "City"]) & ~ev["stores"].map(bool_listed), "event_id"].tolist()
    if unfilled:
        raise ValueError(f"Region / City events without stores: {unfilled}. Run data/sources/build_disruptions.py")
    for c in ["date_from", "date_to"]:
        ev[c] = pd.to_datetime(ev[c])
    return ev[["event_id", "entity", "date_from", "date_to", "cause", "stores", "adjust"]].reset_index(drop=True)


def listed(stores: object) -> list[str]:
    return split_list(stores)


def bool_listed(stores: object) -> bool:
    return bool(listed(stores))


def store_day_adjustments(events: pd.DataFrame, store_day: pd.DataFrame) -> pd.DataFrame:
    """One row per adjusted store-day of the forecast (COLS). store_day is not changed."""
    parts = []
    for e in events.itertuples():
        hit = (store_day["entity"] == e.entity) & store_day["date"].between(e.date_from, e.date_to)
        if listed(e.stores):
            hit &= store_day["store"].isin(listed(e.stores))
        rows = store_day.loc[hit & store_day["yhat"].notna(), ["entity", "store", "date", "yhat"]]
        parts.append(rows.assign(event_id=e.event_id, cause=e.cause, adjust=float(e.adjust)))
    if not parts or all(p.empty for p in parts):
        return pd.DataFrame(columns=COLS)
    out = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    # Overlapping events: the stronger one only
    out = (out.assign(_abs=out["adjust"].abs()).sort_values(["store", "date", "_abs"], ascending=[True, True, False])
              .drop_duplicates(["store", "date"]).drop(columns="_abs"))
    out["adjustment"] = out["yhat"] * out["adjust"]
    out["adjustment_type"] = out["cause"] + " (" + out["event_id"] + ")"
    return out[COLS].sort_values(["date", "store"]).reset_index(drop=True)


def write_for_run(run_dir: Path, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Write adjustments.csv for a forecast run (header only when nothing applies); returns it."""
    store_day = pd.read_parquet(run_dir / "store_day.parquet", columns=["store", "entity", "date", "yhat"])
    adj = store_day_adjustments(load_events() if events is None else events, store_day)
    adj.to_csv(run_dir / FILE, index=False)
    return adj


def load_for_run(run_dir: Path) -> pd.DataFrame | None:
    path = run_dir / FILE
    return pd.read_csv(path, parse_dates=["date"]) if path.exists() else None


def summary(adj: pd.DataFrame) -> pd.DataFrame:
    """Per event: entity, cause, first and last day, stores, adjust, forecast visits, adjustment."""
    return adj.groupby("event_id", as_index=False).agg(
        entity=("entity", "first"), cause=("cause", "first"), first_day=("date", "min"), last_day=("date", "max"),
        stores=("store", "nunique"), adjust=("adjust", "first"), visits=("yhat", "sum"),
        adjustment=("adjustment", "sum"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from modelling.forecast_report import build_report   # here: forecast_report imports this module
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="run id under outputs/forecasts/<model>/ (or its archive/)")
    parser.add_argument("--model", default="production", help="production, or one_off for a one-off run")
    args = parser.parse_args()
    run_dir = find_run(output_dir("forecasts") / args.model, args.run)
    adj = write_for_run(run_dir)
    if adj.empty:
        print("No event with an adjust % falls in this run's forecast")
    else:
        print(summary(adj).to_string(index=False, formatters={"adjust": "{:+.1%}".format, "visits": "{:,.0f}".format,
                                                               "adjustment": "{:+,.0f}".format}))
    print(f"Saved → {run_dir / FILE}\nExcel → {build_report(run_dir)}")


if __name__ == "__main__":
    main()
