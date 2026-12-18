"""
modelling/forecast_report.py

The business Excel of a production forecast run (plan step 7c, Juan 2026-11-25): outputs/forecasts/<model>/<run_id>/
forecast_<run_id>.xlsx. Called by forecast.py after each run; rebuild for an existing run with
    python modelling/forecast_report.py --run 2026-11-25_1450

Tabs: About, then for each level (Total, Entity, Store) a Summary, Monthly, Weekly and Daily tab (Juan, 2026-11-25):
    Summary  per year: quarters, periods (P1 Jan-Apr, P2 May-Aug, P3 Sep-Dec) and full year expected
    Monthly  full calendar months
    Weekly   ISO weeks (like-for-like)
    Daily    the most granular
From 1 January of the forecast date's year: actual traffic up to the last data day, forecast after it, so the current
year reads as actuals to date + forecast ("full year expected"), and the next years as far as the horizon reaches.

Definitions (Juan, 2026-11-25):
    actual       raw ingoing visits of every store that traded (as reported), days up to the data end, except the
                 stores excluded from the forecast for an untrusted sensor (run.yaml excluded_stores; review fix C6,
                 Juan 2026-12-14): their counts are wrong or missing, and with them in the actuals but not in the
                 forecast, change read 1.5-3.7 points low through 2027. Closed stores keep their actuals. An
                 excluded store comes back, actuals included, in the first run after it leaves the list
    forecast     the production forecast (store x day, summed), days after it
    visits       actual, then the model's forecast
    adjusted_visits  visits after the announced-disruption adjustments (step 7e, modelling/adjustments.py, the run's
                 adjustments.csv); adjustment = adjusted_visits - visits, adjustment_type = cause (event id). Equal
                 to visits where nothing is adjusted. low / high, last year, change, LfL and actual_share are read on
                 adjusted_visits: the number the business plans on
    last year    Daily and Weekly: the same weekday 364 days earlier; Monthly and Summary: the same calendar dates one
                 year earlier. Last year's value is itself actual + forecast where it falls after the data end
    change       adjusted_visits / last year - 1, all stores (openings and closures included)
    like-for-like (LfL)  store-days paired with the same weekday 364 days earlier, counted only where both days are
                 clean
                 target days (in/out gap < 10%, above the staff floor, no broken sensor or disruption) or, on forecast
                 days, where last year's day is a target day and the store has a forecast: the same store base in both
                 years. LfL % = this year's sum / last year's sum - 1 on those pairs
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.io import bands, canonical_path, output_dir  # noqa: E402
from modelling.adjustments import load_for_run, summary  # noqa: E402
from modelling.reliability import GRAINS, iso_week, lookup  # noqa: E402
from modelling.runs import find_run  # noqa: E402

TOTAL = "TOTAL"
BANDS = tuple(bands())   # config/models.yaml `bands`, in horizon order
LY_DAYS = 364
LEVELS = {"Total": ["entity"], "Entity": ["entity"], "Store": ["entity", "store"]}   # Total: entity = TOTAL
PERIODS = {m: "P1" if m <= 4 else "P2" if m <= 8 else "P3" for m in range(1, 13)}   # Jan-Apr, May-Aug, Sep-Dec
PERIOD_END_MONTH = {"P1": 4, "P2": 8, "P3": 12}
HISTORY_COLS = ["store", "entity", "date", "visits_raw", "visits", "is_target"]


# ── store-day values ──────────────────────────────────────────────────────────

def daily_values(store_day: pd.DataFrame, history: pd.DataFrame, data_end: pd.Timestamp,
                 adjustments: pd.DataFrame | None = None, excluded: list[str] | None = None) -> pd.DataFrame:
    """Store x day from the first history day to the last forecast day: value = actual (visits_raw) up to data_end,
    forecast after, adjusted (modelling/adjustments.py rows: adjustment, adjustment_type; 0 / '' elsewhere);
    clean_value = the value where the day counts for like-for-like (a target day, or a forecast day with a
    forecast). `excluded`: stores left out of the forecast, whose actuals are left out too (C6)."""
    act = history[(history["date"] <= data_end) & ~history["store"].isin(excluded or [])]
    act = pd.DataFrame({"store": act["store"], "entity": act["entity"], "date": act["date"],
                        "value": act["visits_raw"], "clean_value": act["visits"].where(act["is_target"] == 1),
                        "source": "actual", "band": None, "adjustment": 0.0, "adjustment_type": ""})
    fc = store_day.loc[store_day["date"] > data_end, ["store", "entity", "date", "yhat", "band"]]
    if adjustments is not None and len(adjustments):
        fc = fc.merge(adjustments[["store", "date", "adjustment", "adjustment_type"]], on=["store", "date"],
                      how="left")
    else:
        fc = fc.assign(adjustment=np.nan, adjustment_type=None)
    adj = fc["adjustment"].fillna(0.0)
    fc = pd.DataFrame({"store": fc["store"], "entity": fc["entity"], "date": fc["date"], "value": fc["yhat"] + adj,
                       "clean_value": fc["yhat"] + adj, "source": "forecast", "band": fc["band"], "adjustment": adj,
                       "adjustment_type": fc["adjustment_type"].fillna("")})
    out = pd.concat([act, fc], ignore_index=True)
    return out[out["value"].notna()]


def adjustment_types(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """keys + adjustment_type, the distinct types joined, from the few adjusted rows only (fast on large tables)."""
    a = df.loc[df["adjustment"] != 0, keys + ["adjustment_type"]]
    if a.empty:
        return pd.DataFrame(columns=keys + ["adjustment_type"])
    return a.groupby(keys, as_index=False)["adjustment_type"].agg(lambda s: joined(s.str.split(" \\+ ").explode()))


def lfl_pairs(values: pd.DataFrame) -> pd.DataFrame:
    """Store-days with a clean value and a clean ACTUAL value 364 days earlier: store, entity, date, lfl, lfl_ly."""
    cur = values.loc[values["clean_value"].notna(), ["store", "entity", "date", "clean_value"]]
    ly = values.loc[(values["source"] == "actual") & values["clean_value"].notna(), ["store", "date", "clean_value"]]
    ly = ly.assign(date=ly["date"] + pd.Timedelta(days=LY_DAYS)).rename(columns={"clean_value": "lfl_ly"})
    return cur.rename(columns={"clean_value": "lfl"}).merge(ly, on=["store", "date"], how="inner")


def level_days(values: pd.DataFrame, level: str) -> pd.DataFrame:
    """Level x day: keys, date, value, stores, lfl, lfl_ly. Total carries entity = TOTAL."""
    v = values.assign(entity=TOTAL) if level == "Total" else values
    keys = LEVELS[level]
    g = v.groupby(keys + ["date"], as_index=False).agg(value=("value", "sum"), stores=("store", "nunique"),
                                                       adjustment=("adjustment", "sum"))
    g = g.merge(adjustment_types(v, keys + ["date"]), on=keys + ["date"], how="left")
    g["adjustment_type"] = g["adjustment_type"].fillna("")
    p = lfl_pairs(values)
    p = p.assign(entity=TOTAL) if level == "Total" else p
    p = p.groupby(keys + ["date"], as_index=False)[["lfl", "lfl_ly"]].sum()
    return g.merge(p, on=keys + ["date"], how="left").fillna({"lfl": 0.0, "lfl_ly": 0.0})


def day_info(values: pd.DataFrame) -> pd.DataFrame:
    """Per date: source (actual / forecast) and horizon band, the same for every store."""
    return values.groupby("date").agg(source=("source", "first"), horizon=("band", "first"))


# ── tables ────────────────────────────────────────────────────────────────────

def pct(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b.where(b > 0) - 1).astype(float)


def joined(s: pd.Series) -> str:
    return " + ".join(dict.fromkeys(x for x in s if isinstance(x, str) and x))


def ly_shifted(ld: pd.DataFrame, keys: list[str], how: str) -> pd.DataFrame:
    """Each day's value moved to the day it is 'last year' of: +364 days (weekday) or +1 calendar year (dates; both
    29 and 28 Feb land on 28 Feb, so a February's last year is the whole earlier February)."""
    shift = pd.Timedelta(days=LY_DAYS) if how == "weekday" else pd.DateOffset(years=1)
    s = ld[keys + ["date", "value"]].assign(date=ld["date"] + shift).rename(columns={"value": "last_year"})
    return s.groupby(keys + ["date"], as_index=False)["last_year"].sum()


def grouped(ld: pd.DataFrame, info: pd.DataFrame, keys: list[str], start: pd.Timestamp, end: pd.Timestamp,
            label: str, key_of: Callable[[pd.Series], pd.Series], how: str, rng: dict | None = None) -> pd.DataFrame:
    """Sum the level's days into periods (key_of: date Series -> period label); last year summed the same way from
    the shifted days, inside the same date range. rng: band -> (low, high) multipliers (modelling/reliability.py):
    low/high = the actual part + each band's forecast part x its multiplier."""
    cur = ld[(ld["date"] >= start) & (ld["date"] <= end)].join(info, on="date")
    cur = cur.assign(**{label: key_of(cur["date"]), "actual_value": cur["value"].where(cur["source"] == "actual", 0)})
    for b in BANDS:
        cur[f"f_{b}"] = cur["value"].where((cur["source"] == "forecast") & (cur["horizon"] == b), 0.0)
    t = cur.groupby(keys + [label], as_index=False).agg(
        first_day=("date", "min"), last_day=("date", "max"), days=("date", "nunique"), source=("source", joined),
        horizon=("horizon", joined), adjusted_visits=("value", "sum"), adjustment=("adjustment", "sum"),
        stores=("stores", "max"), lfl_visits=("lfl", "sum"), lfl_last_year=("lfl_ly", "sum"),
        actual_visits=("actual_value", "sum"), **{f"f_{b}": (f"f_{b}", "sum") for b in BANDS})
    t = t.merge(adjustment_types(cur, keys + [label]), on=keys + [label], how="left")
    t["adjustment_type"] = t["adjustment_type"].fillna("")
    # Rounded so that visits + adjustment = adjusted_visits exactly
    t["adjusted_visits"], t["adjustment"] = t["adjusted_visits"].round(0), t["adjustment"].round(0)
    t["visits"] = t["adjusted_visits"] - t["adjustment"]
    forecast_part = sum(t[f"f_{b}"] for b in BANDS)
    for side, i in (("low", 0), ("high", 1)):
        if rng and all(b in rng for b in BANDS):
            bound = t["actual_visits"] + sum(t[f"f_{b}"] * rng[b][i] for b in BANDS)
            t[side] = bound.where(forecast_part > 0).round(0)
        else:
            t[side] = np.nan
    ly = ly_shifted(ld, keys, how)
    ly = ly[(ly["date"] >= start) & (ly["date"] <= end)]
    ly = ly.assign(**{label: key_of(ly["date"])}).groupby(keys + [label], as_index=False)["last_year"].sum()
    t = t.merge(ly, on=keys + [label], how="left")
    t["change"] = pct(t["adjusted_visits"], t["last_year"])
    t["lfl"] = pct(t["lfl_visits"], t["lfl_last_year"])
    t["actual_share"] = t["actual_visits"] / t["adjusted_visits"].where(t["adjusted_visits"] > 0)
    for c in ["last_year", "lfl_visits", "lfl_last_year"]:
        t[c] = t[c].round(0)
    cols = keys + [label, "first_day", "last_day", "days", "source", "horizon", "stores", "visits", "adjusted_visits",
                   "adjustment", "adjustment_type", "low", "high", "last_year", "change", "lfl", "lfl_visits",
                   "lfl_last_year", "actual_share"]
    return t[cols]


def daily_table(ld: pd.DataFrame, info: pd.DataFrame, keys: list[str], start: pd.Timestamp, end: pd.Timestamp,
                ranges: dict | None = None) -> pd.DataFrame:
    t = grouped(ld, info, keys, start, end, "date_", lambda d: d, "weekday", rng(ranges, "day"))
    t = t.drop(columns=["first_day", "last_day", "days", "actual_share"]).rename(columns={"date_": "date"})
    t.insert(len(keys) + 1, "weekday", t["date"].dt.day_name().str[:3])
    t.insert(len(keys) + 2, "iso_week", iso_week(t["date"]))
    t.insert(len(keys) + 3, "month", t["date"].dt.strftime("%Y-%m"))
    return t


def rng(ranges: dict | None, grain: str) -> dict | None:
    return None if ranges is None else ranges.get(grain)


def weekly_table(ld: pd.DataFrame, info: pd.DataFrame, keys: list[str], start: pd.Timestamp, end: pd.Timestamp,
                 ranges: dict | None = None) -> pd.DataFrame:
    return grouped(ld, info, keys, start, end, "iso_week", iso_week, "weekday", rng(ranges, "week"))


def monthly_table(ld: pd.DataFrame, info: pd.DataFrame, keys: list[str], start: pd.Timestamp, end: pd.Timestamp,
                  ranges: dict | None = None) -> pd.DataFrame:
    return grouped(ld, info, keys, start, end, "month", lambda d: d.dt.strftime("%Y-%m"), "calendar",
                   rng(ranges, "month"))


def summary_table(ld: pd.DataFrame, info: pd.DataFrame, keys: list[str], start: pd.Timestamp, end: pd.Timestamp,
                  ranges: dict | None = None) -> pd.DataFrame:
    # Longer periods take the month range: the backtest has too few quarters and years to measure their own
    r = rng(ranges, "month")
    parts = [
        grouped(ld, info, keys, start, end, "period", lambda d: d.dt.year.astype(str) + " FY", "calendar", r),
        grouped(ld, info, keys, start, end, "period",
                lambda d: d.dt.year.astype(str) + " " + d.dt.month.map(PERIODS), "calendar", r),
        grouped(ld, info, keys, start, end, "period",
                lambda d: d.dt.year.astype(str) + " Q" + d.dt.quarter.astype(str), "calendar", r)]
    s = pd.concat([p.assign(level=lv) for p, lv in zip(parts, ["full year", "period", "quarter"])], ignore_index=True)
    s.insert(0, "year", s["period"].str[:4])
    full = [pd.Timestamp(b) >= period_end(p) for p, b in zip(s["period"], s["last_day"])]
    s["note"] = ["" if f else "to " + pd.Timestamp(b).strftime("%d %b %Y") for f, b in zip(full, s["last_day"])]
    order = ["year"] + keys + ["level", "period", "note"]
    s = s[order + [c for c in s.columns if c not in order]]
    s["_l"] = pd.Categorical(s["level"], ["full year", "period", "quarter"])
    return s.sort_values(["year"] + keys + ["_l", "first_day"]).drop(columns="_l").reset_index(drop=True)


def period_end(p: str) -> pd.Timestamp:
    y, tag = int(p[:4]), p[5:]
    month = 12 if tag == "FY" else 3 * int(tag[1]) if tag.startswith("Q") else PERIOD_END_MONTH[tag]
    return pd.Timestamp(y, month, 1) + pd.offsets.MonthEnd(0)


def level_tables(values: pd.DataFrame, level: str, start: pd.Timestamp, end: pd.Timestamp,
                 ranges: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """ranges: modelling/reliability.range_table output (or None: low/high left empty)."""
    keys = LEVELS[level]
    ld, info = level_days(values, level), day_info(values)
    by_grain = None if ranges is None else {g: lookup(ranges, level, g) for g in GRAINS}
    out = {}
    for view, fn in [("Summary", summary_table), ("Monthly", monthly_table), ("Weekly", weekly_table),
                     ("Daily", daily_table)]:
        t = fn(ld, info, keys, start, end, by_grain)
        if level == "Total":
            t = t.drop(columns="entity")
        if level == "Store":
            t = t.drop(columns="stores")   # always 1
        out[f"{level} {view}"] = t
    return out


# ── Excel ─────────────────────────────────────────────────────────────────────

def band_text() -> str:
    """The bands as the About sheet states them, from the config: Near = 1-28 days ahead (most reliable), ..."""
    parts = [f"{b.capitalize()} = {lo}-{hi}" for b, (lo, hi) in bands().items()]
    parts[0] += " days ahead (most reliable)"
    parts[-1] += " (least reliable)"
    return ", ".join(parts)


def adjustment_rows(adjustments: pd.DataFrame | None) -> list[tuple[str, str]]:
    if adjustments is None:
        return [("Adjustments applied", "Not checked for this run (no adjustments.csv)")]
    if adjustments.empty:
        return [("Adjustments applied", "none (no event with an adjust % in the forecast period)")]
    return [(f"Adjustment {r.event_id}", f"{r.entity} {r.cause}, {r.first_day:%Y-%m-%d} to {r.last_day:%Y-%m-%d}, "
                                         f"{r.stores} stores, {r.adjust:+.1%}: {r.adjustment:+,.0f} visits on "
                                         f"{r.visits:,.0f} forecast")
            for r in summary(adjustments).itertuples()]


def excluded_rows(meta: dict) -> list[tuple[str, str]]:
    """C6: the stores left out of the forecast and of the actuals, with the reason."""
    if "excluded_stores" not in meta:
        return []
    ex = meta["excluded_stores"]
    head = [("Stores left out", f"{len(ex)}: sensor not trusted, so no forecast and no actuals in this file (totals "
                                f"below the reported traffic by their share); each comes back when its data is "
                                f"trusted again" if ex else "none")]
    return head + [(f"Left out {s}", why) for s, why in ex.items()]


def about_table(meta: dict, start: pd.Timestamp, ranges: pd.DataFrame | None = None,
                adjustments: pd.DataFrame | None = None) -> pd.DataFrame:
    checks = meta.get("checks", {})
    lc = checks.get("level_correction", {})
    rel = checks.get("reliability", {})
    cov = rel.get("coverage", 0.8)
    if ranges is None:
        range_rows = [("low / high", "Not available for this run (no ranges.csv)")]
    else:
        ent = ranges[(ranges["level"] == "Entity") & (ranges["grain"] == "month")].set_index("band")
        example = ", ".join(f"{b.capitalize()} {ent.loc[b, 'low'] - 1:+.0%} / {ent.loc[b, 'high'] - 1:+.0%}"
                            for b in BANDS if b in ent.index)
        range_rows = [
            ("low / high", f"Reliability range: in the backtest, {cov:.0%} of past periods landed between low and high "
                           f"({(1 - cov) / 2:.0%} below low, {(1 - cov) / 2:.0%} above high). Measured per level "
                           f"(Total, Entity, Store), grain (day, ISO week, month) and horizon, on forecast dates from "
                           f"{rel.get('from_forecast_date')}. Actual days are fixed; only the forecast part has a "
                           f"range. "
                           f"Summary periods use the month range. Empty when the row is all actual"),
            ("Range example", f"Entity, one month: {example} around the forecast"),
            ("Ranges from", f"backtest run {rel.get('evidence_run')}")]
    rows = [
        ("Run", meta["run_id"]), ("Model", meta["model"]), ("Forecast date", meta["forecast_date"]),
        ("Data to (last actual day)", meta["data_end"]), ("Forecast from", meta["first_day"]),
        ("Forecast to", meta["last_day"]), ("Stores forecast", meta["stores"]),
        ("Tabs start", f"{start.date()}: actuals to the data end, then the forecast"),
        ("Tabs", "Summary (quarters, periods, full year), Monthly, Weekly (ISO), Daily; for Total, Entity and Store"),
        ("Promotions known to", f"{checks.get('promotions_known_to')} (no promotions assumed after it)"),
        ("Level correction (all bands)",
         ", ".join(f"{e} x{v['factor']:.3f}" for e, v in lc.get("factors", {}).items()) or "none"),
        ("horizon", band_text() + "; empty = actual"),
        ("source", "actual (raw ingoing visits of every store that traded, as reported, except the stores left "
                   "out below) or forecast"),
        ("visits", "Actual up to the data end, then the model's forecast"),
        ("adjusted_visits", "visits after the adjustments for announced disruptions (strikes, floods: the adjust % "
                            "in raw/calendar/disruptions.xlsx); equal to visits where nothing is adjusted. low, high, "
                            "last_year, change, lfl and actual_share are read on adjusted_visits"),
        ("adjustment", "adjusted_visits - visits"),
        ("adjustment_type", "Cause and event id of the adjustments in the row (see the list at the end)"),
        ("last_year", "Daily/Weekly: the same weekday 364 days earlier; Monthly/Summary: the same calendar dates a "
                      "year earlier. Includes forecast where last year falls after the data end"),
        ("change", "adjusted_visits / last_year - 1, all stores (openings and closures included; the stores left "
                   "out below are out of both years)"),
        ("lfl", "Like-for-like: store-days paired with the same weekday 364 days earlier, only where both days are "
                "clean (in/out gap < 10%, above the staff floor, no sensor fault or disruption; on forecast days the "
                "store has a forecast): the same store base both years. lfl = lfl_visits / lfl_last_year - 1"),
        ("stores", "Stores with traffic or a forecast (most on one day of the period)"),
        ("Periods", "P1 Jan-Apr, P2 May-Aug, P3 Sep-Dec"),
        ("Full year expected", "Actuals to date + forecast for the rest of the year; later years as far as the "
                               "horizon reaches (note column: 'to <date>')"),
        ("actual_share", "Share of the period's visits that are actual (the rest is forecast)"),
    ] + range_rows + adjustment_rows(adjustments) + excluded_rows(meta)
    return pd.DataFrame(rows, columns=["item", "value"])


PCT_COLS = {"change", "lfl", "actual_share"}
INT_COLS = {"visits", "adjusted_visits", "adjustment", "low", "high", "last_year", "lfl_visits", "lfl_last_year",
            "stores", "days"}
DATE_COLS = {"date", "first_day", "last_day"}


def write_excel(tables: dict[str, pd.DataFrame], path: Path) -> None:
    with pd.ExcelWriter(path, engine="xlsxwriter", datetime_format="yyyy-mm-dd", date_format="yyyy-mm-dd") as xw:
        wb = xw.book
        head = wb.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#1F3864", "text_wrap": True,
                              "valign": "top"})
        fmt = {"pct": wb.add_format({"num_format": "0.0%"}), "int": wb.add_format({"num_format": "#,##0"}),
               "date": wb.add_format({"num_format": "yyyy-mm-dd"}), "wrap": wb.add_format({"text_wrap": True})}
        for name, t in tables.items():
            t.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for j, col in enumerate(t.columns):
                ws.write(0, j, col, head)
                sample = t[col].head(300).astype(str)
                longest = sample.str.len().max()   # NaN on an empty table (D5)
                width = min(max(10, len(col) + 2, (0 if pd.isna(longest) else int(longest)) + 2), 28)
                f = fmt["pct"] if col in PCT_COLS else fmt["int"] if col in INT_COLS else \
                    fmt["date"] if col in DATE_COLS else None
                if name == "About":
                    width, f = (30, None) if j == 0 else (120, fmt["wrap"])
                ws.set_column(j, j, width, f)
            ws.freeze_panes(1, 0)
            if name != "About" and len(t):
                ws.autofilter(0, 0, len(t), len(t.columns) - 1)


def build_report(run_dir: Path, history: pd.DataFrame | None = None) -> Path:
    """Write forecast_<run_id>.xlsx into the run folder; returns its path."""
    meta = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
    store_day = pd.read_parquet(run_dir / "store_day.parquet")
    if history is None:
        history = pd.read_parquet(canonical_path(), columns=HISTORY_COLS)
    start = pd.Timestamp(pd.Timestamp(meta["forecast_date"]).year, 1, 1)
    end = pd.Timestamp(meta["last_day"])
    adjustments = load_for_run(run_dir)
    # Runs before C6 have no excluded_stores: their Excel rebuilds as it was delivered
    values = daily_values(store_day, history, pd.Timestamp(meta["data_end"]), adjustments,
                          list(meta.get("excluded_stores", {})))
    ranges = pd.read_csv(run_dir / "ranges.csv") if (run_dir / "ranges.csv").exists() else None
    tables = {"About": about_table(meta, start, ranges, adjustments)}
    for level in LEVELS:
        tables.update(level_tables(values, level, start, end, ranges))
    path = run_dir / f"forecast_{meta['run_id']}.xlsx"
    write_excel(tables, path)
    return path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="run id under outputs/forecasts/<model>/ (or its archive/)")
    parser.add_argument("--model", default="production", help="production, or one_off for a one-off run")
    args = parser.parse_args()
    path = build_report(find_run(output_dir("forecasts") / args.model, args.run))
    print(f"Excel → {path}")


if __name__ == "__main__":
    main()
