"""
evaluation/live.py

Live monitoring (plan step 8, Juan 2026-12-07): how the production forecasts the business used actually did, once
the days they forecast have happened. Reads every kept run (the latest and outputs/forecasts/production/archive/,
modelling/runs.py) and scores it the same way as the backtest (evaluation/metrics.py), against seasonal-naive (m0)
made at the same forecast date on the same days. A re-run on the same forecast date replaces the earlier run
(review fix C1, 2026-12-10): one forecast per forecast date, so its days count once in the scores, the alerts and the
level correction's evidence (modelling/forecast.py reads the runs through load_runs).

    python evaluation/live.py      # after each production run (run_monthly.py does it); also any time in between

What is scored
    rows       a run's store-days that have happened (date <= the last data day) and are target days (is_target = 1)
    forecast   yhat: the model's forecast after the level correction, before announced-disruption adjustments (those
               are a person's judgement, measured in disruptions.xlsx, not the model)
    m0         seasonal-naive fitted at the run's forecast date on the same history: the bar every model must beat
    levels     entity-day (the headline, Juan 2026-11-10) and total-day, bottom-up as in the backtest

Two views (review fix C9, Juan 2026-12-14), column `view` in live_wape.csv:
    clean      the rows above: target store-days, the score the forecast is judged on, comparable with the backtest
    raw        what a business user sees: every published forecast store-day that has happened against the raw count
               (visits_raw, as reported; a day without a count is 0), so broken sensors, flatlines, unplanned
               closures and the days the forecast published but the store did not trade all count. Worse than clean
               by construction; the gap is the part of the published total the clean score says nothing about. No
               alerts on it (a sensor fault is not drift)

Outputs (outputs/evaluation/live/)
    live_wape.csv  one row per view x run x band x level (x entity), with the days scored so far. Rewritten for the runs
                   still kept and never deleted for runs the archive rule has removed, so the record outlives the files
    alerts.csv     the bias alerts of the kept runs (below)

Bias alert (config `monitoring`): per run, entity (and total) and band, once the band has alert_min_days scored days:
actual / forecast over those days against the run's own reliability range for that level, a month and that band
(ranges.csv, the 80% range of the backtest). Outside it = "forecast too low" or "too high". By construction about 1
check in 5 lands outside by chance, so one alert is a flag to read; the same direction on two runs in a row
(`persistent`) is the signal to act on (re-check the level correction, the data, or a business change).

The three WAPEs (open item s, Juan 2026-11-04): per band and level, (1) the full backtest, (2) the backtest's recent
forecast dates (from headline_from, the headline), (3) live; each next to m0 on the same days.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.io import bands, output_dir  # noqa: E402
from evaluation.metrics import bias, wape  # noqa: E402
from modelling.backtest import (FALLBACK, forecast_at, last_data_day, latest_run, load_canonical,  # noqa: E402
                                load_config, make_model)
from modelling.runs import all_runs  # noqa: E402

RUN_COLS = ["store", "entity", "date", "forecast_date", "band", "h", "yhat", "yhat_model"]
LEVEL_KEYS = {"entity": ["entity", "date"], "total": ["date"]}
BANDS = list(bands())   # config/models.yaml `bands`, in horizon order


def live_dir() -> Path:
    return output_dir("live")


# ── the runs and what happened ────────────────────────────────────────────────

def latest_per_forecast_date(runs: pd.DataFrame) -> pd.DataFrame:
    """Only the latest run (highest run id) of each forecast date (C1): a re-run replaces the earlier run of the same
    date, so its days are not counted twice. Rows without a forecast date (the pooled 'all' rows) are kept."""
    latest = runs.groupby("forecast_date")["run_id"].transform("max")
    return runs[runs["forecast_date"].isna() | (runs["run_id"] == latest)]


def load_runs(model: str = "production", base: Path | None = None) -> pd.DataFrame:
    """Every kept run of the model, the latest per forecast date, store x day: RUN_COLS + run_id. yhat_model (the
    forecast before the level correction) is yhat where a run has no correction (the first run, 2026-11-25_1242)."""
    parts = []
    for p in all_runs(base or output_dir("forecasts") / model):
        if not (p / "store_day.parquet").exists():
            continue
        d = pd.read_parquet(p / "store_day.parquet")
        if "yhat_model" not in d:
            d["yhat_model"] = d["yhat"]
        parts.append(d[RUN_COLS].assign(run_id=p.name))
    if not parts:
        return pd.DataFrame(columns=RUN_COLS + ["run_id"])
    out = pd.concat(parts, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out["forecast_date"] = pd.to_datetime(out["forecast_date"])
    return latest_per_forecast_date(out).reset_index(drop=True)


def with_actuals(runs: pd.DataFrame, canonical: pd.DataFrame) -> pd.DataFrame:
    """The run rows that have happened (date <= the last data day), with visits and is_target."""
    truth = canonical[["store", "date", "visits", "visits_raw", "is_target"]]
    rows = runs[runs["date"] <= last_data_day(canonical)].merge(truth, on=["store", "date"], how="left")
    rows["is_target"] = rows["is_target"].fillna(0).astype(int)
    return rows


def add_m0(rows: pd.DataFrame, canonical: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """yhat_m0: seasonal-naive made at each run's forecast date (0.3 s a date), on the same rows."""
    if rows.empty:
        return rows.assign(yhat_m0=pd.Series(dtype=float))
    m0 = make_model(FALLBACK, cfg)
    parts = [forecast_at(m0, canonical, o, cfg["bands"], None)[["store", "date", "forecast_date", "yhat"]]
             for o in sorted(rows["forecast_date"].unique())]
    naive = pd.concat(parts, ignore_index=True).rename(columns={"yhat": "yhat_m0"})
    naive["forecast_date"] = pd.to_datetime(naive["forecast_date"])
    return rows.merge(naive, on=["store", "date", "forecast_date"], how="left")


def scored(rows: pd.DataFrame) -> pd.DataFrame:
    """Target store-days where both the forecast and m0 exist (the same days for both)."""
    return rows[(rows["is_target"] == 1) & rows["yhat"].notna() & rows["yhat_m0"].notna()]


def raw_view(rows: pd.DataFrame) -> pd.DataFrame:
    """C9: every forecast store-day that has happened (forecast and m0 both made), scored on the raw count: visits =
    visits_raw, 0 where the store has no count that day."""
    r = rows[rows["yhat"].notna() & rows["yhat_m0"].notna()]
    return r.assign(visits=r["visits_raw"].fillna(0.0))


def live_rows(canonical: pd.DataFrame, cfg: dict, model: str = "production") -> pd.DataFrame:
    """Scored store-days of every kept run, with m0."""
    return scored(add_m0(with_actuals(load_runs(model), canonical), canonical, cfg))


# ── scores ────────────────────────────────────────────────────────────────────

def level_scores(rows: pd.DataFrame, level: str, run_key: str = "run_id") -> dict:
    """WAPE and bias of yhat and m0 at entity-day or total-day: store-days summed per run and day first."""
    agg = rows.groupby([run_key, "band", *LEVEL_KEYS[level]], observed=True)[["visits", "yhat", "yhat_m0"]].sum()
    return {"periods": len(agg), "wape": wape(agg["visits"], agg["yhat"]), "bias": bias(agg["visits"], agg["yhat"]),
            "wape_m0": wape(agg["visits"], agg["yhat_m0"]), "bias_m0": bias(agg["visits"], agg["yhat_m0"])}


def live_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Per run (and all runs pooled, run_id 'all') x band: entity-day and total-day for the group, entity-day per
    entity. Columns: run_id, forecast_date, band, level, entity, store_days, periods, scored_from, scored_to,
    wape, bias, wape_m0, bias_m0."""
    out = []
    groups = [(r, g) for r, g in rows.groupby("run_id")] + ([("all", rows)] if not rows.empty else [])
    for run_id, g in groups:
        fd = g["forecast_date"].min() if run_id != "all" else pd.NaT
        for band, b in g.groupby("band", observed=True):
            parts = [("total", "ALL", b), ("entity", "ALL", b)] + [("entity", e, x) for e, x in b.groupby("entity")]
            for level, entity, x in parts:
                out.append({"run_id": run_id, "forecast_date": fd, "band": band, "level": level, "entity": entity,
                            "store_days": len(x), "scored_from": x["date"].min(), "scored_to": x["date"].max(),
                            **level_scores(x, level)})
    if not out:
        return pd.DataFrame()
    t = pd.DataFrame(out)
    order = {b: i for i, b in enumerate(BANDS)}
    return t.sort_values(["run_id", "band", "level", "entity"], key=lambda c: c.map(order) if c.name == "band" else c,
                         ignore_index=True)


def update_log(table: pd.DataFrame, path: Path, today: date | None = None) -> pd.DataFrame:
    """live_wape.csv: replace the rows of the runs in `table`, keep every other run's rows (runs the archive rule
    deleted keep their last scores), except a run a later re-run on its forecast date replaced (C1). Returns the
    whole log."""
    new = table.assign(updated=str(today or date.today()))
    if "view" not in new:
        new["view"] = "clean"
    if path.exists():
        old = pd.read_csv(path, parse_dates=["forecast_date", "scored_from", "scored_to"])
        old["view"] = old["view"].fillna("clean") if "view" in old else "clean"   # rows from before C9
        new = pd.concat([old[~old["run_id"].isin(new["run_id"])], new], ignore_index=True)
    new = latest_per_forecast_date(new)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.sort_values(["view", "run_id", "band", "level", "entity"]).to_csv(path, index=False)
    return new


# ── bias alerts ───────────────────────────────────────────────────────────────

def alerts(rows: pd.DataFrame, ranges: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    """Per run x band x (each entity and the total): actual / forecast on the band's scored days against the run's
    80% range for a month (ranges.csv). status ok / forecast too low / forecast too high; persistent when the same
    entity and band was out in the same direction on the run before (by forecast date)."""
    out = []
    for run_id, g in rows[rows["band"].isin(cfg["alert_bands"])].groupby("run_id"):
        rng = ranges.get(run_id)
        if rng is None:
            continue
        for band, b in g.groupby("band", observed=True):
            for level, entity, x in [("Total", "ALL", b)] + [("Entity", e, y) for e, y in b.groupby("entity")]:
                days = x["date"].nunique()
                if days < cfg["alert_min_days"]:
                    continue
                r = rng[(rng["level"] == level) & (rng["grain"] == "month") & (rng["band"] == band)]
                ratio = x["visits"].sum() / x["yhat"].sum()
                if r.empty:   # D5: the run's ranges.csv has no range for this band: say so, do not crash
                    r, status = {"low": float("nan"), "high": float("nan")}, "no range in ranges.csv"
                else:
                    r = r.iloc[0]
                    status = ("forecast too low" if ratio > r["high"] else "forecast too high" if ratio < r["low"]
                              else "ok")
                out.append({"run_id": run_id, "forecast_date": x["forecast_date"].min(), "band": band,
                            "entity": entity, "days": days, "scored_to": x["date"].max(),
                            "actual_vs_forecast": ratio - 1, "range_low": r["low"] - 1, "range_high": r["high"] - 1,
                            "status": status})
    a = pd.DataFrame(out)
    if a.empty:
        return a
    a = a.sort_values(["entity", "band", "forecast_date", "run_id"], ignore_index=True)
    prev = a.groupby(["entity", "band"])["status"].shift()
    a["persistent"] = a["status"].isin(["forecast too low", "forecast too high"]) & (a["status"] == prev)
    return a


def run_ranges(model: str = "production") -> dict[str, pd.DataFrame]:
    """Each kept run's ranges.csv (the 80% ranges it was published with)."""
    return {p.name: pd.read_csv(p / "ranges.csv") for p in all_runs(output_dir("forecasts") / model)
            if (p / "ranges.csv").exists()}


# ── the three WAPEs ───────────────────────────────────────────────────────────

def backtest_rows(model: str, cfg: dict) -> pd.DataFrame:
    """The model's and m0's latest backtest runs, scored store-days on which both forecast."""
    cols = ["store", "date", "forecast_date", "band", "yhat", "visits", "is_target"]
    run, naive_run = latest_run(model), latest_run(FALLBACK)
    p = pd.read_parquet(output_dir("backtest") / model / run / "predictions.parquet", columns=cols)
    n = pd.read_parquet(output_dir("backtest") / FALLBACK / naive_run / "predictions.parquet",
                        columns=["store", "date", "forecast_date", "yhat"]).rename(columns={"yhat": "yhat_m0"})
    rows = p.merge(n, on=["store", "date", "forecast_date"], how="inner")
    rows = rows.assign(entity=rows["store"].str[:4], run_id=rows["forecast_date"])
    return scored(rows).assign(backtest_run=run, naive_run=naive_run)


def three_wapes(live: pd.DataFrame, backtest: pd.DataFrame, headline_from: str) -> pd.DataFrame:
    """Per band x level: the full backtest, its recent forecast dates (from headline_from) and live, next to m0."""
    recent = backtest[backtest["forecast_date"] >= pd.Timestamp(headline_from)]
    sets = [("backtest, all forecast dates", backtest), (f"backtest, from {headline_from}", recent), ("live", live)]
    out = []
    for name, rows in sets:
        for band in BANDS:
            b = rows[rows["band"] == band]
            if b.empty:
                continue
            for level in LEVEL_KEYS:
                s = level_scores(b, level)
                out.append({"band": band, "level": level, "set": name, "forecasts": b["run_id"].nunique(),
                            "scored_to": b["date"].max(), **s})
    return pd.DataFrame(out)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    mon = cfg["monitoring"]
    canonical = load_canonical()
    every = add_m0(with_actuals(load_runs(mon["model"]), canonical), canonical, cfg)
    rows, raw = scored(every), raw_view(every)
    if rows.empty:
        print("No production run has scored days yet")
        return
    table = live_table(rows)
    raw_table = live_table(raw)
    log = update_log(pd.concat([table.assign(view="clean"), raw_table.assign(view="raw")], ignore_index=True),
                     live_dir() / "live_wape.csv")
    al = alerts(rows, run_ranges(mon["model"]), mon)
    al.to_csv(live_dir() / "alerts.csv", index=False)

    fmt = {"wape": "{:.4f}".format, "wape_m0": "{:.4f}".format, "bias": "{:+.1%}".format, "bias_m0": "{:+.1%}".format}
    show = table[(table["level"] == "entity") & (table["entity"] == "ALL")]
    print(f"Live entity-day WAPE per run and band (data to {last_data_day(canonical).date()}; m0 on the same days):")
    print(show[["run_id", "band", "store_days", "scored_from", "scored_to", "wape", "wape_m0", "bias", "bias_m0"]]
          .to_string(index=False, formatters=fmt))
    r = raw_table[(raw_table["level"] == "entity") & (raw_table["entity"] == "ALL")]
    print("\nThe same on the raw view (every published forecast day vs the raw count, C9):")
    print(r[["run_id", "band", "store_days", "wape", "wape_m0", "bias", "bias_m0"]].to_string(index=False,
                                                                                            formatters=fmt))
    if not al.empty:
        out = al[al["status"] != "ok"]
        print(f"\nBias alerts: {len(out)} of {len(al)} checks outside the 80% range, "
              f"{int(al['persistent'].sum())} persistent")
        if not out.empty:
            print(out[["run_id", "band", "entity", "days", "actual_vs_forecast", "range_low", "range_high", "status",
                       "persistent"]].to_string(index=False, formatters={
                           "actual_vs_forecast": "{:+.1%}".format, "range_low": "{:+.1%}".format,
                           "range_high": "{:+.1%}".format}))
    print(f"\nSaved → {live_dir() / 'live_wape.csv'} ({log['run_id'].nunique()} runs on record), "
          f"{live_dir() / 'alerts.csv'}")


if __name__ == "__main__":
    main()
