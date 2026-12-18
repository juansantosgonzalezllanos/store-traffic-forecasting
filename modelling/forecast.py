"""
modelling/forecast.py

The production forecast (plan step 7b): the backtest's step for one forecast date, run into the future.
    0. checks before the run: the code is committed and git can name it (stop otherwise; a one-off only warns),
       run.yaml records the commit, the data read and the package versions (backtest.provenance); the canonical
       table is built from the latest features and data (stop otherwise);
       warnings for old data, forecast stores without traffic in the last 28 days, forecast stores with traffic but no
       valid day in the last 28 days (a counter reading wrongly, B1), stores whose like-for-like over 8 weeks moved
       25% or more against their country (B2; 40% or more stops the run until a person decides: config
       `level_shift`), stores added or dropped since the
       previous run, a promotion calendar ending within PROMO_AHEAD_DAYS, announced disruptions without an `adjust`
    1. forecast date o = the last data day (or --forecast-date, never later)
    2. fit the model on canonical rows dated <= o and forecast every store known on o (a target day by then,
       not excluded) for o+1 ... o+548, on the canonical's forecast rows (closed Sundays, ES/DK Sundays closed
       last year and always-closed holidays are not there): backtest.forecast_at, the backtest's own code
    3. where the model has nothing, seasonal-naive fitted on the same history (a combination such as
       `production` already fills each member's gaps itself)
    4. models listed in config `level_correction`: the per-entity level correction, from the model's kept production
       runs vs actuals, and its latest backtest run where no run covers a day (yhat_model keeps the model's forecast,
       level_factor the factor; factors and evidence recorded in run.yaml)
    5. reliability ranges (config `reliability`) from the latest backtest run: ranges.csv, used by the Excel
    6. announced disruptions (modelling/adjustments.py): adjustments.csv from the adjust % in disruptions.xlsx; the
       forecast itself (store_day, entity_day, total_day) stays the model's, the Excel adds adjusted_visits
    7. output checks (modelling/output_checks.py, E1): integrity and Excel = parquet stop the run before it is
       finished (it stays .partial); revisions, like-for-like and band-edge steps warn; all in run.yaml output_checks
    8. nothing is archived here: models listed in config `archive` are archived by the next step,
       python modelling/runs.py (run_monthly's `archive` step; A2, 2026-12-08), so a failed forecast moves nothing
Writes outputs/forecasts/<model>/<run_id>/ (store_day.parquet, entity_day.csv, total_day.csv, run.yaml with
excluded_stores (F1's list and reasons at run time),
adjustments.csv and the business Excel forecast_<run_id>.xlsx from modelling/forecast_report.py) and the fitted model to
models/<model>/<run_id>/model.pkl. No run is overwritten. Everything is first written to <run_id>.partial and renamed
only when complete (A2): a crash leaves no half-written run, only a .partial folder the next run reports.

    python modelling/forecast.py                  # production, forecast date = last data day
    python modelling/forecast.py --model xgboost  # any block in config/models.yaml
    python modelling/forecast.py --one-off black_friday_2027   # a one-off: outputs/forecasts/one_off/<run_id>_<name>/,
                                                  # never archived, and it does not move the production runs
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.canonical.build_canonical import FEATURES, check_fresh  # noqa: E402
from data.feature_engineering.f1_operational_clean import EXCLUDED_STORES  # noqa: E402
from data.io import canonical_path, disruptions_path, feature_path, models_dir, output_dir  # noqa: E402
from data.io import horizon_days as full_horizon  # noqa: E402
from evaluation.live import LEVEL_KEYS, load_runs, with_actuals  # noqa: E402
from modelling.backtest import (FALLBACK, code_state_problem, forecast_at, git_state, last_data_day,  # noqa: E402
                                latest_run, load_canonical, load_config, make_model, provenance, stores_at)
from modelling.adjustments import summary as adjustment_summary  # noqa: E402
from modelling.adjustments import write_for_run as write_adjustments  # noqa: E402
from modelling.forecast_report import HISTORY_COLS, build_report, daily_values  # noqa: E402
from modelling.interface import ForecastModel  # noqa: E402
from modelling.level_correction import (apply, closed_shares, closures, entity_factors, evidence_from,  # noqa: E402
                                        merge_evidence, recent_forecasts)
from modelling.output_checks import run_checks  # noqa: E402
from modelling.reliability import range_table  # noqa: E402
from modelling.runs import run_dirs  # noqa: E402

DEFAULT_MODEL = "production"
ONE_OFF = "one_off"   # outputs/forecasts/one_off/<run_id>_<name>/: never archived (Juan, 2026-12-07)
SILENT_DAYS = 28      # a forecast store without traffic for this long is flagged (the GB011017 case, 2026-11-19)
DARK_DAYS = 28        # with traffic but no valid day for this long is flagged too (the IT011013 case, B1 2026-12-08)
STALE_DATA_DAYS = 7   # data older than this on the run day is flagged
PROMO_AHEAD_DAYS = 90  # monthly runs: a promotion calendar ending sooner than this is flagged (none assumed after it)
PARTIAL = ".partial"  # a run still being written: not a run id, so nothing reads it (A2, 2026-12-08)


# ── checks before the run ─────────────────────────────────────────────────────

def check_canonical_current(canonical: Path, feature_paths: list[Path]) -> None:
    """Stop if the canonical table is older than a feature (built before the last feature rebuild)."""
    built = canonical.stat().st_mtime
    older = [p.stem for p in feature_paths if p.stat().st_mtime > built]
    if older:
        raise RuntimeError(f"Rebuild the canonical table: older than {', '.join(older)}")


def silent_stores(canonical: pd.DataFrame, stores: list[str], o: pd.Timestamp, days: int = SILENT_DAYS) -> dict:
    """Forecast stores whose last traffic day is `days` or more before o: {store: last day with traffic}."""
    seen = canonical[(canonical["date"] <= o) & canonical["visits_raw"].notna() & canonical["store"].isin(stores)]
    last = seen.groupby("store")["date"].max().reindex(stores)
    quiet = last[~(last > o - pd.Timedelta(days=days))]
    return {s: (None if pd.isna(d) else str(d.date())) for s, d in quiet.items()}


def dark_stores(canonical: pd.DataFrame, stores: list[str], o: pd.Timestamp, days: int = DARK_DAYS) -> dict:
    """Forecast stores that still send traffic but have no valid (target) day in the `days` before o: a counter
    reading too little or wrongly, which silent_stores misses (B1, 2026-12-08: IT011013 from 17 Sep 2026, about 65 a
    day against ~2,500, every day `lt_tx`). Stores with no traffic at all are silent_stores, not listed again.
    {store: {last_valid_day, raw_per_day, main_reason}}: a warning to look at, the store is still forecast."""
    win = canonical[(canonical["date"] > o - pd.Timedelta(days=days)) & (canonical["date"] <= o)
                    & canonical["store"].isin(stores)]
    by = win.groupby("store")
    dark = by["visits_raw"].count().gt(0) & by["is_target"].sum().eq(0)
    out = {}
    for s in sorted(dark[dark].index):
        w = win[win["store"] == s]
        valid = canonical.loc[(canonical["store"] == s) & (canonical["date"] <= o) & (canonical["is_target"] == 1),
                              "date"]
        out[s] = {"last_valid_day": None if valid.empty else str(valid.max().date()),
                  "raw_per_day": int(round(w["visits_raw"].mean())),
                  "main_reason": str(w["state_reason"].mode().iloc[0])}
    return out


def level_shifts(canonical: pd.DataFrame, stores: list[str], o: pd.Timestamp, cfg: dict) -> dict:
    """Forecast stores whose like-for-like change over the last cfg weeks, against their country's, is warn or more
    (B2, Juan 2026-12-09: GB011019 at -46% on days labelled clean, its country -4%, and nothing flagged it). Like for
    like: the store's valid days in the window whose day 364 days earlier (same weekday) was valid too; a store with
    fewer than cfg min_days such days is not measured. Country: the same, over all its stores' matched days, so a
    whole country moving (a holiday shift, the economy) is not a store problem.
    {store: {lfl, country_lfl, vs_country, days, level (warn | stop | accepted)}}: stop is the run's stop (main)
    unless a person accepted the change in config level_shift.accepted."""
    win = canonical[(canonical["date"] > o - pd.Timedelta(weeks=cfg["weeks"])) & (canonical["date"] <= o)
                    & (canonical["is_target"] == 1)]
    before = canonical.loc[canonical["is_target"] == 1, ["store", "date", "visits"]]
    m = win[["store", "entity", "date", "visits"]].merge(
        before.assign(date=before["date"] + pd.Timedelta(days=364)), on=["store", "date"], suffixes=("", "_1y"))
    country = m.groupby("entity")["visits"].sum() / m.groupby("entity")["visits_1y"].sum() - 1
    by = m[m["store"].isin(stores)].groupby("store")
    t = pd.DataFrame({"entity": by["entity"].first(), "days": by.size(),
                      "lfl": by["visits"].sum() / by["visits_1y"].sum() - 1})
    t = t[t["days"] >= cfg["min_days"]]
    t["country_lfl"] = t["entity"].map(country)
    t["vs_country"] = (1 + t["lfl"]) / (1 + t["country_lfl"]) - 1
    out = {}
    for s, r in t[t["vs_country"].abs() >= cfg["warn"]].sort_values("vs_country").iterrows():
        level = ("warn" if abs(r["vs_country"]) < cfg["stop"]
                 else "accepted" if s in (cfg.get("accepted") or {}) else "stop")
        out[s] = {"lfl": round(float(r["lfl"]), 3), "country_lfl": round(float(r["country_lfl"]), 3),
                  "vs_country": round(float(r["vs_country"]), 3), "days": int(r["days"]), "level": level}
    return out


def check_level_shifts(shifts: dict, cfg: dict, one_off: bool) -> None:
    """Stop before fitting on a store whose level moved stop or more against its country and nobody has decided on
    it (B2, Juan 2026-12-09): a broken sensor goes to F1's EXCLUDED_STORES with a reason, a real change to config
    level_shift.accepted; then run again. A one-off run only warns."""
    stop = {s: v for s, v in shifts.items() if v["level"] == "stop"}
    if not stop:
        return
    listed = "; ".join(f"{s} {v['vs_country']:+.0%} vs its country ({v['lfl']:+.0%}, country {v['country_lfl']:+.0%}, "
                       f"{v['days']} days)" for s, v in stop.items())
    msg = (f"like-for-like over {cfg['weeks']} weeks moved {cfg['stop']:.0%} or more against the country: {listed}. "
           "Decide per store: a broken sensor -> EXCLUDED_STORES in data/feature_engineering/f1_operational_clean.py "
           "with a reason (then rebuild); a real change -> config/models.yaml level_shift.accepted")
    if one_off:
        print(f"WARNING (one-off run, not stopped): {msg}")
        return
    raise RuntimeError(f"Stopped before the run: {msg}, then run again")


def store_changes(stores: list[str], previous_run: Path | None) -> dict:
    """Stores forecast now but not in the previous run (opened, back from an exclusion) and the reverse (closed,
    excluded, or no target day yet): a change in the store base moves the entity totals."""
    if previous_run is None:
        return {"previous_run": None, "new": [], "dropped": []}
    before = set(pd.read_parquet(previous_run / "store_day.parquet", columns=["store"])["store"])
    return {"previous_run": previous_run.name, "new": sorted(set(stores) - before),
            "dropped": sorted(before - set(stores))}


def announced_without_adjust(o: pd.Timestamp, path: Path | None = None) -> list[str]:
    """Announced disruptions ending after o whose `adjust` is blank: a person has not decided on them yet (0 is a
    decision: "no adjustment"; build_disruptions.py fills suggested_adjust)."""
    ev = pd.read_excel(path or disruptions_path(), sheet_name="Events")
    if "adjust" not in ev:
        return []
    open_ = (ev["status"].astype(str).str.strip().str.lower() == "announced") & ev["adjust"].isna() \
        & (pd.to_datetime(ev["date_to"]) > o)
    return ev.loc[open_, "event_id"].astype(str).tolist()


def horizon_cut(canonical: pd.DataFrame, o: pd.Timestamp, horizon_days: int) -> str | None:
    """The last forecast row's date when the canonical's future rows end before o + horizon_days, else None. The
    calendar (F2), the store grid (F3) and the promotions (F6) run to 2028-12-31: from a forecast date of about
    2027-07-03 the 18 months would be cut silently, so the calendar must be extended before then."""
    last = canonical["date"].max()
    return None if last >= o + pd.Timedelta(days=horizon_days) else str(last.date())


def preflight(canonical: pd.DataFrame, o: pd.Timestamp, data_end: pd.Timestamp, today: pd.Timestamp,
              previous_run: Path | None = None, events_path: Path | None = None, horizon_days: int | None = None,
              shift_cfg: dict | None = None) -> dict:
    """Warnings worth reading before using the forecast (the stops are in check_* and main)."""
    promo = canonical.loc[canonical["promo_active"] == 1, "date"]
    promo_end = None if promo.empty else promo.max()
    # Only stores with days to forecast: closed stores are known on o but have no future rows
    forecast = set(canonical.loc[canonical["date"] > o, "store"])
    stores = [s for s in stores_at(canonical, o) if s in forecast]
    return {
        "data_age_days": int((today - data_end).days),
        "data_is_old": bool((today - data_end).days > STALE_DATA_DAYS),
        "silent_stores": silent_stores(canonical, stores, o),
        "dark_stores": dark_stores(canonical, stores, o),
        "level_shifts": level_shifts(canonical, stores, o, shift_cfg) if shift_cfg else {},
        # Days after this have no promotions: a business assumption until the calendar is extended
        "promotions_known_to": None if promo_end is None else str(promo_end.date()),
        "promotions_end_soon": bool(promo_end is None or (promo_end - o).days < PROMO_AHEAD_DAYS),
        "stores_vs_previous_run": store_changes(stores, previous_run),
        "announced_without_adjust": announced_without_adjust(o, events_path),
        "horizon_cut_at": horizon_cut(canonical, o, horizon_days or full_horizon()),
    }


# ── forecast and outputs ──────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def backtest_evidence(model_name: str) -> tuple[Path, pd.DataFrame]:
    """The model's latest backtest run: its folder and predictions (1.2M rows). Read once, for the level correction and
    the ranges; they only read it."""
    run_dir = output_dir("backtest") / model_name / latest_run(model_name)
    return run_dir, pd.read_parquet(run_dir / "predictions.parquet")


def empty_evidence() -> pd.DataFrame:
    """Evidence with no rows but the right types, so the date arithmetic downstream works on a first run."""
    return pd.DataFrame({"forecast_date": pd.Series(dtype="datetime64[ns]"), "entity": pd.Series(dtype=object),
                         "date": pd.Series(dtype="datetime64[ns]"), "yhat": pd.Series(dtype=float),
                         "visits": pd.Series(dtype=float)})


def live_evidence(model_name: str, canonical: pd.DataFrame, o: pd.Timestamp) -> tuple[pd.DataFrame, list[str]]:
    """Entity-day evidence from the kept runs made before o (the forecasts the business got; the latest per forecast
    date, C1) and their run ids."""
    runs = load_runs(model_name)
    runs = runs[runs["forecast_date"] < o]
    if runs.empty:   # the first run: no kept run yet, evidence from the backtest only
        return empty_evidence(), []
    return evidence_from(with_actuals(runs, canonical)), sorted(runs["run_id"].unique())


def level_correct(store_day: pd.DataFrame, model_name: str, canonical: pd.DataFrame, o: pd.Timestamp,
                  lc: dict) -> tuple[pd.DataFrame, dict]:
    """The per-entity level correction (modelling/level_correction.py) from the model's forecasts of the last
    window_days before o, made at most max_ahead_days ahead (C3): the kept production runs first (config evidence:
    live), the latest backtest run on the entity-days no run covers. Returns the corrected forecast and what to record
    in run.yaml."""
    run_dir, backtest = backtest_evidence(model_name)
    # The horizon rule before merging, so a run that forecast a day only from far ahead does not hide the backtest's
    # recent forecasts of it
    evidence = recent_forecasts(evidence_from(backtest), lc["max_ahead_days"])
    live_runs: list[str] = []
    if lc["evidence"] == "live":   # required (C7): agreed live
        live, live_runs = live_evidence(model_name, canonical, o)
        evidence = merge_evidence(recent_forecasts(live, lc["max_ahead_days"]), evidence)
    else:
        evidence = evidence.assign(source="backtest")
    closed = closures(canonical)
    factors = entity_factors(evidence, o, closed, closed_shares(canonical, closed, lc["window_days"]), lc,
                             sorted(store_day["entity"].unique()))
    window = evidence[(evidence["forecast_date"] < o) & (evidence["date"] <= o)
                      & (evidence["date"] > o - pd.Timedelta(days=lc["window_days"]))]
    days = window.drop_duplicates(["entity", "date"])["source"].value_counts()
    bt_end = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))["data_end"]
    info = {"evidence": lc["evidence"], "evidence_runs_live": live_runs,
            "evidence_entity_days": {"live": int(days.get("live", 0)), "backtest": int(days.get("backtest", 0))},
            "evidence_run": run_dir.name, "evidence_data_end": bt_end,
            # Under half the window covered for some entity: the factor rests on too few days (runs missed, old
            # backtest)
            "evidence_is_old": bool((factors["evidence_days"] < lc["window_days"] // 2).any()),
            "factors": {r.entity: {"factor": float(r.factor), "raw": float(r.raw), "shrink": float(r.shrink),
                                   "closed_share": float(r.closed_share), "evidence_days": int(r.evidence_days)} for r in factors.itertuples()}}
    return apply(store_day, factors, lc["bands"]), info


def reliability_ranges(model_name: str, rel: dict) -> tuple[pd.DataFrame, dict]:
    """Ranges from the model's latest backtest run (modelling/reliability.py); saved as ranges.csv in the run."""
    run_dir, backtest = backtest_evidence(model_name)
    return range_table(backtest, rel), {"evidence_run": run_dir.name, "coverage": rel["coverage"],
                                        "from_forecast_date": str(rel["from_forecast_date"])}


def aggregate(store_day: pd.DataFrame, level: str) -> pd.DataFrame:
    """Bottom-up sums. Every store on a day shares h and band, so they are carried along. A store-day with no
    forecast at all is left out of the sum and counted in stores_missing."""
    src = store_day["source"].astype(str)
    d = store_day.assign(from_m0=src.str.startswith("naive:"), part_m0=src.eq("part_naive"),
                         missing=store_day["yhat"].isna())
    out = d.groupby(LEVEL_KEYS[level], observed=True).agg(
        band=("band", "first"), h=("h", "first"), yhat=("yhat", "sum"), stores=("store", "nunique"),
        stores_from_m0=("from_m0", "sum"), stores_part_m0=("part_m0", "sum"),
        stores_missing=("missing", "sum")).reset_index()
    out["yhat"] = out["yhat"].round(0)
    return out


def check_code_committed(state: dict, one_off: bool) -> None:
    """Stop a run whose code git cannot name (A1, 2026-12-08, Juan): run.yaml must say exactly which code made the
    forecast. A one-off only warns: it is never the business forecast and is never archived."""
    problem = code_state_problem(state)
    if problem is None:
        return
    if not one_off:
        raise RuntimeError(f"Stopped before the run: {problem}, then run again")
    print(f"WARNING: {problem}. One-off run: it goes on; run.yaml records it.")


def run_meta(store_day: pd.DataFrame, model: ForecastModel, model_name: str, run_id: str, o: pd.Timestamp,
             data_end: pd.Timestamp, checks: dict, cfg: dict, seconds: float, prov: dict) -> dict:
    src = store_day["source"].astype(str)
    return {
        "model": model_name, "run_id": run_id, **prov, "forecast_date": str(o.date()),
        "data_end": str(data_end.date()), "first_day": str(store_day["date"].min().date()),
        "last_day": str(store_day["date"].max().date()), "rows": len(store_day),
        "stores": int(store_day["store"].nunique()),
        # C6: the stores left out for an untrusted sensor, with the reason; the Excel leaves their actuals out too
        "excluded_stores": dict(EXCLUDED_STORES),
        "pct_from_m0": round(float(src.str.startswith("naive:").mean()), 4),
        "pct_part_m0": round(float(src.eq("part_naive").mean()), 4),
        "rows_missing": int(store_day["yhat"].isna().sum()), "seconds": round(seconds, 1),
        "checks": checks, "bands": cfg["bands"],
        "model_config": cfg["models"][model_name],
        "member_configs": {m: cfg["models"][m] for m in getattr(model, "members", [])},
    }


def unfinished_runs(base: Path) -> list[str]:
    """.partial folders left by a run that crashed before finish(): never read by anything, only reported."""
    return sorted(p.name for p in base.glob(f"*{PARTIAL}")) if base.exists() else []


def run_folder(model_name: str, run_id: str, one_off: str | None) -> str:
    """Where a run lives under outputs/forecasts/ and models/: <model>/<run_id>, or one_off/<run_id>_<name>."""
    return f"{ONE_OFF}/{run_id}_{one_off}" if one_off else f"{model_name}/{run_id}"


def write_meta(run_dir: Path, meta: dict) -> None:
    with open(run_dir / "run.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, sort_keys=False, default_flow_style=None)


def save(store_day: pd.DataFrame, model: ForecastModel, meta: dict, folder: str) -> Path:
    """Write the run into <folder>.partial (outputs and model alike); finish() gives it its real name once every file
    is written. Returns the .partial output folder, where the rest of the run is written."""
    run_dir = output_dir("forecasts") / (folder + PARTIAL)
    if (output_dir("forecasts") / folder).exists() or run_dir.exists():
        # D5: run ids are to the minute, so a second run in the same minute meets the first one's folder
        raise FileExistsError(f"Run {folder} already exists (or its .partial folder): a run id is the minute the run "
                              f"started, so two runs in the same minute collide. Wait a minute and start again")
    run_dir.mkdir(parents=True)
    store_day.to_parquet(run_dir / "store_day.parquet", index=False)
    for level in LEVEL_KEYS:
        aggregate(store_day, level).to_csv(run_dir / f"{level}_day.csv", index=False)
    model.save(models_dir() / (folder + PARTIAL) / "model.pkl")
    write_meta(run_dir, meta)
    return run_dir


def finish(folder: str) -> Path:
    """Rename a complete run from <folder>.partial to <folder>: the model first, then the outputs (the folder that
    makes it a run). Until this point a crash leaves only .partial folders, which are not run ids, so the archive,
    monitoring and the level correction never read a half-written run (A2, 2026-12-08)."""
    partial = output_dir("forecasts") / (folder + PARTIAL)
    # The files this run wrote (C2): anything else later found in its folder is hand-made, and the archive step moves
    # it to outputs/ad_hoc/ instead of deleting it with the run
    meta = yaml.safe_load((partial / "run.yaml").read_text(encoding="utf-8"))
    meta["files"] = sorted(p.name for p in partial.iterdir())
    write_meta(partial, meta)
    for base in (models_dir(), output_dir("forecasts")):
        os.rename(base / (folder + PARTIAL), base / folder)
    return output_dir("forecasts") / folder


def output_checks(run_dir: Path, excel: Path, store_day: pd.DataFrame, previous_run: Path | None,
                  canonical: pd.DataFrame, data_end: pd.Timestamp, adjustments: pd.DataFrame, meta: dict,
                  cfg: dict) -> dict:
    """E1: the checks on this run's written outputs (modelling/output_checks.py), against the previous finished run.
    The entity x day base is the Excel's: actuals of the forecast's stores (C6), then the forecast with adjustments."""
    prev = (pd.read_parquet(previous_run / "store_day.parquet", columns=["store", "entity", "date", "yhat", "band"])
            if previous_run else None)
    values = daily_values(store_day, canonical[HISTORY_COLS], data_end, adjustments, list(meta["excluded_stores"]))
    daily = values.groupby(["entity", "date"], as_index=False)["value"].sum().rename(columns={"value": "visits"})
    hol = canonical.loc[canonical["is_public_holiday"] == 1, ["store", "date"]]
    holidays = set(zip(hol["store"].str[:4], hol["date"]))
    return run_checks(run_dir, store_day, prev, daily, excel, cfg, holidays)


def print_output_checks(oc: dict) -> None:
    print(f"\nOutput checks (E1): {oc['status']}")
    for c in oc["checks"]:
        flag = "" if c["status"] == "pass" else f"  <- {c['status'].upper()}"
        print(f"  {c['check']}: {c['value']} (threshold {c['threshold']}){flag}")
        for k, v in (c.get("detail") or {}).items():
            print(f"      {k}: {v:+.1%}" if isinstance(v, float) else f"      {k}: {v}")


def report(store_day: pd.DataFrame, checks: dict) -> None:
    s = store_day.assign(from_m0=store_day["source"].astype(str).str.startswith("naive:"))
    print("\nBy band: days, stores, share fully from seasonal-naive, missing")
    print(s.groupby("band", sort=False).agg(first=("date", "min"), last=("date", "max"), stores=("store", "nunique"),
                                            from_m0=("from_m0", "mean"),
                                            missing=("yhat", lambda x: int(x.isna().sum())))
          .to_string(formatters={"from_m0": "{:.1%}".format}))
    month = s[s["date"] < s["date"].min() + pd.DateOffset(months=3)]
    print("\nFirst three months, forecast visits by entity and month (thousands):")
    per_month = month.groupby(["entity", month["date"].dt.to_period("M")])["yhat"].sum().unstack()
    print((per_month / 1000).round(1).to_string())
    sv = checks["stores_vs_previous_run"]
    print(f"\nChecks: data {checks['data_age_days']} days old{' (OLD)' if checks['data_is_old'] else ''}; "
          f"promotions known to {checks['promotions_known_to']} (none after)"
          f"{f' (WARNING: within {PROMO_AHEAD_DAYS} days)' if checks['promotions_end_soon'] else ''}; "
          f"stores without traffic for {SILENT_DAYS}+ days: {checks['silent_stores'] or 'none'}")
    dark = checks.get("dark_stores") or {}
    print(f"Stores with traffic but no valid day for {DARK_DAYS}+ days (sensor?): "
          + ("none" if not dark else "; ".join(f"{s} (last valid {v['last_valid_day']}, {v['raw_per_day']} a day, "
                                               f"{v['main_reason']})" for s, v in dark.items())))
    shifts = checks.get("level_shifts") or {}
    print("Stores whose like-for-like moved against their country (B2): "
          + ("none" if not shifts
             else "; ".join(f"{s} {v['vs_country']:+.0%} ({v['level']})" for s, v in shifts.items())))
    print(f"Stores vs the previous run ({sv['previous_run']}): new {sv['new'] or 'none'}, "
          f"dropped {sv['dropped'] or 'none'}")
    print(f"Announced disruptions without an adjust %: {checks['announced_without_adjust'] or 'none'}")
    if checks.get("horizon_cut_at"):
        print(f"WARNING: the forecast ends on {checks['horizon_cut_at']}, before its full horizon: extend the calendar "
              "(F2, F3, F6 end on 2028-12-31)")
    lc = checks.get("level_correction")
    if lc:
        print(f"Level correction evidence: {lc['evidence_entity_days']} entity-days (live runs "
              f"{lc['evidence_runs_live'] or 'none'}){' (WARNING: thin)' if lc['evidence_is_old'] else ''}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--forecast-date", help="default: the last data day")
    parser.add_argument("--one-off", metavar="NAME",
                        help="a one-off run: outputs/forecasts/one_off/<run_id>_<NAME>/, never archived")
    args = parser.parse_args()

    # First, before minutes of fitting; taken once: edits made during the run do not change the running code
    git = git_state()
    check_code_committed(git, bool(args.one_off))
    check_fresh()   # every feature built from its latest inputs
    check_canonical_current(canonical_path(), [feature_path(n) for n in FEATURES])
    prov = provenance(git)   # code, data and packages, taken before the canonical is read
    cfg = load_config()
    canonical = load_canonical()
    data_end = last_data_day(canonical)
    o = pd.Timestamp(args.forecast_date) if args.forecast_date else data_end
    if o > data_end:
        raise ValueError(f"Forecast date {o.date()} is after the last data day {data_end.date()}")
    previous = run_dirs(output_dir("forecasts") / args.model)
    checks = preflight(canonical, o, data_end, pd.Timestamp.today().normalize(), previous[-1] if previous else None,
                       shift_cfg=cfg["level_shift"])
    check_level_shifts(checks["level_shifts"], cfg["level_shift"], bool(args.one_off))
    checks["unfinished_runs"] = unfinished_runs(output_dir("forecasts") / args.model)
    if checks["unfinished_runs"]:
        print(f"WARNING: unfinished runs from an earlier crash (never used; delete them by hand): "
              f"{checks['unfinished_runs']}")

    run_id = datetime.now().strftime("%Y-%m-%d_%H%M")
    folder = run_folder(args.model, run_id, args.one_off)
    print(f"Forecast {args.model}, run {run_id}, forecast date {o.date()}, data to {data_end.date()}")
    start = time.time()
    model = make_model(args.model, cfg)
    fallback = None if args.model == FALLBACK else make_model(FALLBACK, cfg)
    store_day = forecast_at(model, canonical, o, cfg["bands"], fallback)
    lc = cfg.get("level_correction")
    if lc and args.model in lc["models"]:
        store_day, checks["level_correction"] = level_correct(store_day, args.model, canonical, o, lc)
        print("Level correction factors:", {e: v["factor"] for e, v in checks["level_correction"]["factors"].items()})
    ranges = None
    if cfg.get("reliability"):
        ranges, checks["reliability"] = reliability_ranges(args.model, cfg["reliability"])
    report(store_day, checks)
    meta = run_meta(store_day, model, args.model, run_id, o, data_end, checks, cfg, time.time() - start, prov)
    if args.one_off:
        meta["one_off"] = args.one_off
    run_dir = save(store_day, model, meta, folder)
    if ranges is not None:
        ranges.to_csv(run_dir / "ranges.csv", index=False)
    adj = write_adjustments(run_dir)
    print("\nAnnounced-disruption adjustments:",
          "none" if adj.empty else "\n" + adjustment_summary(adj).to_string(index=False))
    excel = build_report(run_dir, canonical[HISTORY_COLS]).name
    meta["output_checks"] = output_checks(run_dir, run_dir / excel, store_day, previous[-1] if previous else None,
                                          canonical, data_end, adj, meta, cfg["output_checks"])
    write_meta(run_dir, meta)
    print_output_checks(meta["output_checks"])
    if meta["output_checks"]["status"] == "stop":
        # E1: a broken output is never published; the .partial folder stays for inspection and is reported next run
        raise RuntimeError(f"Output checks failed (stop): the run is left as {run_dir.name}, not published. Read the "
                           "checks above and its run.yaml, fix the cause, run again")
    run_dir = finish(folder)   # every file written and checked: only now is it a run
    print(f"\nSaved → {run_dir}\nModel → {models_dir() / folder / 'model.pkl'}\nExcel → {run_dir / excel}")
    arc = cfg.get("archive")
    if arc and args.model in arc["models"] and not args.one_off:
        # A separate step (A2): this run is complete whatever happens to the archive
        print(f"Next: python modelling/runs.py --model {args.model}   (archives the previous runs; run_monthly does "
              "it as its `archive` step)")


if __name__ == "__main__":
    main()
