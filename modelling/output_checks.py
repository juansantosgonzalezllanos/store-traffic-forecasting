"""
modelling/output_checks.py

Checks on a production run's own outputs (review fix E1, Juan 2026-12-15): forecast.py runs them after the Excel is
written and before the run is finished, and writes them to run.yaml as `output_checks`; notebook 03 shows them. Each
check has a value, a threshold and a status. Only integrity stops the run (a broken output is never published: the
run stays <run_id>.partial, which nothing reads); the others warn, as judgement calls for a person to read.

    integrity  stop  no duplicate store-days, no missing or <= 0 forecast; entity_day and total_day add up to the stores
    excel      stop  the Excel's Total Daily forecast days equal the parquet's daily sums
    revision   warn  per entity-month: the change against the previous run's forecast of the same month, on the stores
                     both runs forecast (a store added or excluded is reported by forecast.py, not as a revision), on
                     months both runs forecast in full and this run holds in revision_bands (output_checks.revision_max)
    lfl        warn  per entity-month fully forecast: like-for-like vs last year, from the Excel (lfl_max)
    band_edge  warn  per entity: the year-on-year change over the edge_days after each band edge against the edge_days
                     before it (edge_step_max); a step there is the model's edge, not the business (C4). Days whose
                     day or day a year earlier is a public holiday or in 20 Dec - 6 Jan are left out: the same weekday
                     a year back misaligns Christmas (on run 2026-12-10_0027, 14 days with them gave -11% to -30% at
                     Mid's 6 January edge, 28 days without them -2% to +2% bar DK)

The archive's health is not checked here: the archive is its own step after the forecast (modelling/runs.py, A2),
which records what it moved in run.yaml and stops run_monthly when a move fails.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROUND_TOL = 1.0   # entity_day / total_day and the Excel round each row to whole visits
LY = pd.Timedelta(days=364)


def check(name: str, value: float | int, threshold: float | int, failed: bool, on_fail: str, detail=None) -> dict:
    out = {"check": name, "value": value, "threshold": threshold, "status": on_fail if failed else "pass"}
    if detail:
        out["detail"] = detail
    return out


def integrity(store_day: pd.DataFrame, entity_day: pd.DataFrame, total_day: pd.DataFrame) -> list[dict]:
    """The store-day forecast is whole and the published sums are its sums."""
    dups = int(store_day.duplicated(["store", "date"]).sum())
    missing = int(store_day["yhat"].isna().sum())
    not_positive = int((store_day["yhat"] <= 0).sum())
    ent = store_day.groupby(["entity", "date"])["yhat"].sum()
    gap_entity = float((entity_day.set_index(["entity", "date"])["yhat"] - ent).abs().max())
    gap_total = float((total_day.set_index("date")["yhat"] - store_day.groupby("date")["yhat"].sum()).abs().max())
    return [check("duplicate store-days", dups, 0, dups > 0, "stop"),
            check("store-days without a forecast", missing, 0, missing > 0, "stop"),
            check("store-days forecast <= 0", not_positive, 0, not_positive > 0, "stop"),
            check("entity_day vs the stores, largest daily gap", round(gap_entity, 1), ROUND_TOL,
                  not gap_entity <= ROUND_TOL, "stop"),
            check("total_day vs the stores, largest daily gap", round(gap_total, 1), ROUND_TOL,
                  not gap_total <= ROUND_TOL, "stop")]


def excel_matches(excel_total_daily: pd.DataFrame, store_day: pd.DataFrame) -> dict:
    """The Excel's forecast days (source = forecast) carry the parquet's daily sums (rounded). The parquet's days up
    to the data end (a forecast dated before it) show actuals in the Excel, so they are left out."""
    t = excel_total_daily.assign(date=pd.to_datetime(excel_total_daily["date"]))
    fc = t[t["source"] == "forecast"]
    xl = pd.Series(fc["visits"].to_numpy(dtype=float), index=fc["date"])
    pq = store_day.groupby("date")["yhat"].sum().round(0)
    last_actual = t.loc[t["source"] == "actual", "date"].max()
    if pd.notna(last_actual):
        pq = pq[pq.index > last_actual]
    both = pd.concat([xl.rename("excel"), pq.rename("parquet")], axis=1)
    gap = float((both["excel"] - both["parquet"]).abs().max()) if both.notna().all().all() else float("inf")
    return check("Excel Total Daily vs the parquet, largest daily gap", gap if np.isfinite(gap) else "days differ",
                 ROUND_TOL, not gap <= ROUND_TOL, "stop")


def full_months(store_day: pd.DataFrame, bands: list[str] | None = None) -> pd.DataFrame:
    """entity x month sums of the months the run forecasts on every day (and, if given, only in those bands)."""
    d = store_day.assign(month=store_day["date"].dt.to_period("M"))
    g = d.groupby(["entity", "month"]).agg(yhat=("yhat", "sum"), days=("date", "nunique"),
                                           in_bands=("band", lambda b: bands is None or b.isin(bands).all()))
    g = g[(g["days"] == g.index.get_level_values("month").days_in_month) & g["in_bands"]]
    return g[["yhat"]]


def revisions(store_day: pd.DataFrame, previous: pd.DataFrame | None, bands: list[str], max_change: float) -> dict:
    """Per entity-month held in `bands` by this run and forecast in full by both: this run / the previous - 1."""
    if previous is None or previous.empty:
        return check("revision vs the previous run", "no previous run", max_change, False, "warn")
    common = set(store_day["store"]) & set(previous["store"])
    both = full_months(store_day[store_day["store"].isin(common)], bands).join(
        full_months(previous[previous["store"].isin(common)]), rsuffix="_prev", how="inner")
    change = (both["yhat"] / both["yhat_prev"] - 1).round(4)
    out = change[change.abs() > max_change]
    worst = float(change.abs().max()) if len(change) else 0.0
    return check(f"revision vs the previous run, largest of {len(change)} entity-months", round(worst, 4), max_change,
                 len(out) > 0, "warn",
                 {f"{e} {m}": float(v) for (e, m), v in out.items()} or None)


def lfl(excel_entity_monthly: pd.DataFrame, max_change: float) -> dict:
    """Like-for-like vs last year of each entity-month that is all forecast (actual_share 0)."""
    m = excel_entity_monthly[(excel_entity_monthly["actual_share"] == 0) & excel_entity_monthly["lfl"].notna()]
    out = m[m["lfl"].abs() > max_change]
    worst = float(m["lfl"].abs().max()) if len(m) else 0.0
    return check(f"like-for-like vs last year, largest of {len(m)} entity-months", round(worst, 4), max_change,
                 len(out) > 0, "warn",
                 {f"{r.entity} {r.month}": round(float(r.lfl), 4) for r in out.itertuples()} or None)


def christmas(d: pd.Timestamp) -> bool:
    return (d.month == 12 and d.day >= 20) or (d.month == 1 and d.day <= 6)


def band_edges(daily: pd.DataFrame, store_day: pd.DataFrame, days: int, max_step: float,
               holidays: set[tuple[str, pd.Timestamp]] = frozenset()) -> dict:
    """daily: entity x date visits, actual then forecast (the Excel's base). At each band's first day e, per entity:
    (the `days` after e vs the same weekdays 364 days earlier) / (the `days` before e vs theirs) - 1, leaving out days
    whose day or day a year earlier is in `holidays` (entity, date) or around Christmas."""
    v = daily.set_index(["entity", "date"])["visits"]
    ly = LY
    steps = {}
    for band, first in store_day.groupby("band", sort=False)["date"].min().items():
        if first == store_day["date"].min():
            continue   # the first band: its "before" is the actuals
        after = pd.date_range(first, periods=days)
        before = pd.date_range(first - pd.Timedelta(days=days), periods=days)
        for e in daily["entity"].unique():
            def yoy(span: pd.DatetimeIndex) -> float:
                span = [d for d in span if not (christmas(d) or christmas(d - ly) or (e, d) in holidays
                                                or (e, d - ly) in holidays)]
                now, then = v.reindex([(e, d) for d in span]).sum(), v.reindex([(e, d - ly) for d in span]).sum()
                return now / then if then > 0 else np.nan
            steps[f"{e} into {band}"] = round(float(yoy(after) / yoy(before) - 1), 4)
    worst = max((abs(s) for s in steps.values() if np.isfinite(s)), default=0.0)
    out = {k: s for k, s in steps.items() if np.isfinite(s) and abs(s) > max_step}
    return check("year-on-year step at the band edges, largest", round(worst, 4), max_step, len(out) > 0, "warn",
                 out or None)


def run_checks(run_dir: Path, store_day: pd.DataFrame, previous_store_day: pd.DataFrame | None, daily: pd.DataFrame,
               excel: Path, cfg: dict, holidays: set[tuple[str, pd.Timestamp]] = frozenset()) -> dict:
    """Every check on a written (still .partial) run. daily: the Excel's entity x date base (actual, then forecast);
    holidays: (entity, date) public holidays. Returns {status: pass / warn / stop, checks: [...]}."""
    sheets = pd.read_excel(excel, sheet_name=["Total Daily", "Entity Monthly"])
    entity_day = pd.read_csv(run_dir / "entity_day.csv", parse_dates=["date"])
    total_day = pd.read_csv(run_dir / "total_day.csv", parse_dates=["date"])
    checks = integrity(store_day, entity_day, total_day) + [
        excel_matches(sheets["Total Daily"], store_day),
        revisions(store_day, previous_store_day, cfg["revision_bands"], cfg["revision_max"]),
        lfl(sheets["Entity Monthly"], cfg["lfl_max"]),
        band_edges(daily, store_day, cfg["edge_days"], cfg["edge_step_max"], holidays)]
    statuses = {c["status"] for c in checks}
    return {"status": "stop" if "stop" in statuses else "warn" if "warn" in statuses else "pass", "checks": checks}
