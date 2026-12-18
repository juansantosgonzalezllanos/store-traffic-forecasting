"""
tests/test_output_checks.py

modelling/output_checks.py (review fix E1): integrity and Excel = parquet stop a run; revisions (same stores only),
like-for-like and band-edge steps warn; the run's status is the worst of its checks.
"""

import pandas as pd

from modelling import output_checks as oc

DAYS = pd.date_range("2027-01-01", "2027-04-30")


def store_day(level: float = 100.0, stores=("GB011054", "GB011055", "DK011020"), band_from=None) -> pd.DataFrame:
    """Every store 100 a day; band near to Jan, mid from Feb (or as given)."""
    out = []
    for s in stores:
        band = ["near" if d.month == 1 else "mid" for d in DAYS] if band_from is None else band_from(DAYS)
        out.append(pd.DataFrame({"store": s, "entity": s[:4], "date": DAYS, "yhat": level, "band": band}))
    return pd.concat(out, ignore_index=True)


def sums(sd: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ent = sd.groupby(["entity", "date"], as_index=False)["yhat"].sum()
    return ent, sd.groupby("date", as_index=False)["yhat"].sum()


def statuses(checks: list[dict]) -> list[str]:
    return [c["status"] for c in checks]


def test_a_whole_forecast_passes_integrity():
    sd = store_day()
    assert set(statuses(oc.integrity(sd, *sums(sd)))) == {"pass"}


def test_duplicates_gaps_non_positive_and_sums_that_do_not_add_up_stop():
    sd = store_day()
    ent, tot = sums(sd)
    bad = pd.concat([sd, sd.iloc[[0]]], ignore_index=True)
    assert statuses(oc.integrity(bad, *sums(bad)))[0] == "stop"
    holes = sd.copy()
    holes.loc[0, "yhat"], holes.loc[1, "yhat"] = float("nan"), 0.0
    assert statuses(oc.integrity(holes, *sums(holes)))[1:3] == ["stop", "stop"]
    tot.loc[5, "yhat"] += 50   # the published total no longer the sum of the stores
    assert statuses(oc.integrity(sd, ent, tot))[4] == "stop"


def test_the_excel_must_carry_the_parquet():
    sd = store_day()
    xl = sd.groupby("date", as_index=False)["yhat"].sum().rename(columns={"yhat": "visits"}).assign(source="forecast")
    assert oc.excel_matches(xl, sd)["status"] == "pass"
    xl.loc[10, "visits"] += 7
    assert oc.excel_matches(xl, sd)["status"] == "stop"


def test_a_revision_warns_but_a_store_change_is_not_a_revision():
    before = store_day()
    assert oc.revisions(store_day(level=102.0), before, ["near", "mid"], 0.03)["status"] == "pass"   # +2%
    r = oc.revisions(store_day(level=105.0), before, ["near", "mid"], 0.03)                           # +5%
    assert r["status"] == "warn" and r["detail"]["GB01 2027-02"] == 0.05
    dropped = store_day(stores=("GB011054", "DK011020"))   # GB011055 excluded since: GB halves, same stores unchanged
    assert oc.revisions(dropped, before, ["near", "mid"], 0.03)["status"] == "pass"
    assert oc.revisions(store_day(), None, ["near", "mid"], 0.03)["value"] == "no previous run"


def test_like_for_like_warns_on_fully_forecast_months_only():
    m = pd.DataFrame({"entity": ["GB01", "GB01", "DK01"], "month": ["2026-12", "2027-01", "2027-01"],
                      "lfl": [-0.30, 0.04, 0.12], "actual_share": [0.3, 0.0, 0.0]})
    r = oc.lfl(m, 0.10)
    assert r["status"] == "warn" and r["detail"] == {"DK01 2027-01": 0.12}   # December is part actual: not judged


def test_a_step_at_a_band_edge_warns_and_christmas_is_left_out():
    days = pd.date_range("2025-10-01", "2027-06-30")
    daily = pd.DataFrame({"entity": "GB01", "date": days, "visits": 100.0})
    sd = store_day(band_from=lambda d: ["near" if x < pd.Timestamp("2027-03-01") else "mid" for x in d])
    assert oc.band_edges(daily, sd, 28, 0.05)["status"] == "pass"
    stepped = daily.assign(visits=daily["visits"].where(daily["date"] < pd.Timestamp("2027-03-01"), 90.0))
    r = oc.band_edges(stepped, sd, 28, 0.05)
    assert r["status"] == "warn" and r["detail"]["GB01 into mid"] == -0.1
    xmas = daily.assign(visits=daily["visits"].where(~daily["date"].map(oc.christmas), 300.0))
    sd = store_day(band_from=lambda d: ["near" if x < pd.Timestamp("2027-01-06") else "mid" for x in d])
    assert oc.band_edges(xmas, sd, 28, 0.05)["status"] == "pass"


def test_the_run_status_is_the_worst_check(tmp_path):
    sd = store_day()
    ent, tot = sums(sd)
    ent.to_csv(tmp_path / "entity_day.csv", index=False)
    tot.to_csv(tmp_path / "total_day.csv", index=False)
    xl = tot.rename(columns={"yhat": "visits"}).assign(source="forecast")
    months = pd.DataFrame({"entity": ["GB01"], "month": ["2027-02"], "lfl": [0.25], "actual_share": [0.0]})
    with pd.ExcelWriter(tmp_path / "f.xlsx") as w:
        xl.to_excel(w, sheet_name="Total Daily", index=False)
        months.to_excel(w, sheet_name="Entity Monthly", index=False)
    daily = sd.groupby(["entity", "date"], as_index=False)["yhat"].sum().rename(columns={"yhat": "visits"})
    cfg = {"revision_bands": ["near", "mid"], "revision_max": 0.03, "lfl_max": 0.10, "edge_days": 28,
           "edge_step_max": 0.05}
    out = oc.run_checks(tmp_path, sd, sd, daily, tmp_path / "f.xlsx", cfg)
    assert out["status"] == "warn" and len(out["checks"]) == 9


def test_the_config_block():
    from modelling.backtest import load_config
    c = load_config()["output_checks"]
    assert c == {"revision_bands": ["near", "mid"], "revision_max": 0.05, "lfl_max": 0.10, "edge_days": 28,
                 "edge_step_max": 0.05}
