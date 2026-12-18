"""
tests/test_live.py

Live monitoring (step 8): kept runs scored against what happened, at entity-day and total-day, next to m0; the
log keeps runs the archive deleted; bias alerts against each run's own range; live evidence for the level correction
comes first, the backtest only where no live run forecast the day.
"""
import pandas as pd

from evaluation.live import alerts, live_table, load_runs, raw_view, three_wapes, update_log, with_actuals
from modelling.backtest import load_config
from modelling.level_correction import merge_evidence

DAYS = pd.date_range("2026-12-02", periods=28)


def rows(run_id="2026-12-01_1000", factor=1.0, stores=("GB011054", "DK011020"), days=DAYS):
    """Scored store-days of one run: actual 1000, forecast 1000 / factor (factor > 1: forecast too low)."""
    out = []
    for s in stores:
        out.append(pd.DataFrame({"run_id": run_id, "forecast_date": pd.Timestamp(run_id[:10]), "store": s,
                                 "entity": s[:4], "date": days, "band": "near", "visits": 1000.0,
                                 "yhat": 1000.0 / factor, "yhat_m0": 1100.0, "is_target": 1}))
    return pd.concat(out, ignore_index=True)


def ranges():
    return pd.DataFrame([{"level": lv, "grain": "month", "band": b, "low": 0.95, "high": 1.05, "periods": 10}
                         for lv in ("Total", "Entity") for b in ("near", "mid")])


def test_scores_per_run_band_level_and_entity_next_to_m0():
    t = live_table(rows(factor=0.9))   # forecast 1111: 11% too high everywhere
    one = t[(t["run_id"] == "2026-12-01_1000") & (t["level"] == "entity") & (t["entity"] == "ALL")].iloc[0]
    assert abs(one["wape"] - 0.1111) < 1e-3 and abs(one["bias"] - 0.1111) < 1e-3
    assert abs(one["wape_m0"] - 0.1) < 1e-9 and one["store_days"] == 56 and one["periods"] == 56
    assert set(t["entity"]) == {"ALL", "GB01", "DK01"} and "all" in set(t["run_id"])
    assert t.loc[t["level"] == "total", "periods"].iloc[0] == 28   # the group: one sum per day


def test_raw_view_scores_every_forecast_day_on_the_raw_count():
    """C9: a non-target day counts with its raw count, a day without a count as 0; clean leaves both out."""
    r = rows(stores=("GB011054",), days=DAYS[:3]).assign(visits_raw=[1000.0, 400.0, None], is_target=[1, 0, 0])
    raw = raw_view(r)
    assert raw["visits"].tolist() == [1000.0, 400.0, 0.0]
    one = live_table(raw)
    one = one[(one["run_id"] == "2026-12-01_1000") & (one["level"] == "entity") & (one["entity"] == "ALL")].iloc[0]
    assert abs(one["wape"] - 1600 / 1400) < 1e-9   # |1000-1000| + |400-1000| + |0-1000| over 1400


def test_the_log_keeps_a_view_per_row_and_reads_old_rows_as_clean(tmp_path):
    path = tmp_path / "live_wape.csv"
    live_table(rows("2026-11-01_1000")).to_csv(path, index=False)   # a log from before C9: no view column
    t = live_table(rows("2026-12-01_1000"))
    log = update_log(pd.concat([t.assign(view="clean"), t.assign(view="raw")]), path)
    assert set(log.loc[log["run_id"] == "2026-11-01_1000", "view"]) == {"clean"}
    assert set(log.loc[log["run_id"] == "2026-12-01_1000", "view"]) == {"clean", "raw"}


def test_the_log_keeps_runs_the_archive_deleted(tmp_path):
    path = tmp_path / "live_wape.csv"
    update_log(live_table(pd.concat([rows("2026-11-01_1000"), rows("2026-12-01_1000")])), path)
    log = update_log(live_table(rows("2026-12-01_1000", factor=1.2)), path)   # November's run deleted since
    assert {"2026-11-01_1000", "2026-12-01_1000"} <= set(log["run_id"])
    dec = log[(log["run_id"] == "2026-12-01_1000") & (log["level"] == "total")]
    assert len(dec) == 1 and dec["bias"].iloc[0] < -0.1   # replaced, not duplicated


def test_alerts_against_the_run_range_and_persistent_on_two_runs_in_a_row():
    cfg = {"alert_bands": ["near", "mid"], "alert_min_days": 14}
    r = pd.concat([rows("2026-11-01_1000", factor=1.10), rows("2026-12-01_1000", factor=1.10, stores=("GB011054",)),
                   rows("2026-12-01_1000", factor=1.0, stores=("DK011020",))])
    a = alerts(r, {"2026-11-01_1000": ranges(), "2026-12-01_1000": ranges()}, cfg).set_index(["run_id", "entity"])
    assert a.loc[("2026-11-01_1000", "GB01"), "status"] == "forecast too low"
    assert not a.loc[("2026-11-01_1000", "GB01"), "persistent"]
    assert a.loc[("2026-12-01_1000", "GB01"), "persistent"]      # too low again
    assert a.loc[("2026-12-01_1000", "DK01"), "status"] == "ok"


def test_a_band_missing_from_ranges_is_reported_not_a_crash():
    """D5: a run whose ranges.csv lacks the band gets status 'no range in ranges.csv', never persistent."""
    r = ranges()
    a = alerts(rows(factor=1.2), {"2026-12-01_1000": r[r["band"] != "near"]},
               {"alert_bands": ["near"], "alert_min_days": 14})
    assert set(a["status"]) == {"no range in ranges.csv"} and not a["persistent"].any()


def test_no_alert_before_enough_days():
    cfg = {"alert_bands": ["near"], "alert_min_days": 14}
    assert alerts(rows(factor=1.5, days=DAYS[:10]), {"2026-12-01_1000": ranges()}, cfg).empty


def test_three_wapes_split_the_backtest_at_the_headline_date():
    bt = pd.concat([rows("2025-01-31_0000"), rows("2025-06-30_0000", factor=1 / 0.9)])
    bt["run_id"] = bt["forecast_date"]
    t = three_wapes(rows(), bt, "2025-04-30")
    ent = t[(t["level"] == "entity") & (t["band"] == "near")].set_index("set")
    assert ent.loc["backtest, all forecast dates", "forecasts"] == 2
    assert ent.loc["backtest, from 2025-04-30", "forecasts"] == 1
    assert ent.loc["live", "wape"] == 0


def test_runs_load_from_latest_and_archive_with_actuals(tmp_path):
    def run(name, fd):
        p = tmp_path / name
        p.mkdir(parents=True)
        pd.DataFrame({"store": "GB011054", "entity": "GB01", "date": pd.date_range(fd, periods=3) + pd.Timedelta(days=1),
                      "forecast_date": pd.Timestamp(fd), "band": "near", "h": [1, 2, 3], "yhat": 900.0,
                      "source": "model"}).to_parquet(p / "store_day.parquet")
    run("archive/2026-11-24_1000", "2026-11-24")
    run("2026-12-01_1000", "2026-12-01")
    r = load_runs(base=tmp_path)
    assert list(r["run_id"].unique()) == ["2026-11-24_1000", "2026-12-01_1000"]
    assert (r["yhat_model"] == r["yhat"]).all()   # a run without the level correction
    canon = pd.DataFrame({"store": "GB011054", "date": pd.date_range("2026-11-20", "2026-12-02"), "visits": 1000.0,
                          "visits_raw": 1000.0, "is_target": 1})
    a = with_actuals(r, canon)
    assert a["date"].max() == pd.Timestamp("2026-12-02") and len(a) == 4   # 3 from November's run, 1 from December's


def test_live_evidence_first_backtest_only_where_no_run_forecast():
    ev = lambda src, days: pd.DataFrame({"forecast_date": pd.Timestamp("2026-10-31"), "entity": "DK01",  # noqa: E731
                                         "date": days, "yhat": 100.0, "visits": 110.0 if src == "live" else 90.0})
    live = ev("live", pd.date_range("2026-11-25", "2026-12-01"))
    bt = ev("backtest", pd.date_range("2026-09-01", "2026-11-30"))
    m = merge_evidence(live, bt)
    assert (m.loc[m["date"] >= "2026-11-25", "source"] == "live").all()
    assert m.duplicated(["entity", "date"]).sum() == 0
    assert (merge_evidence(live.iloc[0:0], bt)["source"] == "backtest").all()


def test_the_config_blocks():
    cfg = load_config()
    assert cfg["level_correction"]["evidence"] == "live"
    assert cfg["monitoring"]["alert_bands"] == ["near", "mid"] and cfg["monitoring"]["alert_min_days"] == 14
    # D6: the headline and the reliability ranges rest on the same recent backtest dates
    assert cfg["monitoring"]["headline_from"] == cfg["reliability"]["from_forecast_date"]


def test_a_rerun_on_the_same_forecast_date_counts_once(tmp_path):
    """C1: two runs for 1 Dec (a re-run) and one for 24 Nov: only the 1 Dec re-run and the 24 Nov run are read,
    so the level correction, the alerts and the live table count each forecast date once; the log drops the
    replaced run too."""
    def run(name, fd, yhat):
        p = tmp_path / name
        p.mkdir(parents=True)
        pd.DataFrame({"store": "GB011054", "entity": "GB01", "date": pd.date_range(fd, periods=3) + pd.Timedelta(days=1),
                      "forecast_date": pd.Timestamp(fd), "band": "near", "h": [1, 2, 3], "yhat": yhat,
                      "source": "model"}).to_parquet(p / "store_day.parquet")
    run("archive/2026-11-25_1000", "2026-11-24", 900.0)
    run("archive/2026-12-07_1100", "2026-12-01", 800.0)
    run("2026-12-07_1200", "2026-12-01", 950.0)
    r = load_runs(base=tmp_path)
    assert sorted(r["run_id"].unique()) == ["2026-11-25_1000", "2026-12-07_1200"]
    assert (r.loc[r["forecast_date"] == "2026-12-01", "yhat"] == 950.0).all() and len(r) == 6
    path = tmp_path / "live_wape.csv"
    update_log(live_table(pd.concat([rows("2026-12-01_1000"), rows("2026-11-24_1000")])), path)
    log = update_log(live_table(rows("2026-12-01_1500", factor=1.2)), path)   # re-run of 1 Dec
    assert set(log["run_id"]) == {"2026-11-24_1000", "2026-12-01_1500", "all"}
