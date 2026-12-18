"""
tests/test_forecast.py

The production forecast (step 7b): it runs the backtest's code for one forecast date, past the data to the last
band edge; entity and total add up to the stores; the checks before the run stop or flag what they should.
"""
import os
import time

import pandas as pd
import pytest
import yaml

from conftest import BANDS, make_canonical
from modelling.backtest import forecast_at, run_forecast_date
from modelling.forecast import (aggregate, announced_without_adjust, check_canonical_current,
                                check_code_committed, check_level_shifts, dark_stores, horizon_cut, level_shifts,
                                preflight, run_folder, silent_stores)
from modelling.m0_seasonal_naive import SeasonalNaive
from modelling.runs import run_dirs
import modelling.forecast as fc

DATA_END = pd.Timestamp("2025-06-30")


def future_canonical() -> pd.DataFrame:
    """Two stores; data to DATA_END, forecast rows (no actuals) after it, as the real canonical table."""
    c = make_canonical(stores=("GB011054", "GB011055"))
    future = c["date"] > DATA_END
    c.loc[future, ["visits_raw", "visits"]] = None
    c.loc[future, "is_target"] = 0.0
    return c


def test_forecast_runs_past_the_data_up_to_the_last_band_edge():
    out = forecast_at(SeasonalNaive(), future_canonical(), DATA_END, BANDS, None)
    assert out["h"].min() == 1 and out["h"].max() == 548
    assert out["date"].max() == DATA_END + pd.Timedelta(days=548)
    assert set(out["band"]) == {"near", "mid", "far"} and out["yhat"].notna().all()
    assert len(out) == 2 * 548   # every store, every day, once


def test_production_equals_the_backtest_on_the_days_the_backtest_scores():
    """Same code path: at a backtest forecast date, the forecast's rows up to the data end are the backtest's."""
    c, o = future_canonical(), pd.Timestamp("2025-03-31")
    prod = forecast_at(SeasonalNaive(), c, o, BANDS, None)
    bt = run_forecast_date(SeasonalNaive(), c, o, BANDS, DATA_END, None)
    cut = prod[prod["date"] <= DATA_END].reset_index(drop=True)
    pd.testing.assert_frame_equal(cut, bt[cut.columns].reset_index(drop=True))
    assert len(prod) > len(bt)   # and it goes on past the data


def test_entity_and_total_add_up_to_the_stores():
    out = forecast_at(SeasonalNaive(), future_canonical(), DATA_END, BANDS, None)
    ent, tot = aggregate(out, "entity"), aggregate(out, "total")
    assert ent["yhat"].sum() == tot["yhat"].sum() == out["yhat"].sum()
    assert (tot["stores"] == 2).all() and (tot["stores_missing"] == 0).all()
    assert tot["band"].iloc[0] == "near" and tot["h"].iloc[0] == 1


def test_a_day_without_any_forecast_is_counted_not_hidden():
    out = pd.DataFrame({"store": ["A", "B", "C"], "entity": "GB01", "date": pd.Timestamp("2025-07-01"),
                        "band": "near", "h": 1, "yhat": [100.0, None, 50.0], "source": ["model", None, "part_naive"]})
    tot = aggregate(out, "total")
    assert tot["yhat"].iloc[0] == 150 and tot["stores_missing"].iloc[0] == 1 and tot["stores"].iloc[0] == 3
    assert tot["stores_part_m0"].iloc[0] == 1


def test_a_stale_canonical_table_stops_the_run(tmp_path):
    canon, feat = tmp_path / "canonical.parquet", tmp_path / "lags.parquet"
    canon.write_text("x")
    feat.write_text("x")
    past = time.time() - 3600
    os.utime(canon, (past, past))   # canonical built an hour before the feature
    with pytest.raises(RuntimeError, match="lags"):
        check_canonical_current(canon, [feat])
    os.utime(feat, (past - 60, past - 60))
    check_canonical_current(canon, [feat])   # feature older than the canonical: fine


def events_file(tmp_path, rows=()) -> object:
    """A disruptions.xlsx with an Events sheet (the columns preflight reads)."""
    path = tmp_path / "disruptions.xlsx"
    pd.DataFrame(list(rows), columns=["event_id", "status", "date_to", "adjust"]).to_excel(
        path, sheet_name="Events", index=False)
    return path


def test_silent_stores_and_the_other_warnings(tmp_path):
    c = future_canonical()
    quiet = (c["store"] == "GB011055") & (c["date"] > DATA_END - pd.Timedelta(days=40))
    c.loc[quiet, "visits_raw"] = None   # GB011055 without traffic for its last 40 days
    assert silent_stores(c, ["GB011054", "GB011055"], DATA_END) == {"GB011055": "2025-05-21"}
    c.loc[c["date"] == "2025-12-24", "promo_active"] = 1
    ev = events_file(tmp_path)
    w = preflight(c, DATA_END, DATA_END, pd.Timestamp("2025-07-10"), events_path=ev)
    assert w["data_age_days"] == 10 and w["data_is_old"]
    assert w["promotions_known_to"] == "2025-12-24" and "GB011055" in w["silent_stores"]
    assert not w["promotions_end_soon"]   # 177 days ahead
    closed = c[~((c["store"] == "GB011055") & (c["date"] > DATA_END))]   # GB011055 closed: no days to forecast
    assert preflight(closed, DATA_END, DATA_END, DATA_END, events_path=ev)["silent_stores"] == {}


SHIFT = {"weeks": 8, "min_days": 20, "warn": 0.25, "stop": 0.40, "accepted": {}}


def shifted_canonical() -> pd.DataFrame:
    """GB011055 at half, GB011056 at 1.3x over the last 8 weeks; the whole of DK at 1.5x: a country moving is not a
    store problem."""
    c = make_canonical(stores=("GB011054", "GB011055", "GB011056", "DK011020"))
    recent = (c["date"] > DATA_END - pd.Timedelta(weeks=8)) & (c["date"] <= DATA_END)
    for store, k in {"GB011055": 0.5, "GB011056": 1.3, "DK011020": 1.5}.items():
        c.loc[recent & (c["store"] == store), "visits"] *= k
    return c


def test_level_shifts_against_the_country():
    """B2, 2026-12-09: the GB011019 case. GB is (1000 + 500 + 1300) / 3000 - 1 = -6.7%: GB011055 is 0.5 / 0.933 - 1
    = -46% against it (stop), GB011056 +39% (warn); DK011020 is +50% but so is DK, so it is not listed."""
    c = shifted_canonical()
    out = level_shifts(c, ["GB011054", "GB011055", "GB011056", "DK011020"], DATA_END, SHIFT)
    assert list(out) == ["GB011055", "GB011056"]
    assert out["GB011055"] == {"lfl": -0.5, "country_lfl": -0.067, "vs_country": -0.464, "days": 56, "level": "stop"}
    assert out["GB011056"]["level"] == "warn" and out["GB011056"]["vs_country"] == 0.393
    accepted = level_shifts(c, ["GB011055"], DATA_END, {**SHIFT, "accepted": {"GB011055": "refit (Juan, 2026-12-09)"}})
    assert accepted["GB011055"]["level"] == "accepted"
    assert level_shifts(c, ["GB011055"], DATA_END, {**SHIFT, "min_days": 57}) == {}   # too few matched days
    c.loc[(c["store"] == "GB011055") & (c["date"] <= DATA_END - pd.Timedelta(weeks=30)), "is_target"] = 0.0
    assert level_shifts(c, ["GB011055"], DATA_END, SHIFT) == {}   # last year not valid: nothing to compare


def test_a_large_level_shift_stops_the_run_until_someone_decides(capsys):
    shifts = level_shifts(shifted_canonical(), ["GB011055", "GB011056"], DATA_END, SHIFT)
    with pytest.raises(RuntimeError, match="Stopped before the run: .*GB011055 -46%"):
        check_level_shifts(shifts, SHIFT, one_off=False)
    check_level_shifts(shifts, SHIFT, one_off=True)   # a one-off only warns
    assert "WARNING (one-off run, not stopped)" in capsys.readouterr().out
    check_level_shifts({s: v for s, v in shifts.items() if v["level"] != "stop"}, SHIFT, one_off=False)   # warn only


def test_dark_stores_have_traffic_but_no_valid_day(tmp_path):
    """B1, 2026-12-08: the IT011013 case, a counter reading ~65 a day, every day labelled lt_tx."""
    c = future_canonical()
    low = (c["store"] == "GB011055") & (c["date"] > DATA_END - pd.Timedelta(days=40)) & (c["date"] <= DATA_END)
    c.loc[low, ["visits_raw", "is_target", "state_reason"]] = [65.0, 0.0, "lt_tx"]
    assert dark_stores(c, ["GB011054", "GB011055"], DATA_END) == {
        "GB011055": {"last_valid_day": "2025-05-21", "raw_per_day": 65, "main_reason": "lt_tx"}}
    w = preflight(c, DATA_END, DATA_END, DATA_END, events_path=events_file(tmp_path))
    assert list(w["dark_stores"]) == ["GB011055"] and w["silent_stores"] == {}
    c.loc[low, "visits_raw"] = None                       # no traffic at all: silent, not listed twice
    assert dark_stores(c, ["GB011054", "GB011055"], DATA_END) == {}


def test_store_changes_against_the_previous_run(tmp_path):
    c = future_canonical()
    prev = tmp_path / "2025-06-01_1000"
    prev.mkdir()
    pd.DataFrame({"store": ["GB011054", "GB011058"]}).to_parquet(prev / "store_day.parquet")
    w = preflight(c, DATA_END, DATA_END, DATA_END, previous_run=prev, events_path=events_file(tmp_path))
    assert w["stores_vs_previous_run"] == {"previous_run": "2025-06-01_1000", "new": ["GB011055"],
                                           "dropped": ["GB011058"]}
    assert w["promotions_end_soon"]   # no promotion at all


def test_announced_disruptions_without_a_decision(tmp_path):
    ev = events_file(tmp_path, [("DIS-1", "Announced", "2025-07-05", None),     # open: flagged
                                ("DIS-2", "Announced", "2025-07-05", 0.0),      # 0 is a decision
                                ("DIS-3", "Announced", "2025-06-01", None),     # already over
                                ("DIS-4", "Observed", "2025-07-05", None)])
    assert announced_without_adjust(DATA_END, ev) == ["DIS-1"]


def test_a_horizon_cut_by_the_calendar_end_is_flagged():
    c = future_canonical()   # rows to 2027-01-04
    assert horizon_cut(c, DATA_END, 548) is None                       # 2025-06-30 + 548 = 2026-12-30
    assert horizon_cut(c, pd.Timestamp("2025-08-01"), 548) == "2027-01-04"


def test_a_one_off_has_its_own_folder():
    assert run_folder("production", "2026-12-07_1133", None) == "production/2026-12-07_1133"
    assert run_folder("production", "2026-12-07_1133", "bf_2027") == "one_off/2026-12-07_1133_bf_2027"


class _Model:
    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("model")


def _store_day():
    return pd.DataFrame({"store": ["GB011054", "GB011055"], "entity": "GB01", "date": pd.Timestamp("2026-12-02"),
                         "band": "near", "h": 1, "yhat": [100.0, 200.0], "source": "model"})


def test_a_run_is_only_a_run_once_every_file_is_written(tmp_path, monkeypatch):
    """A2, 2026-12-08: written to <run_id>.partial, renamed at the end; a crash in between leaves no run."""
    monkeypatch.setattr(fc, "output_dir", lambda name: tmp_path / "outputs" / name)
    monkeypatch.setattr(fc, "models_dir", lambda: tmp_path / "models")
    base = tmp_path / "outputs" / "forecasts" / "production"
    run_dir = fc.save(_store_day(), _Model(), {"run_id": "2026-12-07_1232"}, "production/2026-12-07_1232")
    assert run_dir.name == "2026-12-07_1232.partial" and (run_dir / "store_day.parquet").exists()
    assert run_dirs(base) == [] and fc.unfinished_runs(base) == ["2026-12-07_1232.partial"]   # a crash here: no run
    final = fc.finish("production/2026-12-07_1232")
    assert [p.name for p in run_dirs(base)] == ["2026-12-07_1232"] and (final / "run.yaml").exists()
    # C2: the run lists the files it wrote, so the archive step can tell hand-made files apart
    assert yaml.safe_load((final / "run.yaml").read_text())["files"] == ["entity_day.csv", "run.yaml",
                                                                        "store_day.parquet", "total_day.csv"]
    assert (tmp_path / "models" / "production" / "2026-12-07_1232" / "model.pkl").exists()
    assert fc.unfinished_runs(base) == []
    with pytest.raises(FileExistsError, match="same minute"):   # D5: a clear message
        fc.save(_store_day(), _Model(), {"run_id": "2026-12-07_1232"}, "production/2026-12-07_1232")
    # A run that crashed and left its .partial folder
    fc.save(_store_day(), _Model(), {"run_id": "2026-12-07_1233"}, "production/2026-12-07_1233")
    with pytest.raises(FileExistsError, match="same minute"):
        fc.save(_store_day(), _Model(), {"run_id": "2026-12-07_1233"}, "production/2026-12-07_1233")


def test_uncommitted_code_stops_a_run_but_not_a_one_off(capsys):
    dirty = {"commit": "d150b7b", "dirty": True, "changed": ["modelling/combine.py"]}
    with pytest.raises(RuntimeError, match="modelling/combine.py"):
        check_code_committed(dirty, one_off=False)
    with pytest.raises(RuntimeError, match="git was not found"):
        check_code_committed({"commit": "unknown", "dirty": None, "changed": []}, one_off=False)
    check_code_committed(dirty, one_off=True)
    assert "WARNING" in capsys.readouterr().out
    check_code_committed({"commit": "d150b7b", "dirty": False, "changed": []}, one_off=False)   # clean: goes on


def test_the_first_run_has_no_live_evidence_and_still_corrects():
    """No kept run yet (a first production run): the empty live evidence keeps its date types, so the horizon rule
    and the merge with the backtest's evidence work."""
    from modelling.level_correction import merge_evidence, recent_forecasts
    live = recent_forecasts(fc.empty_evidence(), 91)
    assert live.empty
    bt = pd.DataFrame({"forecast_date": pd.to_datetime(["2026-10-31"]), "entity": ["DK01"],
                       "date": pd.to_datetime(["2026-11-15"]), "yhat": [100.0], "visits": [110.0]})
    merged = merge_evidence(live, recent_forecasts(bt, 91))
    assert merged["source"].tolist() == ["backtest"]
