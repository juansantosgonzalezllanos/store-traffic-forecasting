"""
tests/test_backtest.py

modelling/backtest.py: month-end forecast dates before the last data day, only stores known on the forecast date,
the seasonal-naive fallback filling gaps, actuals attached, and the provenance every run records (git state, data
fingerprint, environment, latest run by run id).
"""
import subprocess

import pandas as pd
import pytest

import modelling.backtest as bt
from conftest import BANDS, make_canonical
from modelling.backtest import (changed_files, code_state_problem, forecast_dates, git_state, is_code,
                                run_forecast_date, stores_at, with_fallback)
from modelling.m0_seasonal_naive import SeasonalNaive


def test_forecast_dates_are_month_ends_before_the_last_data_day():
    d = forecast_dates("2024-11-30", "auto", pd.Timestamp("2026-10-18"))
    assert d[0] == pd.Timestamp("2024-11-30") and d[-1] == pd.Timestamp("2026-09-30") and len(d) == 23
    # A data end on a month-end has nothing left to score for that month-end
    assert forecast_dates("2024-11-30", "auto", pd.Timestamp("2026-09-30"))[-1] == pd.Timestamp("2026-08-31")


def test_only_stores_known_on_the_forecast_date():
    c = make_canonical(stores=("GB011054", "GB011055", "ES011012"))
    c.loc[(c["store"] == "GB011055") & (c["date"] <= "2025-03-01"), "is_target"] = 0   # opens later
    assert stores_at(c, pd.Timestamp("2025-01-31")) == ["GB011054"]   # ES011012: broken sensors
    assert stores_at(c, pd.Timestamp("2025-03-31")) == ["GB011054", "GB011055"]


def test_fallback_fills_gaps_and_says_so():
    pred = pd.DataFrame({"yhat": [1.0, None, None], "source": ["model", None, None]})
    naive = pd.DataFrame({"yhat": [9.0, 8.0, None], "source": ["lag_1y", "level", None]})
    out = with_fallback(pred, naive)
    assert out["yhat"].tolist()[:2] == [1.0, 8.0] and pd.isna(out["yhat"].iloc[2])
    assert out["source"].tolist()[:2] == ["model", "naive:level"]


def test_one_forecast_date_attaches_actuals(canonical):
    o = pd.Timestamp("2025-06-30")
    out = run_forecast_date(SeasonalNaive(), canonical, o, BANDS, pd.Timestamp("2025-12-31"), None)
    assert out["h"].min() == 1 and out["date"].max() == pd.Timestamp("2025-12-31")
    assert out["visits"].eq(1000).all() and out["yhat"].eq(900).all() and out["source"].eq("lag_1y").all()


# ── code version (A1, 2026-12-08) ─────────────────────────────────────────────

def test_changed_files_reads_git_status():
    out = ' M modelling/combine.py\n?? tests/test_new.py\nR  old.py -> data/new.py\n M "docs/a b.md"\n'
    assert changed_files(out) == ["modelling/combine.py", "tests/test_new.py", "data/new.py", "docs/a b.md"]


def test_only_code_files_make_a_run_dirty():
    # run_monthly rewrites the generated docs before the forecast: they must not stop it
    assert is_code("modelling/combine.py") and is_code("config/models.yaml") and is_code("requirements.txt")
    assert not is_code("docs/RAW_DATA_INVENTORY.md") and not is_code("docs/CODE_MAP.md")
    assert not is_code("notebooks/03_production_forecast.ipynb")


def fake_git(status: str):
    return lambda *args: "d150b7b\n" if args[0] == "rev-parse" else status


def test_git_state_clean_dirty_and_docs_only(monkeypatch):
    monkeypatch.setattr(bt, "_git", fake_git(""))
    assert git_state() == {"commit": "d150b7b", "dirty": False, "changed": []}
    monkeypatch.setattr(bt, "_git", fake_git(" M docs/CODE_MAP.md\n"))
    assert git_state()["dirty"] is False
    monkeypatch.setattr(bt, "_git", fake_git(" M docs/CODE_MAP.md\n M modelling/combine.py\n"))
    assert git_state() == {"commit": "d150b7b", "dirty": True, "changed": ["modelling/combine.py"]}


def test_latest_run_skips_stray_folders_and_says_what_to_do(tmp_path, monkeypatch):
    """D2: only run-id folders count; none gives a clear message."""
    monkeypatch.setattr(bt, "output_dir", lambda key: tmp_path)
    for name in ("2026-11-30_0900", "2026-12-10_0026", "old", "zz_copy"):
        (tmp_path / "production" / name).mkdir(parents=True)
    assert bt.latest_run("production") == "2026-12-10_0026"
    with pytest.raises(FileNotFoundError, match="--model ridge"):
        bt.latest_run("ridge")


def test_git_state_without_git(monkeypatch):
    def missing(*args):
        raise FileNotFoundError("git")
    monkeypatch.setattr(bt, "_git", missing)
    assert git_state() == {"commit": "unknown", "dirty": None, "changed": []}
    monkeypatch.setattr(bt, "_git", lambda *a: (_ for _ in ()).throw(subprocess.CalledProcessError(128, "git")))
    assert git_state()["commit"] == "unknown"


def _data_files(tmp_path, canonical=b"v1"):
    (tmp_path / "canonical").mkdir(exist_ok=True)
    (tmp_path / "features").mkdir(exist_ok=True)
    (tmp_path / "canonical" / "canonical.parquet").write_bytes(canonical)
    (tmp_path / "features" / "_manifest.csv").write_text(
        "feature,source_hash\nstore_state,aaa\nstore_state,bbb\ncalendar,ccc\n", encoding="utf-8")
    (tmp_path / "operational_traffic_transactions.xlsx").write_bytes(b"x" * 10)


def test_data_fingerprint_names_what_the_run_read(tmp_path, monkeypatch):
    """A3, 2026-12-08: the canonical's own hash, each feature's latest source hash, the traffic export."""
    _data_files(tmp_path)
    monkeypatch.setattr(bt, "processed_dir", lambda key: tmp_path / key)
    monkeypatch.setattr(bt, "canonical_path", lambda: tmp_path / "canonical" / "canonical.parquet")
    monkeypatch.setattr(bt, "operational_path", lambda: tmp_path / "operational_traffic_transactions.xlsx")
    fp = bt.data_fingerprint()
    assert fp["features"] == {"calendar": "ccc", "store_state": "bbb"}      # the latest build of each feature
    assert fp["traffic_export"]["file"] == "operational_traffic_transactions.xlsx"
    assert fp["traffic_export"]["bytes"] == 10
    assert fp == bt.data_fingerprint()                                       # same data, same fingerprint
    _data_files(tmp_path, canonical=b"v2")                                   # a rebuilt canonical
    assert bt.data_fingerprint()["canonical"]["hash"] != fp["canonical"]["hash"]


def test_environment_records_python_and_packages():
    env = bt.environment()
    assert env["python"].count(".") == 2 and env["pandas"] == pd.__version__
    assert set(bt.PACKAGES) <= set(env)


def test_code_state_problem_names_the_reason():
    assert code_state_problem({"commit": "d150b7b", "dirty": False, "changed": []}) is None
    assert "git was not found" in code_state_problem({"commit": "unknown", "dirty": None, "changed": []})
    assert "modelling/combine.py" in code_state_problem({"commit": "d150b7b", "dirty": True,
                                                         "changed": ["modelling/combine.py"]})
