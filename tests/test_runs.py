"""
tests/test_runs.py

The archive rule (step 8, Juan 2026-12-07; C2 2026-12-10): after a new run, every previous run moves to archive/
with its model, only the latest run of each of the keep_previous periods before the current run's stays, hand-made
files go to ad_hoc/ first, and nothing that is not a run id is ever touched.
"""
import os
import stat

import pytest
import yaml

import modelling.runs as runs
from modelling.backtest import load_config
from modelling.runs import all_runs, archive_latest, archive_previous, find_run, period_of, run_dirs


def make_runs(base, names, file="store_day.parquet"):
    for n in names:
        (base / n).mkdir(parents=True)
        (base / n / file).write_text("x")


def arc(tmp_path, keep=5, period="month"):
    """archive_previous's settings as in the config: the latest run of each month, 5 months."""
    return {"period": period, "keep": keep, "ad_hoc": tmp_path / "ad_hoc"}


def step(tmp_path):
    """archive_latest's period, keep and ad_hoc folder."""
    return "month", 5, tmp_path / "ad_hoc"


def test_previous_runs_move_to_the_archive_and_the_newest_stays(tmp_path):
    out, mod = tmp_path / "outputs", tmp_path / "models"
    make_runs(out, ["2026-10-25_1544", "2026-11-30_1153", "2026-12-07_1133"])
    make_runs(mod, ["2026-10-25_1544", "2026-11-30_1153", "2026-12-07_1133"], "model.pkl")
    res = archive_previous(out, mod, "2026-12-07_1133", **arc(tmp_path))
    assert [p.name for p in run_dirs(out)] == ["2026-12-07_1133"]
    assert [p.name for p in run_dirs(out / "archive")] == ["2026-10-25_1544", "2026-11-30_1153"]
    assert [p.name for p in run_dirs(mod / "archive")] == ["2026-10-25_1544", "2026-11-30_1153"]
    assert res["moved"] == ["2026-10-25_1544", "2026-11-30_1153"] and res["deleted"] == []
    assert [p.name for p in all_runs(out)] == ["2026-10-25_1544", "2026-11-30_1153", "2026-12-07_1133"]


def test_only_the_five_previous_months_are_kept_with_their_models(tmp_path):
    out, mod = tmp_path / "outputs", tmp_path / "models"
    old = [f"2026-0{m}-01_1000" for m in range(1, 8)]          # 7 archived runs, January to July
    make_runs(out / "archive", old)
    make_runs(mod / "archive", old + ["2026-08-15_0900"], "model.pkl")   # + a model without an output folder
    make_runs(out, ["2026-09-01_1000"])
    make_runs(mod, ["2026-09-01_1000"], "model.pkl")
    res = archive_previous(out, mod, "2026-09-01_1000", **arc(tmp_path))
    assert [p.name for p in run_dirs(out / "archive")] == old[2:]
    assert [p.name for p in run_dirs(mod / "archive")] == old[2:]   # the orphan model goes too
    assert "models/2026-08-15_0900" in res["deleted"] and "outputs/2026-01-01_1000" in res["deleted"]
    assert [p.name for p in run_dirs(out)] == ["2026-09-01_1000"]


def test_folders_that_are_not_runs_are_never_touched(tmp_path):
    out, mod = tmp_path / "outputs", tmp_path / "models"
    make_runs(out, ["2026-12-07_1133", "notes"])
    (out / "archive" / "keep_me").mkdir(parents=True)
    archive_previous(out, mod, "2026-12-07_1133", **arc(tmp_path, keep=0))
    assert (out / "notes").exists() and (out / "archive" / "keep_me").exists()


def test_a_read_only_folder_is_still_deleted(tmp_path):
    """OneDrive marks synced folders read-only (2026-12-07: rmdir refused on models/production/archive/...)."""
    out, mod = tmp_path / "outputs", tmp_path / "models"
    make_runs(out / "archive", ["2026-01-01_1000"])
    make_runs(mod / "archive", ["2026-01-01_1000"], "model.pkl")
    make_runs(out, ["2026-02-01_1000"])
    for p in (mod / "archive" / "2026-01-01_1000" / "model.pkl", mod / "archive" / "2026-01-01_1000"):
        os.chmod(p, stat.S_IREAD)
    res = archive_previous(out, mod, "2026-02-01_1000", **arc(tmp_path, keep=0))
    assert not (mod / "archive" / "2026-01-01_1000").exists() and res["not_deleted"] == []


def test_find_run_looks_in_the_archive_too(tmp_path):
    make_runs(tmp_path / "archive", ["2026-11-30_1153"])
    assert find_run(tmp_path, "2026-11-30_1153") == tmp_path / "archive" / "2026-11-30_1153"
    with pytest.raises(FileNotFoundError):
        find_run(tmp_path, "2026-01-01_0000")


def test_the_config_block():
    arc = load_config()["archive"]
    assert arc["models"] == ["production"] and arc["period"] == "month" and arc["keep_previous"] == 5


# ── the archive as its own step (A2, 2026-12-08) ──────────────────────────────

def three_runs(tmp_path):
    out, mod = tmp_path / "outputs", tmp_path / "models"
    names = ["2026-10-31_1153", "2026-11-30_1133", "2026-12-07_1232"]
    make_runs(out, names)
    make_runs(mod, names, "model.pkl")
    (out / names[-1] / "run.yaml").write_text(yaml.safe_dump({"run_id": names[-1]}), encoding="utf-8")
    return out, mod, names


def test_archive_step_keeps_the_newest_and_records_it_in_run_yaml(tmp_path):
    out, mod, names = three_runs(tmp_path)
    res = archive_latest(out, mod, *step(tmp_path))
    assert res["current"] == names[-1] and res["moved"] == names[:2] and res["not_moved"] == []
    assert [p.name for p in run_dirs(out)] == [names[-1]] and [p.name for p in run_dirs(mod)] == [names[-1]]
    meta = yaml.safe_load((out / names[-1] / "run.yaml").read_text(encoding="utf-8"))
    assert meta["run_id"] == names[-1] and meta["archive"]["moved"] == names[:2]


def test_archive_step_run_twice_changes_nothing(tmp_path):
    out, mod, names = three_runs(tmp_path)
    archive_latest(out, mod, *step(tmp_path))
    res = archive_latest(out, mod, *step(tmp_path))
    assert res["moved"] == [] and res["deleted"] == [] and res["not_moved"] == []
    assert [p.name for p in run_dirs(out / "archive")] == names[:2]
    # run.yaml keeps the record of the first pass
    assert yaml.safe_load((out / names[-1] / "run.yaml").read_text(encoding="utf-8"))["archive"]["moved"] == names[:2]


def test_a_refused_move_is_retried_once_with_flags_cleared(tmp_path, monkeypatch):
    out, mod, names = three_runs(tmp_path)
    real, calls = os.rename, []

    def refuse_first(src, dest):
        calls.append(src)
        if len(calls) == 1:
            raise PermissionError("OneDrive read-only")
        return real(src, dest)
    monkeypatch.setattr(runs.os, "rename", refuse_first)
    res = archive_latest(out, mod, *step(tmp_path))
    assert res["moved"] == names[:2] and res["not_moved"] == []


def test_a_move_refused_twice_is_reported_and_the_rerun_finishes_it(tmp_path, monkeypatch):
    """The 7 Dec 2026 case: one folder held by OneDrive must not stop the others, nor crash the step."""
    out, mod, names = three_runs(tmp_path)
    real = os.rename

    def hold(src, dest):
        if str(src).endswith(names[0]) and "models" in str(src):
            raise PermissionError("held")
        return real(src, dest)
    monkeypatch.setattr(runs.os, "rename", hold)
    res = archive_latest(out, mod, *step(tmp_path))
    assert res["not_moved"] == [f"models/{names[0]} (PermissionError)"]
    assert res["moved"] == names[:2]                       # the outputs all moved
    monkeypatch.setattr(runs.os, "rename", real)           # OneDrive lets go: run the step again
    res = archive_latest(out, mod, *step(tmp_path))
    assert res["not_moved"] == [] and [p.name for p in run_dirs(mod)] == [names[-1]]
    assert [p.name for p in run_dirs(mod / "archive")] == names[:2]


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to rename a folder with an open file")
def test_a_folder_with_an_open_file_moves_whole_or_not_at_all(tmp_path):
    """The replay of 7 Dec found shutil.move copying, then failing to delete: the run in two places."""
    out, mod, names = three_runs(tmp_path)
    with open(mod / names[1] / "model.pkl"):
        res = archive_latest(out, mod, *step(tmp_path))
    assert res["not_moved"] == [f"models/{names[1]} (PermissionError)"]
    assert not (mod / "archive" / names[1]).exists() and (mod / names[1] / "model.pkl").exists()
    res = archive_latest(out, mod, *step(tmp_path))                 # released: the rerun finishes it
    assert res["not_moved"] == [] and [p.name for p in run_dirs(mod)] == [names[-1]]


def test_a_run_already_in_the_archive_is_never_nested(tmp_path):
    out, mod, names = three_runs(tmp_path)
    make_runs(out / "archive", [names[0]])                 # a copy left by an interrupted move
    res = archive_latest(out, mod, *step(tmp_path))
    assert res["not_moved"] == [f"outputs/{names[0]} (already in archive/)"]
    assert not (out / "archive" / names[0] / names[0]).exists()


def test_python_older_than_3_12_stops_at_once():
    """A4, 2026-12-08: the archive step's rmtree(onexc=...) does not exist on 3.11."""
    from data.io import check_python
    with pytest.raises(SystemExit, match="3.12 or newer is needed; this is 3.11"):
        check_python((3, 11, 9))
    check_python((3, 12, 0))
    check_python((3, 13, 7))


def test_no_runs_no_archive(tmp_path):
    assert archive_latest(tmp_path / "outputs", tmp_path / "models", *step(tmp_path))["current"] is None


# ── C2: the latest run of each period; hand-made files to ad_hoc/ (Juan, 2026-12-10) ────────────

def make_run(base, name, forecast_date=None, files=None):
    """A run folder with its run.yaml (forecast date, and the files it wrote when given)."""
    (base / name).mkdir(parents=True)
    (base / name / "store_day.parquet").write_text("x")
    meta = {"run_id": name, **({"forecast_date": forecast_date} if forecast_date else {}),
            **({"files": files} if files else {})}
    (base / name / "run.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")


def test_the_latest_run_of_each_month_is_kept_and_reruns_go(tmp_path):
    """The December 2026 archive: re-runs within November and December pushed whole months out when runs were
    counted. A run counts in the month of its forecast date: 1 Dec on data to 30 Nov is November's latest."""
    out, mod = tmp_path / "outputs", tmp_path / "models"
    for name, fd in [("2026-10-31_1000", "2026-10-30"), ("2026-11-25_1544", "2026-11-24"),
                     ("2026-11-26_1414", "2026-11-25"), ("2026-11-30_1153", "2026-11-29"),
                     ("2026-12-01_0800", "2026-11-30"), ("2026-12-07_1133", "2026-12-01"),
                     ("2026-12-07_1232", "2026-12-01")]:
        make_run(out / "archive", name, fd)
    make_run(out, "2026-12-10_0027", "2026-12-08")
    res = archive_previous(out, mod, "2026-12-10_0027", **arc(tmp_path))
    assert res["kept"] == ["2026-10-31_1000", "2026-12-01_0800"]   # October's and November's latest
    assert [p.name for p in run_dirs(out / "archive")] == res["kept"]   # December's earlier runs: replaced
    res = archive_previous(out, mod, "2026-12-10_0027", **arc(tmp_path, keep=1))
    assert res["kept"] == ["2026-12-01_0800"]


def test_the_period_is_month_week_or_day_of_the_forecast_date(tmp_path):
    make_run(tmp_path, "2026-12-10_0027", "2026-12-08")
    make_run(tmp_path, "2026-12-07_1232")   # no forecast date recorded: the date in the run id
    run = tmp_path / "2026-12-10_0027"
    assert [period_of(run, p) for p in ("month", "week", "day")] == ["2026-12", "2026-W50", "2026-12-08"]
    assert period_of(tmp_path / "2026-12-07_1232", "day") == "2026-12-07"
    with pytest.raises(ValueError, match="one of"):
        period_of(run, "year")


def test_hand_made_files_move_to_ad_hoc_before_their_run_is_deleted(tmp_path):
    """The three Excel files saved by hand in archive/2026-11-30_1153: moved, never deleted with the run; a name
    already in ad_hoc/ is not overwritten; files the run wrote (run.yaml `files`, or the old fixed list) stay."""
    out, mod, ad_hoc = tmp_path / "outputs", tmp_path / "models", tmp_path / "ad_hoc"
    make_run(out / "archive", "2026-11-30_1153", "2026-11-29")
    (out / "archive" / "2026-11-30_1153" / "forecast_2026-11-30_1153.xlsx").write_text("run's own")
    for f in ("Forecast 2027.xlsx", "Forecast December.xlsx"):
        (out / "archive" / "2026-11-30_1153" / f).write_text("by hand")
    ad_hoc.mkdir()
    (ad_hoc / "Forecast 2027.xlsx").write_text("older, kept")
    make_run(out, "2026-12-10_0027", "2026-12-08", files=["run.yaml", "store_day.parquet"])
    (out / "2026-12-10_0027" / "notes.xlsx").write_text("by hand")
    res = archive_previous(out, mod, "2026-12-10_0027", **arc(tmp_path, keep=0))
    assert sorted(p.name for p in ad_hoc.iterdir()) == ["Forecast 2027 (2026-11-30_1153).xlsx", "Forecast 2027.xlsx",
                                                        "Forecast December.xlsx", "notes.xlsx"]
    assert (ad_hoc / "Forecast 2027.xlsx").read_text() == "older, kept"
    assert "outputs/2026-11-30_1153" in res["deleted"] and len(res["hand_made"]) == 3
    assert sorted(p.name for p in (out / "2026-12-10_0027").iterdir()) == ["run.yaml", "store_day.parquet"]


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to move an open file")
def test_a_hand_made_file_that_cannot_move_keeps_its_run(tmp_path):
    out, mod = tmp_path / "outputs", tmp_path / "models"
    make_run(out / "archive", "2026-10-31_1000", "2026-10-30")
    (out / "archive" / "2026-10-31_1000" / "open.xlsx").write_text("by hand")
    make_run(out, "2026-12-10_0027", "2026-12-08")
    with open(out / "archive" / "2026-10-31_1000" / "open.xlsx"):
        res = archive_previous(out, mod, "2026-12-10_0027", **arc(tmp_path, keep=0))
    assert res["not_moved"] == ["2026-10-31_1000/open.xlsx (PermissionError)"]
    assert (out / "archive" / "2026-10-31_1000" / "open.xlsx").exists()   # its run is not deleted either
