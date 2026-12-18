"""
tests/test_run_monthly.py

run_monthly.py: any failure, also one before a step runs (a pre-run check), ends with the summary in the log and the
command to resume (review fix D5).
"""

import sys

import pytest

import run_monthly


def test_a_failing_check_still_writes_the_summary(tmp_path, monkeypatch):
    def broken_check() -> bool:
        raise KeyError("Closing date")
    monkeypatch.setattr(run_monthly, "output_dir", lambda key: tmp_path)
    monkeypatch.setattr(run_monthly, "STEPS", [("store_events", ["x.py"])])
    monkeypatch.setattr(run_monthly, "CONDITIONS", {"store_events": broken_check})
    monkeypatch.setattr(sys, "argv", ["run_monthly.py"])
    with pytest.raises(SystemExit) as stop:
        run_monthly.main()
    assert stop.value.code == 1
    log = next(tmp_path.glob("run_monthly_*.log")).read_text(encoding="utf-8")
    assert "===== summary" in log and "store_events   FAILED" in log
    assert "KeyError" in log and "python run_monthly.py --from store_events" in log


def test_a_failed_step_keeps_its_own_message():
    assert run_monthly.failure_message("forecast", RuntimeError("step 'forecast' failed (exit 1)")) == \
        "step 'forecast' failed (exit 1)"


def test_monitoring_notebook_waits_for_scored_days(tmp_path, monkeypatch):
    """A first run has nothing to monitor: notebook 04 is skipped with the reason, not failed."""
    monkeypatch.setattr(run_monthly, "output_dir", lambda key: tmp_path)
    assert not run_monthly.live_scores_exist()
    (tmp_path / "live_wape.csv").write_text("run_id\n", encoding="utf-8")
    assert run_monthly.live_scores_exist()
