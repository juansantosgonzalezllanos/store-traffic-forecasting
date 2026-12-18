"""
run_monthly.py

The monthly production run in one command (plan step 8, Juan 2026-12-07). The run book is
docs/operations.md; this script is its steps 2-6.

    python run_monthly.py              # everything, in order; stops at the first failure
    python run_monthly.py --list       # the steps, without running them
    python run_monthly.py --from forecast       # resume from a step after fixing what stopped it
    python run_monthly.py --skip-tests

Before it: put the new Power BI traffic export in raw/operational/ (and any updated store master, promotion calendar
or disruptions file). Every step is a script that can also run alone; this only chains them, prints a summary and
writes the whole output to outputs/logs/run_monthly_<time>.log.

Steps
    store_events     rebuild StoreEvents, only when StoreMasterData.xlsx is newer than StoreEvents.parquet
    disruptions      check raw/calendar/disruptions.xlsx, fill stores, measure past events, suggest adjust %
                     (rewrites the file, keeps disruptions_backup.xlsx; the file must not be open in Excel)
    f1 ... f6        the six features, in order
    canonical        the modelling table (stops if a feature is older than its inputs)
    inventory        docs/RAW_DATA_INVENTORY.md
    code_map         docs/CODE_MAP.md: every module, what it does and how they connect, read from the code
    tests            pytest: the code still does what it should
    forecast         modelling/forecast.py: checks (stops on code not committed), 18-month forecast, level
                     correction, ranges, adjustments, business Excel
    archive          modelling/runs.py: the previous runs move to archive/ (5 kept); safe to run again, so if it
                     stops (a folder OneDrive holds), wait and resume with --from archive
    monitoring       evaluation/live.py: the kept runs against what happened, bias alerts
    notebook_01/03/04  re-run the review notebooks with their outputs (canonical, production forecast, monitoring;
                     04 is skipped until a kept run has days that happened)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TextIO

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from data.io import output_dir, store_events_path, store_master_path  # noqa: E402


def notebook(name: str) -> list[str]:
    return ["-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", f"notebooks/{name}.ipynb"]


def master_newer_than_events() -> bool:
    master, events = store_master_path(), store_events_path()
    return not events.exists() or master.stat().st_mtime > events.stat().st_mtime


FE = "data/feature_engineering"
STEPS: list[tuple[str, list[str]]] = [
    ("store_events", ["data/sources/build_store_events.py"]),
    ("disruptions", ["data/sources/build_disruptions.py"]),
    ("f1", [f"{FE}/f1_operational_clean.py"]),
    ("f2", [f"{FE}/f2_calendar_events.py"]),
    ("f3", [f"{FE}/f3_store_attributes.py"]),
    ("f4", [f"{FE}/f4_seasonal_profiles.py"]),
    ("f5", [f"{FE}/f5_lags.py"]),
    ("f6", [f"{FE}/f6_promotions.py"]),
    ("canonical", ["data/canonical/build_canonical.py"]),
    ("inventory", ["docs/generate_raw_inventory.py"]),
    ("code_map", ["docs/generate_code_map.py"]),
    ("tests", ["-m", "pytest", "-q"]),
    ("forecast", ["modelling/forecast.py"]),
    ("archive", ["modelling/runs.py"]),   # its own step (A2, 2026-12-08): a failed forecast moves nothing
    ("monitoring", ["evaluation/live.py"]),
    ("notebook_01", notebook("01_canonical_review")),
    ("notebook_03", notebook("03_production_forecast")),
    ("notebook_04", notebook("04_forecast_monitoring")),
]
def live_scores_exist() -> bool:
    """Notebook 04 reads the monitoring files, which exist once a kept run has days that happened (not on a first
    run, whose forecast starts at the data end)."""
    return (output_dir("live") / "live_wape.csv").exists()


CONDITIONS = {"store_events": master_newer_than_events, "notebook_04": live_scores_exist}
SKIP_REASON = {"store_events": "nothing changed", "notebook_04": "no run has scored days yet"}


def run_step(name: str, args: list[str], log: TextIO) -> float:
    """Run one step, echo its output to the console and the log; raise if it fails."""
    start = time.time()
    log.write(f"\n===== {name}: python {' '.join(args)} ({datetime.now():%Y-%m-%d %H:%M:%S})\n")
    log.flush()
    # PYTHONIOENCODING: piped output falls back to cp1252 on Windows, which has no "→"; PYTHONUNBUFFERED: a piped
    # child buffers its output, so a 15-minute step would print nothing until it ends
    proc = subprocess.Popen([sys.executable, *args], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
    if proc.wait() != 0:
        raise RuntimeError(f"step '{name}' failed (exit {proc.returncode}); fix it, then: "
                           f"python run_monthly.py --from {name}")
    return time.time() - start


def failure_message(name: str, e: BaseException) -> str:
    """What the summary says about a failure: a failed step's own message, else the error and where to resume."""
    if isinstance(e, RuntimeError):
        return str(e)
    return f"step '{name}' failed: {type(e).__name__}: {e}; fix it, then: python run_monthly.py --from {name}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--from", dest="start", choices=[s for s, _ in STEPS], help="resume from this step")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--list", action="store_true", help="list the steps and stop")
    args = parser.parse_args()

    names = [s for s, _ in STEPS]
    todo = STEPS[names.index(args.start):] if args.start else STEPS
    if args.list:
        for name, cmd in STEPS:
            print(f"{name:14} python {' '.join(cmd)}")
        return

    logs = output_dir("logs")
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / f"run_monthly_{datetime.now():%Y-%m-%d_%H%M}.log"
    done: list[tuple[str, str]] = []
    with open(path, "w", encoding="utf-8") as log:
        try:
            for name, cmd in todo:
                if args.skip_tests and name == "tests":
                    done.append((name, "skipped (--skip-tests)"))
                    continue
                if name in CONDITIONS and not CONDITIONS[name]():
                    done.append((name, f"skipped ({SKIP_REASON.get(name, 'nothing changed')})"))
                    continue
                print(f"\n===== {name}", flush=True)
                done.append((name, f"ok, {run_step(name, cmd, log):.0f} s"))
        except (Exception, KeyboardInterrupt) as e:   # D5: any failure, not only a failed step, ends in the summary
            msg = failure_message(name, e)
            done.append((name, "FAILED"))
            summary = "\n".join(f"  {n:14} {s}" for n, s in done)
            log.write(f"\n===== summary\n{summary}\n{msg}\n")
            print(f"\n===== summary\n{summary}\n\n{msg}\nLog → {path}")
            sys.exit(1)
        summary = "\n".join(f"  {n:14} {s}" for n, s in done)
        log.write(f"\n===== summary\n{summary}\n")
    print(f"\n===== summary\n{summary}\nLog → {path}\n"
          "Next: read the forecast's checks and the monitoring alerts above (or notebooks 03 and 04), then share the "
          "run's Excel (outputs/forecasts/production/<run_id>/forecast_<run_id>.xlsx).")


if __name__ == "__main__":
    main()
