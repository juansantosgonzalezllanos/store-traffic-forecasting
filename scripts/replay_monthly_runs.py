"""
scripts/replay_monthly_runs.py

Replays the monthly cadence on the sample: one production forecast as of each of the last N month-ends before the data
end, each followed by the archive step, as if the forecast had been run every month. Then run_monthly.py's forecast
from the data end has kept runs to learn from (live evidence for the level correction) and to be scored against what
happened (live monitoring, notebook 04). On real data the runs accumulate by themselves; this is for a fresh sample.

    python scripts/replay_monthly_runs.py             # the archive's keep_previous month-ends (5)
    python scripts/replay_monthly_runs.py --months 3

First it brings the data up to date (run_monthly.py's steps from store_events to canonical), so it also works on a fresh
checkout. Runs are production runs, so the code must be committed (forecast.py stops otherwise). Each takes a few
minutes.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from data.io import canonical_path, models_config  # noqa: E402
from run_monthly import CONDITIONS, STEPS  # noqa: E402

DATA_STEPS = ["store_events", "disruptions", "f1", "f2", "f3", "f4", "f5", "f6", "canonical"]


def month_ends(data_end: pd.Timestamp, n: int) -> list[pd.Timestamp]:
    """The last n month-ends strictly before the data end, oldest first."""
    last = (data_end.to_period("M") - 1).to_timestamp("M")   # the month-end before the data end's month
    return [(last.to_period("M") - k).to_timestamp("M") for k in range(n - 1, -1, -1)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--months", type=int, default=None, help="default: the archive's keep_previous")
    args = ap.parse_args()
    n = args.months or int(models_config()["archive"]["keep_previous"])
    for name, cmd in STEPS:
        if name in DATA_STEPS and CONDITIONS.get(name, lambda: True)():
            print(f"\n===== {name}: python {' '.join(cmd)}", flush=True)
            subprocess.run([sys.executable, *cmd], cwd=REPO, check=True)
    canonical = pd.read_parquet(canonical_path(), columns=["date", "visits_raw"])
    data_end = canonical.loc[canonical["visits_raw"].notna(), "date"].max()
    dates = month_ends(data_end, n)
    print(f"Data to {data_end.date()}: replaying production runs as of {', '.join(str(d.date()) for d in dates)}")
    for d in dates:
        for cmd in (["modelling/forecast.py", "--forecast-date", str(d.date())], ["modelling/runs.py"]):
            print(f"\n===== python {' '.join(cmd)}", flush=True)
            subprocess.run([sys.executable, *cmd], cwd=REPO, check=True)
    print("\nDone. Next: python run_monthly.py (the forecast from the data end, monitoring, notebooks)")


if __name__ == "__main__":
    main()
