"""
modelling/runs.py

Where production runs live and the archive rule (plan step 8, Juan 2026-12-07).

    outputs/forecasts/<model>/<run_id>/            the latest run: the one the business uses
    outputs/forecasts/<model>/archive/<run_id>/    the previous runs: the latest of each period (config `archive`)
    models/<model>/<run_id>/ and models/<model>/archive/<run_id>/   the fitted model of each run, the same way

After each new run of a model listed in config `archive`, every other run of that model moves to archive/, where only
the latest run of each `period` (month, ISO week or day of the run's forecast date) stays, for the `keep_previous`
periods before the current run's (C2, Juan 2026-12-10; it counted runs before, so re-runs pushed whole months out):
previous forecasts can be revisited and scored against what happened (live monitoring, evaluation/live.py, and the
level correction's evidence) without flooding the shared drive. Runs of the current run's period are replaced by it.
Hand-made files (C2): a run records the files it wrote in run.yaml (`files`); anything else in a run folder (an Excel
someone saved there) is moved to outputs/ad_hoc/ before the run is archived or deleted, never deleted with it.
One-off runs (`forecast.py --one-off NAME`, like the Black Friday 2026 one-off) live in outputs/forecasts/one_off/
and are never archived or deleted by this rule.

The archive is its own run step, after the forecast (A2, 2026-12-08, Juan): a failed forecast moves nothing, and
this step can be run again on its own until it succeeds; a second run finishes what a failed one left and changes
nothing else. What moved and what went is added to the newest run's run.yaml (`archive`).

    python modelling/runs.py                     # every model in config `archive`
    python modelling/runs.py --model production
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import sys
from datetime import date
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.io import models_dir, output_dir  # noqa: E402

ARCHIVE = "archive"
RUN_ID = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}$")   # forecast.py's run ids; nothing else is ever moved or deleted
PERIODS = ("month", "week", "day")
# What runs made before 2026-12-10 wrote; later runs list their files in run.yaml (`files`)
OLD_RUN_FILES = ["run.yaml", "store_day.parquet", "entity_day.csv", "total_day.csv", "ranges.csv", "adjustments.csv",
                 "forecast_{run_id}.xlsx"]


def run_dirs(base: Path) -> list[Path]:
    """Run folders directly under base (the latest), oldest first."""
    if not base.exists():
        return []
    return sorted(p for p in base.iterdir() if p.is_dir() and RUN_ID.match(p.name))


def all_runs(base: Path) -> list[Path]:
    """The latest run and the archived ones, oldest first (by run id: the time the run was made)."""
    return sorted(run_dirs(base) + run_dirs(base / ARCHIVE), key=lambda p: p.name)


def find_run(base: Path, run_id: str) -> Path:
    """A run's folder, latest or archived (so `--run <id>` keeps working after the run is archived)."""
    for p in (base / run_id, base / ARCHIVE / run_id):
        if p.is_dir():
            return p
    raise FileNotFoundError(f"No run {run_id} in {base} or its archive")


def run_meta(run_dir: Path) -> dict:
    meta_path = run_dir / "run.yaml"
    return (yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}) if meta_path.exists() else {}


def period_of(run_dir: Path, period: str) -> str:
    """The run's period, from its forecast date (run.yaml), else the date in its run id: 2026-12 (month), 2026-W50
    (ISO week) or 2026-12-08 (day)."""
    if period not in PERIODS:
        raise ValueError(f"archive period {period!r}: one of {PERIODS}")
    d = date.fromisoformat(str(run_meta(run_dir).get("forecast_date") or run_dir.name[:10]))
    if period == "month":
        return f"{d.year}-{d.month:02d}"
    if period == "week":
        year, week, _ = d.isocalendar()
        return f"{year}-W{week:02d}"
    return d.isoformat()


def own_files(run_dir: Path) -> set[str]:
    """The files the run wrote: run.yaml `files`, or the fixed list for runs made before that was recorded."""
    files = run_meta(run_dir).get("files")
    names = files if files else [f.format(run_id=run_dir.name) for f in OLD_RUN_FILES]
    return {"run.yaml", *names}


def move_hand_made(run_dir: Path, ad_hoc: Path) -> tuple[list[str], list[str]]:
    """Move every file or folder a run did not write to ad_hoc/ (C2, Juan: hand-made files are ad hoc), so it is never
    deleted with the run. A name already in ad_hoc/ gets the run id added, so nothing is overwritten. Returns what
    moved and what could not (a file open in Excel)."""
    moved, failed = [], []
    own = own_files(run_dir)
    for p in sorted(run_dir.iterdir()):
        if p.name in own:
            continue
        dest = ad_hoc / p.name
        if dest.exists():
            dest = ad_hoc / f"{p.stem} ({run_dir.name}){p.suffix}"
        try:
            _move(p, dest)
            moved.append(f"{run_dir.name}/{p.name} -> ad_hoc/{dest.name}")
        except OSError as e:
            failed.append(f"{run_dir.name}/{p.name} ({e.__class__.__name__})")
    return moved, failed


def runs_to_keep(archived: list[Path], current: Path, period: str, keep: int) -> set[str]:
    """The latest archived run of each period, for the newest `keep` periods before the current run's."""
    now = period_of(current, period)
    latest: dict[str, str] = {}
    for p in archived:   # oldest first, so the last one seen of each period is its latest
        key = period_of(p, period)
        if key < now:
            latest[key] = p.name
    return {latest[k] for k in sorted(latest)[-keep:]} if keep > 0 else set()


def archive_previous(output_base: Path, model_base: Path, current: str, period: str, keep: int,
                     ad_hoc: Path) -> dict:
    """Move hand-made files out of every run folder (to ad_hoc), then every run but `current` into archive/ (outputs
    and models alike), then keep only runs_to_keep there. A run is its output folder plus its model: a model whose
    run is not kept (or that never had an output folder) is deleted with it. Returns what moved and what went.
    A folder that cannot be moved is reported in not_moved, never raised: the other runs are still archived."""
    moved, deleted, not_moved, hand_made, stuck = [], [], [], [], set()
    for p in run_dirs(output_base) + run_dirs(output_base / ARCHIVE):
        done, failed = move_hand_made(p, ad_hoc)
        hand_made += done
        if failed:
            # Left where it is, and its run is not deleted either (below), so nothing hand-made is lost
            not_moved += failed
            stuck.add(p.name)
    for base in (output_base, model_base):
        for p in run_dirs(base):
            if p.name != current:
                name = f"{'outputs' if base == output_base else 'models'}/{p.name}"
                dest = base / ARCHIVE / p.name
                if dest.exists():
                    # Moving into an existing folder would nest the run inside it: left for a person to look at
                    not_moved.append(f"{name} (already in {ARCHIVE}/)")
                    continue
                try:
                    _move(p, dest)
                except OSError as e:
                    not_moved.append(f"{name} ({e.__class__.__name__})")
                    continue
                if base == output_base:
                    moved.append(p.name)
    kept = runs_to_keep(run_dirs(output_base / ARCHIVE), output_base / current, period, keep)
    failed = []
    for base in (output_base, model_base):
        for p in run_dirs(base / ARCHIVE):
            if p.name not in kept and p.name not in stuck:
                name = f"{'outputs' if base == output_base else 'models'}/{p.name}"
                try:
                    _make_writable(p)   # flags first: rmtree cannot recover from a folder it may not open
                    shutil.rmtree(p, onexc=_writable_and_retry)
                    deleted.append(name)
                except OSError as e:
                    # The run is already complete: a folder the synced drive will not let go of is reported, not fatal;
                    # the next run tries again
                    failed.append(f"{name} ({e.__class__.__name__})")
    return {"moved": moved, "kept": sorted(kept), "deleted": deleted, "not_deleted": failed, "not_moved": not_moved,
            "hand_made": hand_made}


def _writable(p: Path) -> None:
    """Add owner read and write (and, for a folder, the right to open it) to what p already allows. On Windows only
    the write bit counts: it clears the read-only flag. On Linux a folder without the open bit cannot be emptied."""
    extra = stat.S_IREAD | stat.S_IWRITE | (stat.S_IEXEC if p.is_dir() else 0)
    os.chmod(p, stat.S_IMODE(p.stat().st_mode) | extra)


def _writable_and_retry(func, path, _exc) -> None:
    """OneDrive marks synced folders read-only, so rmdir is refused (2026-12-07): clear the flag and retry once.
    The folder holding the path too: removing an entry needs its folder writable (Linux)."""
    p = Path(path)
    for q in (p.parent, p):
        if q.exists():
            _writable(q)
    func(path)


def _make_writable(folder: Path) -> None:
    """Clear the read-only flag OneDrive puts on a synced folder and everything in it (top down, so every folder is
    open before it is walked)."""
    _writable(folder)
    for root, dirs, files in os.walk(folder):
        for name in dirs + files:
            _writable(Path(root) / name)


def _move(src: Path, dest: Path) -> None:
    """Rename a run folder into archive/ (or a hand-made file to ad_hoc/): one step on the same drive, so it moves
    whole or not at all. Not
    shutil.move: when Windows refuses the rename it copies, then fails to delete the original, leaving the run in
    both places (A2 replay, 2026-12-08). Refused (OneDrive's read-only flag, 2026-12-07): clear the flags and try
    once more; a second refusal (a file still open, a sync lock) is raised and the caller reports it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src, dest)
    except PermissionError:
        _make_writable(src)
        os.rename(src, dest)


def archive_latest(output_base: Path, model_base: Path, period: str, keep: int, ad_hoc: Path) -> dict:
    """The archive step: the newest run folder stays, every other run is archived (archive_previous), and the result
    is added to the newest run's run.yaml. Safe to run again: moved and deleted accumulate, the rest is the latest
    state, so a second run after a failure leaves the record of both."""
    runs = run_dirs(output_base)
    if not runs:
        return {"current": None, "moved": [], "kept": [], "deleted": [], "not_deleted": [], "not_moved": [],
                "hand_made": []}
    current = runs[-1]
    res = archive_previous(output_base, model_base, current.name, period, keep, ad_hoc)
    meta_path = current / "run.yaml"
    if meta_path.exists():
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
        before = meta.get("archive") or {}
        meta["archive"] = {**res, **{k: list(dict.fromkeys((before.get(k) or []) + res[k]))
                                     for k in ("moved", "deleted", "hand_made")}}
        meta_path.write_text(yaml.safe_dump(meta, sort_keys=False, default_flow_style=None), encoding="utf-8")
    return {"current": current.name, **res}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", action="append", help="default: every model in config `archive`")
    args = parser.parse_args()
    from modelling.backtest import load_config   # here, not at the top: backtest's imports need not load for tests
    arc = load_config()["archive"]
    blocked = False
    for model in args.model or arc["models"]:
        res = archive_latest(output_dir("forecasts") / model, models_dir() / model, arc["period"],
                             arc["keep_previous"], output_dir("ad_hoc"))
        print(f"{model}: latest run {res['current']}; moved {res['moved'] or 'none'}; kept {res['kept'] or 'none'} "
              f"(latest of each {arc['period']}, {arc['keep_previous']} before the current); "
              f"deleted {res['deleted'] or 'none'}")
        if res["hand_made"]:
            print(f"Hand-made files moved to outputs/ad_hoc/: {res['hand_made']}")
        if res["not_deleted"]:
            print(f"WARNING: could not delete {res['not_deleted']} (synced-drive lock?): the next run tries again")
        if res["not_moved"]:
            print(f"NOT MOVED: {res['not_moved']}")
            blocked = True
    if blocked:
        # Exit 1 so run_monthly stops here: the forecast is saved; only the archive is unfinished
        print("The forecast is saved; only the archive is unfinished. Close anything using those folders (Excel, "
              "File Explorer) or wait for OneDrive to sync, then: python run_monthly.py --from archive")
        sys.exit(1)


if __name__ == "__main__":
    main()
