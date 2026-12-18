"""
modelling/backtest.py

Expanding-window rolling-origin backtest: the same forecast dates and rows for every model.
For each forecast date o (month-ends, config/models.yaml):
    1. fit on canonical rows dated <= o (nothing later reaches the model)
    2. forecast every store known on o (a target day by o, not excluded) for o+1 ... o+548,
       cut at the last data day
    3. where the model gives no forecast, fall back to seasonal-naive, fitted on the same
       history (source "naive:<basis>")
    4. attach the actuals (visits, is_target) for scoring
    5. models listed in config `level_correction` (production): the per-entity level correction, at each
       forecast date from the run's earlier forecasts (modelling/level_correction.py; yhat_model keeps the model's)
Writes outputs/evaluation/backtest/<model>/<run_id>/predictions.parquet + run.yaml, and appends
the run's scores to outputs/evaluation/leaderboard.csv. No run is overwritten. run.yaml records the commit of
the code (git_state; a warning when code is not committed: a backtest goes on, a production forecast stops), the
data it read (data_fingerprint) and the package versions (environment): provenance(), shared with forecast.py.

    python modelling/backtest.py --model seasonal_naive
    python modelling/backtest.py --model production --from-runs   # a combination, from its members' saved runs
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import platform
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.io import (MANIFEST_FILE, REPO_DIR, canonical_path, models_config, operational_path,  # noqa: E402
                     output_dir, processed_dir, source_hash)
from data.feature_engineering.f1_operational_clean import EXCLUDED_STORES  # noqa: E402
from evaluation.metrics import leaderboard_rows, scored  # noqa: E402
from modelling.design_matrix import KEYS, forecast_frame  # noqa: E402
from modelling.interface import ForecastModel  # noqa: E402
from modelling.level_correction import correct_backtest  # noqa: E402
from modelling.runs import RUN_ID  # noqa: E402

pd.set_option("display.width", 200)

FALLBACK = "seasonal_naive"


# ── config ────────────────────────────────────────────────────────────────────

def load_config() -> dict:
    return models_config()


def make_model(name: str, cfg: dict) -> ForecastModel:
    spec = dict(cfg["models"][name])
    module, cls = spec.pop("class").rsplit(".", 1)
    model_cls = getattr(importlib.import_module(module), cls)
    if getattr(model_cls, "needs_bands", False):   # global models build their training rows per band
        spec["bands"] = cfg["bands"]
    if getattr(model_cls, "needs_config", False):  # a combination builds its members from the config
        spec["config"] = cfg
    return model_cls(**spec)


def load_canonical() -> pd.DataFrame:
    return pd.read_parquet(canonical_path())


# ── forecast dates and stores ─────────────────────────────────────────────────

def last_data_day(canonical: pd.DataFrame) -> pd.Timestamp:
    return canonical.loc[canonical["visits_raw"].notna(), "date"].max()


def forecast_dates(first: date | str, last: date | str, data_end: pd.Timestamp) -> list[pd.Timestamp]:
    """Month-ends from `first` to `last` (config `backtest`: YAML dates, or \"auto\" for the last one)."""
    # A month-end on the last data day would have nothing to score, so step back to the one before
    end = data_end - pd.offsets.MonthEnd(1) if str(last) == "auto" else pd.Timestamp(last)
    return list(pd.date_range(pd.Timestamp(first), end, freq=pd.offsets.MonthEnd()))


def stores_at(canonical: pd.DataFrame, forecast_date: pd.Timestamp) -> list[str]:
    """Stores we would have forecast on that date: traded a target day by then, not excluded."""
    seen = canonical.loc[(canonical["date"] <= forecast_date) & (canonical["is_target"] == 1), "store"].unique()
    return sorted(set(seen) - set(EXCLUDED_STORES))


# ── one forecast date ─────────────────────────────────────────────────────────

def with_fallback(pred: pd.DataFrame, naive: pd.DataFrame) -> pd.DataFrame:
    out = pred.copy()
    gap = out["yhat"].isna() & naive["yhat"].notna()
    out.loc[gap, "yhat"] = naive.loc[gap, "yhat"]
    out.loc[gap, "source"] = "naive:" + naive.loc[gap, "source"].astype(str)
    return out


def forecast_at(model: ForecastModel, canonical: pd.DataFrame, o: pd.Timestamp, bands: dict,
                fallback: ForecastModel | None, last_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """One forecast date: fit on rows dated <= o, forecast every store known on o up to the last band edge (or
    last_date), seasonal-naive where the model has nothing. Shared by the backtest and the production forecast
    (modelling/forecast.py), so production runs exactly what was scored."""
    history = canonical[canonical["date"] <= o]
    model.fit(history, o)
    frame = forecast_frame(canonical, o, bands, stores_at(canonical, o), last_date=last_date)
    pred = model.predict(frame)
    if fallback is not None:
        pred = with_fallback(pred, fallback.fit(history, o).predict(frame))
    return frame[KEYS].join(pred)


def run_forecast_date(model: ForecastModel, canonical: pd.DataFrame, o: pd.Timestamp,
                      bands: dict, data_end: pd.Timestamp, fallback: ForecastModel | None) -> pd.DataFrame:
    truth = canonical[["store", "date", "visits", "is_target"]]
    return forecast_at(model, canonical, o, bands, fallback, last_date=data_end).merge(truth, on=["store", "date"],
                                                                                      how="left")


def backtest(model_name: str, cfg: dict, canonical: pd.DataFrame) -> pd.DataFrame:
    bt = cfg["backtest"]
    data_end = last_data_day(canonical)
    model = make_model(model_name, cfg)
    fallback = None if model_name == FALLBACK else make_model(FALLBACK, cfg)
    parts = []
    for o in forecast_dates(bt["first_forecast_date"], bt["last_forecast_date"], data_end):
        parts.append(run_forecast_date(model, canonical, o, cfg["bands"], data_end, fallback))
        print(f"  {o.date()}: {len(parts[-1]):,} rows")
    return pd.concat(parts, ignore_index=True)


# ── outputs ───────────────────────────────────────────────────────────────────

def _git(*args: str) -> str:
    # quotePath off: non-ASCII paths come back as they are, not as octal escapes
    return subprocess.run(["git", "-c", "core.quotePath=false", *args], cwd=REPO_DIR,
                          capture_output=True, text=True, check=True).stdout


def is_code(path: str) -> bool:
    """A file that changes what a run computes: Python, config, requirements. Generated docs
    (RAW_DATA_INVENTORY.md, CODE_MAP.md, rewritten by run_monthly before the forecast) and notebooks are not."""
    return path.endswith(".py") or path.startswith("config/") or Path(path).name.startswith("requirements")


def changed_files(porcelain: str) -> list[str]:
    """Paths in `git status --porcelain` output: 'XY path', or 'R  old -> new' for a rename (the new path)."""
    return [line[3:].split(" -> ")[-1].strip('"') for line in porcelain.splitlines() if line.strip()]


def git_state() -> dict:
    """The commit the code is on and the code files changed since it (committed or not).
    commit "unknown" when git is not on the PATH (dirty None: cannot tell)."""
    try:
        commit = _git("rev-parse", "--short", "HEAD").strip()
        changed = changed_files(_git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None, "changed": []}
    code = [f for f in changed if is_code(f)]
    return {"commit": commit, "dirty": bool(code), "changed": code}


def code_state_problem(state: dict) -> str | None:
    """Why a run's code cannot be named by its commit, or None when it can (A1, 2026-12-08)."""
    if state["commit"] == "unknown":
        return "git was not found: install Git (on the PATH) and open a new terminal"
    if state["dirty"]:
        return f"code changed since the last commit ({', '.join(state['changed'])}): commit it first"
    return None


PACKAGES = ("pandas", "numpy", "pyarrow", "scikit-learn", "xgboost", "lightgbm", "statsforecast", "PyYAML")


def environment() -> dict:
    """Python and the versions of the packages that compute a run (A3, 2026-12-08): a fresh install with other
    versions can give other numbers."""
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None
    return {"python": platform.python_version(), **versions}


def _modified(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")


def data_fingerprint() -> dict:
    """What a run read (A3, 2026-12-08): the canonical table's own hash, the latest source hash of every feature
    (from the features manifest: a hash of the raw files each was built from) and the traffic export's name, size
    and date. Two runs with the same fingerprint read the same data."""
    canonical = canonical_path()
    manifest = pd.read_csv(processed_dir("features") / MANIFEST_FILE)
    export = operational_path()
    return {
        "canonical": {"hash": source_hash([canonical]), "modified": _modified(canonical)},
        "features": manifest.groupby("feature")["source_hash"].last().to_dict(),
        "traffic_export": {"file": export.name, "bytes": export.stat().st_size, "modified": _modified(export)},
    }


def provenance(git: dict | None = None) -> dict:
    """The run.yaml blocks that say exactly what made a run: code (git), data (inputs), packages (environment)."""
    return {"git": git or git_state(), "inputs": data_fingerprint(), "environment": environment()}


def save_run(pred: pd.DataFrame, board: pd.DataFrame, model_name: str, run_id: str, cfg: dict,
             data_end: pd.Timestamp, seconds: float, extra: dict | None = None, prov: dict | None = None) -> Path:
    run_dir = output_dir("backtest") / model_name / run_id
    if run_dir.exists():   # D5: run ids are to the minute
        raise FileExistsError(f"Backtest run {model_name}/{run_id} already exists: two runs started in the same "
                              f"minute. Wait a minute and start again")
    run_dir.mkdir(parents=True)
    pred.to_parquet(run_dir / "predictions.parquet", index=False)
    meta = {
        "model": model_name, "run_id": run_id, **(prov or provenance()), "data_end": str(data_end.date()),
        "forecast_dates": [str(d.date()) for d in sorted(pred["forecast_date"].unique())],
        "rows": len(pred), "seconds": round(seconds, 1),
        "backtest": cfg["backtest"], "bands": cfg["bands"], "model_config": cfg["models"][model_name], **(extra or {}),
    }
    with open(run_dir / "run.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, sort_keys=False, default_flow_style=None)
    board_path = output_dir("evaluation") / "leaderboard.csv"
    board.to_csv(board_path, mode="a", header=not board_path.exists(), index=False)
    return run_dir


def report(pred: pd.DataFrame, board: pd.DataFrame) -> None:
    print("\nScores (WAPE primary; bias + = forecast too high):")
    print(board.drop(columns=["run_id", "model"]).to_string(index=False, formatters={
        "wape": "{:.4f}".format, "bias": "{:+.2%}".format, "rmse": "{:.0f}".format,
        "coverage": "{:.1%}".format, "pct_naive": "{:.1%}".format, "pct_level": "{:.1%}".format}))
    s = scored(pred)
    print("\nForecast basis, share of scored days by band:")
    print(s.groupby("band", sort=False)["source"].value_counts(normalize=True).unstack(fill_value=0)
          .map("{:.1%}".format).to_string())


def latest_run(model_name: str) -> str:
    """The newest backtest run of the model. Only folders named like a run id count (review fix D2): a stray folder
    such as `old` would otherwise be taken as the latest run and feed the level correction, ranges and monitoring."""
    base = output_dir("backtest") / model_name
    runs = sorted(p.name for p in base.iterdir() if p.is_dir() and RUN_ID.match(p.name)) if base.exists() else []
    if not runs:
        raise FileNotFoundError(f"No backtest run of {model_name} in {base}: run python modelling/backtest.py "
                                f"--model {model_name} first")
    return runs[-1]


def from_runs(model_name: str, cfg: dict, canonical: pd.DataFrame,
              picks: list[str]) -> tuple[pd.DataFrame, pd.Timestamp, dict]:
    """A combination's backtest from its members' saved runs: `picks` = member=run_id, the latest run otherwise."""
    model = make_model(model_name, cfg)
    if not hasattr(model, "combine_saved_runs"):
        raise ValueError(f"{model_name} is not a combination of saved runs")
    chosen = dict(p.split("=", 1) for p in picks)
    unknown = set(chosen) - set(model.members)
    if unknown:
        raise ValueError(f"Not members of {model_name}: {sorted(unknown)}")
    runs = {m: chosen.get(m) or latest_run(m) for m in model.members}
    print("From saved runs: " + ", ".join(f"{m} {r}" for m, r in runs.items()))
    pred, data_end = model.combine_saved_runs({m: output_dir("backtest") / m / r for m, r in runs.items()},
                                              canonical[["store", "date", "days_to_easter", "is_public_holiday"]])
    return pred, pd.Timestamp(data_end), {"source_runs": runs}


def main() -> None:
    # Piped output (Tee-Object) falls back to cp1252 on Windows, which has no "→"
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--from-runs", nargs="*", metavar="MEMBER=RUN_ID",
                        help="combinations only: build from the members' saved runs (latest unless named)")
    args = parser.parse_args()
    model_name = args.model
    # Taken before the run: the code that is running, even if files are edited during a multi-hour backtest
    git = git_state()
    if problem := code_state_problem(git):
        print(f"WARNING: {problem}. The run goes on; run.yaml records it.")
    prov = provenance(git)   # with --from-runs, each member's own run.yaml holds the data it was fitted on
    cfg = load_config()
    canonical = load_canonical()
    run_id = datetime.now().strftime("%Y-%m-%d_%H%M")
    start = time.time()
    if args.from_runs is not None:
        pred, data_end, extra = from_runs(model_name, cfg, canonical, args.from_runs)
        print(f"Backtest {model_name}, run {run_id}, data to {data_end.date()} (the member runs')")
    else:
        data_end, extra = last_data_day(canonical), None
        print(f"Backtest {model_name}, run {run_id}, data to {data_end.date()}")
        pred = backtest(model_name, cfg, canonical)
    lc = cfg.get("level_correction")
    if lc and model_name in lc["models"]:
        # Per forecast date, from the same run's earlier forecasts: what production would have applied then
        pred, factors = correct_backtest(pred, canonical, lc)
        table = factors.pivot(index="forecast_date", columns="entity", values="factor")
        print("Level correction factors per forecast date (1 = none):")
        print(table.to_string(float_format="{:.3f}".format))
        extra = {**(extra or {}), "level_correction": lc,
                 "level_factors": {str(pd.Timestamp(o).date()): {e: float(v) for e, v in r.items()}
                                   for o, r in table.iterrows()}}
    board = leaderboard_rows(pred, run_id, model_name)
    report(pred, board)
    run_dir = save_run(pred, board, model_name, run_id, cfg, data_end, time.time() - start, extra, prov)
    print(f"\nSaved → {run_dir}\nLeaderboard → {output_dir('evaluation') / 'leaderboard.csv'}")


if __name__ == "__main__":
    main()
