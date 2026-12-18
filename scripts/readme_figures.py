"""
scripts/readme_figures.py

Draws the README's figures in docs/img/ from the pipeline's own outputs, so they always show the latest run:
    cleaning_example.png   two stores, raw count vs the target F1 keeps (processed/features/operational_clean.parquet)
    backtest_wape.png      entity-day WAPE per model and band, latest run of each model (outputs/evaluation/leaderboard.csv)
    forecast_weekly.png    total weekly visits: actual, the latest production forecast with its 80% range, last year
                           (the run's business Excel, tab Total Weekly)

    python scripts/readme_figures.py              # every figure whose inputs exist
    python scripts/readme_figures.py forecast     # one of: cleaning, backtest, forecast
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from data.io import feature_path, output_dir  # noqa: E402
from modelling.runs import run_dirs  # noqa: E402

IMG = REPO / "docs" / "img"
INK, MUTED, GRID, TEAL, INDIGO, AMBER, RAW = "#0F172A", "#64748B", "#E2E8F0", "#0D9488", "#4F46E5", "#B45309", "#94A3B8"
NAMES = {"seasonal_naive": "m0 seasonal-naive", "mstl_ets": "m1 MSTL+ETS", "arima_fourier": "m2 ARIMA-Fourier",
         "ridge": "m3 Ridge", "lightgbm": "m4 LightGBM", "xgboost": "m5 XGBoost", "production": "Production"}
EXAMPLES = [("GB011003", "In-sensor undercounts for two years: labelled inout_div, left out"),
            ("IT011013", "Counter breaks, sales carry on: the store is excluded, history kept")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def tidy(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def cleaning() -> Path:
    f1 = pd.read_parquet(feature_path("operational_clean"))
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
    for ax, (store, title) in zip(axes, EXAMPLES):
        d = f1[f1["store"] == store].set_index("date")
        w = d[["visits_raw", "visits", "transactions"]].resample("W").mean()
        ratio = d["transactions"] / d["visits_raw"]
        if (d["is_target"] == 1).any():
            conv = ratio[d["is_target"] == 1].median()
        else:                # an excluded store has no target day: its conversion in its first year
            conv = ratio[ratio.index < ratio.index.min() + pd.Timedelta(days=365)].median()
        ax.plot(w.index, w["transactions"] / conv, color=AMBER, lw=1.0, ls=(0, (2, 2)), label="sales ÷ usual conversion")
        ax.plot(w.index, w["visits_raw"], color=RAW, lw=1.6, label="raw count (visits_raw)")
        ax.plot(w.index, w["visits"], color=TEAL, lw=2.0, label="target the models learn from (visits)")
        ax.set_title(f"{store}: {title}", loc="left", color=INK, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("visits per day (weekly mean)")
        tidy(ax)
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    return save(fig, "cleaning_example.png")


def backtest() -> Path:
    lb = pd.read_csv(output_dir("evaluation") / "leaderboard.csv")
    lb = lb[(lb["run_id"] == lb.groupby("model")["run_id"].transform("max")) & (lb["level"] == "entity")]
    models = [m for m in NAMES if m in set(lb["model"])]
    scores = {NAMES[m]: lb[lb["model"] == m].set_index("band")["wape"] for m in models}
    fig, ax = plt.subplots(figsize=(9.0, 3.9))
    y, h = np.arange(len(models)), 0.26
    for k, (band, color) in enumerate([("near", TEAL), ("mid", INDIGO), ("far", AMBER)]):
        vals = [scores[NAMES[m]].get(band, np.nan) for m in models]
        bars = ax.barh(y + (k - 1) * h, vals, height=h, color=color, label=band.capitalize())
        for b, v, m in zip(bars, vals, models):
            if not np.isnan(v):
                ax.text(v + 0.0015, b.get_y() + h / 2, f"{v:.3f}", va="center", fontsize=7,
                        color=INK if m == "production" else MUTED, fontweight="bold" if m == "production" else "normal")
    ax.set_yticks(y, [NAMES[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlabel("entity-day WAPE, all forecast dates (lower is better)")
    ax.set_xlim(0, np.nanmax([v.max() for v in scores.values()]) * 1.18)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1.0, -0.13), fontsize=8)
    ax.set_title("Backtest on the sample (synthetic data)", loc="left", color=INK, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return save(fig, "backtest_wape.png")


def forecast() -> Path:
    run = run_dirs(output_dir("forecasts") / "production")[-1]
    tw = pd.read_excel(run / f"forecast_{run.name}.xlsx", sheet_name="Total Weekly")
    tw = tw[tw["days"] == 7]
    tw["first_day"] = pd.to_datetime(tw["first_day"])
    act, fc = tw[tw["source"].str.contains("actual")], tw[tw["source"].str.contains("forecast")]
    k = 1000
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.fill_between(fc["first_day"], fc["low"] / k, fc["high"] / k, color=TEAL, alpha=0.15, lw=0, label="80% range")
    ax.plot(tw["first_day"], tw["last_year"] / k, color=RAW, lw=1.2, ls=(0, (2, 2)), label="last year (364 days earlier)")
    ax.plot(act["first_day"], act["adjusted_visits"] / k, color=INK, lw=1.8, label="actual")
    ax.plot(fc["first_day"], fc["adjusted_visits"] / k, color=TEAL, lw=2.0, label="forecast (production recipe)")
    ax.axvline(fc["first_day"].min(), color=MUTED, lw=0.8, ls="--")
    ax.set_ylabel("weekly visits, thousands, all stores")
    ax.set_ylim(bottom=0)
    ax.set_title(f"Run {run.name}: actual to the data end, then 18 months ahead", loc="left", color=INK,
                 fontsize=9.5, fontweight="bold")
    tidy(ax)
    ax.legend(frameon=False, loc="lower left", fontsize=8, ncol=2)
    fig.tight_layout()
    return save(fig, "forecast_weekly.png")


def save(fig, name: str) -> Path:
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / name, dpi=160)
    plt.close(fig)
    return IMG / name


FIGURES = {"cleaning": cleaning, "backtest": backtest, "forecast": forecast}


def main() -> None:
    names = sys.argv[1:] or list(FIGURES)
    for name in names:
        try:
            print(f"{name}: saved → {FIGURES[name]()}")
        except (FileNotFoundError, IndexError) as e:   # no run yet, or no backtest yet
            print(f"{name}: skipped, its input does not exist yet ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
