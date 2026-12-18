"""
scripts/results_table.py

Writes the sample's backtest scoreboard into README.md, between the `sample-results` markers, from the latest run of
each model in outputs/evaluation/leaderboard.csv. Run it after the backtests (and `--model production --from-runs`):

    python scripts/results_table.py            # update README.md
    python scripts/results_table.py --print    # print the table only

The table is entity-day WAPE per band (the level the business plans on), store-day and total-day next to it, bias of
the production recipe, all forecast dates. Production results are quoted separately in the README; the two are never
mixed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from data.io import output_dir  # noqa: E402

README = REPO / "README.md"
START, END = "<!-- sample-results:start -->", "<!-- sample-results:end -->"
ORDER = [("seasonal_naive", "m0 seasonal-naive"), ("mstl_ets", "m1 MSTL+ETS"), ("arima_fourier", "m2 ARIMA-Fourier"),
         ("ridge", "m3 Ridge"), ("lightgbm", "m4 LightGBM"), ("xgboost", "m5 XGBoost"), ("production", "**Production**")]
BANDS = ["near", "mid", "far"]


def latest_scores(path: Path) -> pd.DataFrame:
    lb = pd.read_csv(path)
    lb = lb[lb["run_id"] == lb.groupby("model")["run_id"].transform("max")]
    return lb


def cell(lb: pd.DataFrame, model: str, level: str) -> str:
    rows = lb[(lb["model"] == model) & (lb["level"] == level)].set_index("band")
    vals = [f"{rows.loc[b, 'wape']:.3f}" if b in rows.index else "–" for b in BANDS]
    return " / ".join(vals)


def table(lb: pd.DataFrame) -> str:
    dates = lb[(lb["model"] == "seasonal_naive") & (lb["level"] == "store")].set_index("band")["forecast_dates"]
    days = lb[(lb["model"] == "seasonal_naive") & (lb["level"] == "store")].set_index("band")["target_days"]
    lines = ["| Model | Entity-day Near / Mid / Far | Store-day Near / Mid / Far | Total-day Near / Mid / Far |",
             "|---|---|---|---|"]
    for model, label in ORDER:
        if model not in set(lb["model"]):
            continue
        bold = model == "production"
        e, s, t = (cell(lb, model, lv) for lv in ("entity", "store", "total"))
        lines.append(f"| {label} | {f'**{e}**' if bold else e} | {s} | {t} |")
    prod = lb[(lb["model"] == "production") & (lb["level"] == "store")].set_index("band")
    bias = ", ".join(f"{b} {prod.loc[b, 'bias']:+.1%}" for b in BANDS if b in prod.index)
    note = (f"\nSample backtest, all forecast dates ({int(dates.get('near', 0))} Near, {int(dates.get('mid', 0))} Mid, "
            f"{int(dates.get('far', 0))} Far; {int(days.sum()):,} scored store-days). WAPE, lower is better. "
            + (f"Production recipe bias: {bias}. " if bias else "")
            + "Reproduce: the backtests, then `python scripts/results_table.py`.")
    return "\n".join(lines) + "\n" + note


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--print", action="store_true", help="print the table, leave README.md as it is")
    args = ap.parse_args()
    t = table(latest_scores(output_dir("evaluation") / "leaderboard.csv"))
    if args.print:
        print(t)
        return
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"README.md has no {START} ... {END} block")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    README.write_text(f"{head}{START}\n{t}\n{END}{tail}", encoding="utf-8")
    print(f"README.md updated:\n{t}")


if __name__ == "__main__":
    main()
