# modelling/

Step 5: the models and the backtest that compares them. Design and decisions: `docs/DECISIONS.md` (sections 5-9).

What each file does, what uses it and which test covers it: [`docs/CODE_MAP.md`](../docs/CODE_MAP.md), section 2 (generated from the code; each module's docstring is its description). This README keeps how to run the backtest, the contract every model follows and how to add one.

Model settings and the backtest dates: `config/models.yaml`. Scoring: `evaluation/metrics.py`.

## Run

```bash
python modelling/backtest.py --model seasonal_naive
python modelling/backtest.py --model mstl_ets
python modelling/backtest.py --model arima_fourier
python modelling/backtest.py --model ridge                     # production: about 2 h; sample: tens of minutes
python modelling/backtest.py --model lightgbm                  # production: about 3 h
python modelling/backtest.py --model xgboost                   # the main model; production: 2.5 to 5 h
python modelling/backtest.py --model production --from-runs    # seconds: built from the members' latest saved runs
python modelling/forecast.py                                   # the production forecast from the last data day
```

The monthly production run chains the data rebuild, the tests, `forecast.py`, the monitoring (`evaluation/live.py`) and the notebooks: `python run_monthly.py` (run book: `docs/operations.md`).

Writes `outputs/evaluation/backtest/<model>/<run_id>/` (`predictions.parquet`, `run.yaml`) and appends to `outputs/evaluation/leaderboard.csv`. A run is never overwritten. A combination (`production`) can also be backtested with a full refit (no `--from-runs`, hours); from saved runs it combines the members' forecasts exactly as they were backtested (a refit should match, the members being deterministic, but that has not been run), and `run.yaml` records which member runs it used (`source_runs`). Re-run it after a new m5, m2 or m3 backtest.

## The contract

- **h** = target date − forecast date, in days (h = 1 is the next day). **Bands:** near 1-28, mid 29-364, far 365-548.
- **`fit`** gets canonical rows dated ≤ the forecast date and nothing later (tested in `tests/test_leakage.py`).
- **`predict`** gets `design_matrix.forecast_frame(...)`: one row per store × target date, with:
  - no same-day facts (`visits*`, `transactions`, `state*`, `is_target`, `qflag_*`)
  - `lag_1y*` / `lag_2y*` nulled where their age is below h (`_alt` +7 days, `_smooth` −14: its newest day); `cal_*` (last year's calendar) never
  - the band's F4 profile as `weekday_index` / `week_index`
  - `as_of_*` from the forecast date's row
  - keys `store, entity, date, forecast_date, h, band`; `store` and `h` are inputs
- A model returns `yhat` = NaN where it cannot forecast. The backtest then uses seasonal-naive and sets `source = "naive:<basis>"`, so every model covers the same rows. The leaderboard reports the share (`pct_naive`).
- Forecast dates are month-ends from 2024-11-30 to the last one before the data end. On each date, only stores with a target day by then and not excluded are forecast.

- **Global models** (m3 onward, one fit for all stores) learn from `design_matrix.training_frame(history, o, bands)`: `forecast_frame` replayed on every month-end before o, cut at o, target days only, label `log_visits`. Every training input is gated exactly as at forecast time. They extend `interface.GlobalModel`, which holds what m3-m5 share (starting point, `fit`, `predict`); a model adds `_fit_band` (how it learns) and `_correction` (what it has learned says for new rows). m4 and m5 also share `_fit_band`; each has its own library calls in `_pick_trees` and `_train`. A class with `needs_bands = True` gets the band edges from the backtest config.

## Adding a model

1. Create `mN_<name>.py` with a `ForecastModel` subclass. It picks its own columns from the frame.
2. Add a block under `models:` in `config/models.yaml` (`class:` plus its parameters).
3. Add `tests/test_mN_<name>.py`, then run the backtest.
4. Add `notebooks/mN_<name>.ipynb`: the model explained (Why / Show / Check), ending with a check that it reproduces the latest backtest run. Give the model a `components()` method so the notebook only plots. Commit it with outputs. The run appears in `02_model_comparison.ipynb` automatically.
