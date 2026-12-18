# CLAUDE.md

Guidance for Claude Code when working in this repository. Human-facing documentation is in `README.md` and `docs/`.

## Project

Daily store-level footfall (ingoing visits) forecast, 18 months ahead, store x day, summed bottom-up to market and total. Six models (seasonal-naive, MSTL+ETS, ARIMA-Fourier, Ridge, LightGBM, XGBoost) share one interface and one rolling-origin backtest; the production forecast is XGBoost blended with ARIMA-Fourier on holidays and Easter and with Ridge in the Far band, then a per-market level correction. The repository runs on a synthetic sample for JSG Inc, a fictional retailer (`scripts/make_sample_data.py`).

## Commands

```bash
pip install -r requirements.txt
python scripts/make_sample_data.py            # rebuild data/sample/raw/ (deterministic, --seed)
python run_monthly.py                         # rebuild, tests, forecast, archive, monitoring, notebooks
python modelling/backtest.py --model xgboost  # any block in config/models.yaml
python modelling/backtest.py --model production --from-runs
python -m pytest -q
```

## Rules

- Paths only from `config/paths.yaml`, resolved from `DATA_ROOT` (default `data/sample/`, `data/io.py`). Never hardcode paths. Commit nothing from `data/` except `data/sample/raw/`.
- Target = ingoing visits; outgoing is a quality gate only. Label, never modify or drop: `visits_raw` untouched, `visits` nulled where invalid, plus `state`, `state_reason`, `is_target`, `qflag_*`. No statistical anomaly detection.
- Closed days are never zero-filled. Closures come from `StoreEvents` (Closing date / Store Status) and the calendar, never from opening hours.
- Store exclusions and history starts are explicit lists in `data/feature_engineering/f1_operational_clean.py`, each with a reason. Excluded stores keep their history and are not forecast.
- Lags and rolling stats are strictly past-only; splits are by date. `tests/test_leakage.py` covers them: add a case with every new lag.
- Horizon bands are defined once (`bands` in `config/models.yaml`) and read through `data/io.bands()`.
- Every module and test file opens with a docstring: its path, then what it does. `docs/CODE_MAP.md` is generated from them (`docs/generate_code_map.py`): change the docstring, never the map.
- The review notebooks are committed with their outputs and only read processed data; no pipeline logic in notebooks.
- `docs/RAW_DATA_INVENTORY.md` and `docs/CODE_MAP.md` are generated; decisions and their evidence live in `docs/DECISIONS.md` and `docs/VARIABLE_DECISIONS.md`.

## Layout

`data/io.py` paths and loaders · `data/sources` store events and disruptions · `data/feature_engineering` F1-F6 · `data/canonical` the modelling table · `modelling` models, backtest, combination, production forecast, level correction, ranges, Excel, run archive · `evaluation` metrics and live monitoring · `notebooks` review notebooks · `scripts` synthetic sample · `tests` pytest · `docs` documentation.
