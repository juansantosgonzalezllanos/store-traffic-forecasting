# Store Traffic Forecasting · 18-month daily footfall forecast

[![tests](https://github.com/juansantosgonzalezllanos/store-traffic-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/juansantosgonzalezllanos/store-traffic-forecasting/actions/workflows/tests.yml)

**Daily store-level footfall forecast, 18 months ahead:** a rule-based cleaning layer that labels every bad counter day instead of deleting it, Easter- and Christmas-aligned features, six models compared on one leakage-safe rolling-origin backtest, and a production recipe (XGBoost blended with ARIMA-Fourier and Ridge where each is strongest) with a level correction, 80% ranges, monitoring and a monthly run in one command.

`Python` · `XGBoost` · `LightGBM` · `statsforecast (MSTL, ETS, AutoARIMA)` · `scikit-learn` · `pandas` · `pyarrow` · `Plotly` · `pytest`

> **About this repository.** The forecast was designed for a multi-market retailer and runs there in production, monthly, as the business's traffic forecast. This public version is generalised: company names, store lists, data, internal documents and brand assets were removed, and the company is now **JSG Inc**, a fictional retailer. It ships with a **synthetic sample** (62 stores in five markets, 2023-2026) built by [`scripts/make_sample_data.py`](scripts/make_sample_data.py) in the production data format, with the data problems the code was written for. Results on the sample show how the pipeline works; they say nothing about any real retailer.
>
> **Adapted from production, not a drop-in tool.** The code is the production code with the employer-specific parts generalised. Its settings reflect one company's needs (markets, horizon, holidays, the store lists, the monthly cadence); code comments and [`docs/DECISIONS.md`](docs/DECISIONS.md) quote the production evidence behind each decision. To use it on other data, see [Tailored to the business](#tailored-to-the-business).

---

## What it does

| Layer | Question it answers | How |
|---|---|---|
| **Clean** | Which counts can a model trust? | Three physical rule families (impossible counts, in/out sensors disagreeing, implausible level against the store's own past) plus a staff floor; every day keeps its raw count and gets a label (`state_reason`), never deleted or edited |
| **Calendar** | Which day last year is comparable? | Holidays of five countries, Easter-aligned lags (same distance from Easter), Christmas by calendar date, last year's calendar as an input |
| **Features** | What is known when the forecast is made? | Store shape pooled toward its country (K = 26 weeks), last year's and two years' value, recent level and trend as of the forecast date, promotions; every lag gated by its age against the horizon |
| **Model** | How many visitors per store per day, 1-548 days ahead? | Seasonal-naive, MSTL+ETS, ARIMA-Fourier, Ridge, LightGBM, XGBoost on one interface; three horizon bands (Near ≤ 28 d, Mid ≤ 364 d, Far ≤ 548 d) |
| **Test** | Which model, and how good? | Expanding-window backtest on 25 month-end origins, WAPE at store, market and total level, every model on the same rows |
| **Combine** | What does the business get? | XGBoost, with the XGBoost/ARIMA average on holidays and Easter, and a third each with Ridge in Far; a per-market level correction after store closures; 80% ranges from backtest errors |
| **Operate** | Can someone else run it every month? | `run_monthly.py`: rebuild, tests, forecast with pre- and post-checks, archive, live monitoring with bias alerts, review notebooks, a business Excel |

## Architecture

```mermaid
flowchart LR
    A[BI export<br/>store master · calendar<br/>promotions · disruptions] --> B[F1 cleaning<br/>labels, never deletes]
    B --> C[F2-F6 features<br/>calendar · store · profiles<br/>lags · promotions]
    C --> D[(canonical table<br/>history + 2-year grid)]
    D --> E[Backtest<br/>6 models · 25 origins<br/>3 horizon bands]
    D --> F[Production forecast<br/>m5 + m2 + m3 recipe]
    E -->|errors| F
    F --> G[Level correction<br/>80% ranges · adjustments]
    G --> H[store / market / total<br/>Excel · run.yaml]
    H --> I{{Monitoring<br/>live WAPE · bias alerts}}
```

Every step is a script that runs alone; `run_monthly.py` chains them. Details in [`docs/architecture.md`](docs/architecture.md).

## Quickstart

Requires Python 3.12+ (every script stops at once on an older one) and Git (a production forecast records the commit it ran on, and stops if code is not committed).

```bash
git clone https://github.com/juansantosgonzalezllanos/store-traffic-forecasting.git
cd store-traffic-forecasting
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-lock.txt   # the exact versions the forecast is proven on (requirements.txt: minimums)

python run_monthly.py --list           # the monthly run's steps
python data/feature_engineering/f1_operational_clean.py   # ... f2 to f6, then:
python data/canonical/build_canonical.py
python modelling/backtest.py --model seasonal_naive        # seconds; then mstl_ets, arima_fourier, ridge, xgboost, lightgbm
python modelling/backtest.py --model production --from-runs
python run_monthly.py                  # rebuild, tests, forecast, archive, monitoring, notebooks
```

The sample's raw files are committed in `data/sample/raw/`; everything the pipeline writes lands next to them (`processed/`, `models/`, `outputs/`, git-ignored). To rebuild the sample, or draw another one: `python scripts/make_sample_data.py [--seed N]`. To run on other data, point `DATA_ROOT` (environment or `.env`) at a folder with the same `raw/` layout.

**Run times.** Seasonal-naive takes seconds; MSTL+ETS and ARIMA-Fourier a few minutes; Ridge about half an hour on two cores. LightGBM and XGBoost refit three global models at each of the 25 forecast dates and are the long ones: an hour or more on a laptop, more on two cores. In production (about 150 stores) LightGBM took about 70 minutes and XGBoost 2.5 hours.

**Reproduce the sample results** (the table and figures below), after the data steps above:

```bash
python modelling/backtest.py --model seasonal_naive   # likewise mstl_ets, arima_fourier, ridge, lightgbm, xgboost
python modelling/backtest.py --model production --from-runs
python scripts/replay_monthly_runs.py                 # monthly runs as of the last 5 month-ends: history for monitoring
python run_monthly.py                                 # the production forecast, archive, monitoring, notebooks 01/03/04
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_model_comparison.ipynb   # likewise m1 ... m5
python scripts/results_table.py                       # the sample table below
python scripts/readme_figures.py                      # the figures below
```

## Results

**In production** (about 150 stores, all 25 forecast dates; entity-day WAPE, the level the business plans on):

| Model | Entity-day Near / Mid / Far | Store-day Near / Mid / Far |
|---|---|---|
| m0 seasonal-naive (the bar) | 0.091 / 0.086 / 0.121 | 0.152 / 0.148 / 0.198 |
| m2 ARIMA-Fourier (best statistical) | 0.083 / 0.082 / 0.112 | 0.141 / 0.142 / 0.184 |
| m3 Ridge | 0.086 / 0.087 / 0.108 | 0.140 / 0.144 / 0.187 |
| m4 LightGBM | 0.080 / 0.074 / 0.114 | 0.130 / 0.134 / 0.187 |
| m5 XGBoost | 0.074 / 0.072 / 0.113 | 0.123 / 0.132 / 0.187 |
| **Production recipe** | **0.073 / 0.071 / 0.106** | **0.123 / 0.131 / 0.177** |

Total-day WAPE of the production recipe: 5.3% Near, 5.0% Mid, 8.0% Far. On the headline dates (from April 2025, closer to how it runs today) about 6.4% entity-day in Near and Mid. All six models and the evidence for each decision: [`docs/DECISIONS.md`](docs/DECISIONS.md).

**On the sample** (same code, same backtest, synthetic data):

<!-- sample-results:start -->
| Model | Entity-day Near / Mid / Far | Store-day Near / Mid / Far | Total-day Near / Mid / Far |
|---|---|---|---|
| m0 seasonal-naive | 0.081 / 0.079 / 0.115 | 0.140 / 0.140 / 0.175 | 0.054 / 0.052 / 0.095 |
| m1 MSTL+ETS | 0.075 / 0.078 / 0.116 | 0.129 / 0.134 / 0.170 | 0.054 / 0.057 / 0.093 |
| m2 ARIMA-Fourier | 0.062 / 0.066 / 0.106 | 0.115 / 0.118 / 0.155 | 0.040 / 0.041 / 0.084 |
| m3 Ridge | 0.065 / 0.075 / 0.113 | 0.113 / 0.128 / 0.169 | 0.044 / 0.050 / 0.088 |
| m4 LightGBM | 0.057 / 0.057 / 0.114 | 0.104 / 0.109 / 0.163 | 0.035 / 0.032 / 0.087 |
| m5 XGBoost | 0.056 / 0.060 / 0.126 | 0.104 / 0.115 / 0.174 | 0.035 / 0.035 / 0.101 |
| **Production** | **0.056 / 0.060 / 0.109** | 0.104 / 0.115 / 0.158 | 0.035 / 0.036 / 0.086 |

Sample backtest, all forecast dates (25 Near, 24 Mid, 13 Far; 441,042 scored store-days). WAPE, lower is better. Production recipe bias: near +0.3%, mid +2.1%, far +8.0%. Reproduce: the backtests, then `python scripts/results_table.py`.
<!-- sample-results:end -->

The sample is smoother than real traffic from day to day, so Near and Mid score better than in production (about 0.06 entity-day against 0.07). Far does not: the synthetic markets drift down, which two years back cannot see (Far bias +8%), and XGBoost alone is the weakest model there. The Far blend with ARIMA-Fourier and Ridge takes it from 0.126 to 0.109, which is why the recipe blends that band. Read the sample as proof that the pipeline runs end to end, not as a measure of the method.

## Tailored to the business

The choices below came from the production company's needs. They are settings or explicit lists, so they can be changed in one place:

| Choice | Why it was made | Where to change it |
|---|---|---|
| Markets: five entities, the country = the first two letters of the store id | The company's measured markets | `SCOPE` in `data/io.py`; `COUNTRIES` in F1/F2; `ENTITIES` and the region tables in `data/sources/build_disruptions.py` |
| 18-month horizon in three bands (28 / 364 / 548 days) | The planning cycle; the bands follow which lags exist | `bands` in `config/models.yaml` (the one definition everything reads) |
| Holidays, observances and school breaks per country | Shops close or change on them, differently per country | `raw/calendar/calendar.xlsx`; the mapping tables in `f2_calendar_events.py` (a new column stops the build until it is mapped) |
| Store lists: excluded stores, history starts, in/out exemptions | Demonstrably broken sensors, each with a reason | `EXCLUDED_STORES`, `HISTORY_START`, `INOUT_EXEMPT` in `f1_operational_clean.py` |
| Cleaning thresholds (10% in/out gap, 0.20 × level, staff floor 20 visits) | The reporting criterion and the company's counters | Constants at the top of `f1_operational_clean.py` |
| Sunday habits by last year in ES and DK | Seasonal and every-other-Sunday openings there | `SUNDAY_LAST_YEAR_ENTITIES` in `build_canonical.py` |
| Promotion calendar shared by all markets, tiers 1-2 | How the company runs promotions | `raw/promotions/`, `f6_promotions.py` |
| The recipe: m5, m2 on holidays and Easter, m3 in Far | Chosen on validation sets, confirmed on the backtest | `production` block in `config/models.yaml` |
| Level correction only after a store closure, up-only | The stores left gain visitors the model cannot see; the business preferred optimism | `level_correction` block |
| Monthly runs, 5 months of archive, headline from April 2025 | The refresh cadence | `archive`, `monitoring`, `reliability` blocks |
| The Excel's tabs (day, ISO week, month, quarter, period P1-P3, year) | How the business plans | `modelling/forecast_report.py` |

## Outputs

```
<DATA_ROOT>/outputs/
├── forecasts/production/<run_id>/     store_day.parquet · entity_day.csv · total_day.csv · ranges.csv
│                                      adjustments.csv · forecast_<run_id>.xlsx · run.yaml (checks, factors, provenance)
├── forecasts/production/archive/      the latest run of each of the 5 previous months
├── evaluation/backtest/<model>/<run_id>/   predictions.parquet · run.yaml
├── evaluation/leaderboard.csv         every backtest's WAPE, bias, RMSE per band and level
└── evaluation/live/                   live_wape.csv · alerts.csv
```

What they look like on the sample:

| The forecast against last year, with its 80% range | Every bad counter day labelled, never deleted |
|---|---|
| <img src="docs/img/forecast_weekly.png" alt="Weekly traffic: actual, forecast with 80% range, last year" width="420"> | <img src="docs/img/cleaning_example.png" alt="A store whose in-sensor undercounted: raw count vs target" width="420"> |

<img src="docs/img/backtest_wape.png" alt="Backtest WAPE by model and band on the sample" width="860">

The review notebooks are committed with their outputs and read top to bottom: [`01`](notebooks/01_canonical_review.ipynb) the modelling table, [`02`](notebooks/02_model_comparison.ipynb) the models compared, [`03`](notebooks/03_production_forecast.ipynb) the production forecast, [`04`](notebooks/04_forecast_monitoring.ipynb) monitoring, and one per model ([`m1`](notebooks/m1_mstl_ets.ipynb) … [`m5`](notebooks/m5_xgboost.ipynb)).

## Repository structure

```
├── run_monthly.py                 the monthly run in one command (step chain, --from, --list)
├── config/                        paths.yaml (every data path) · models.yaml (bands, backtest, models, recipe, checks)
├── data/
│   ├── io.py                      paths, loaders (header and sheet detection), manifest
│   ├── sources/                   store events from the master; disruptions: check, fill, measure
│   ├── feature_engineering/       F1-F6, one script and one parquet each
│   ├── canonical/                 the modelling table and its column contract
│   └── sample/raw/                the synthetic sample (committed)
├── modelling/                     interface, design matrix, m0-m5, backtest, combination, forecast,
│                                  level correction, ranges, adjustments, Excel, output checks, run archive
├── evaluation/                    metrics (WAPE, bias, RMSE by level) · live monitoring
├── notebooks/                     review notebooks, committed with outputs
├── scripts/                       sample data and calendar builders · README results table
├── docs/                          architecture, decisions, variables, design logs, operations, sample data, decks
├── tests/                         pytest suite (CI on every push)
└── .github/workflows/             GitHub Actions: pytest on Python 3.12 and 3.13, sample pipeline smoke run
```

## Tests

```bash
python -m pytest -q        # 308 tests, about a minute
```

| Suite | Covers |
|---|---|
| `test_f1_*` … `test_f6_*`, `test_canonical.py` | every cleaning rule and its precedence, store lists, Sunday flag as of each day, Easter and Christmas alignment, pooled profiles, lag gating, promotions, future rows left out |
| `test_leakage.py` | no input ever sees a day after the forecast date; lag ages against the horizon |
| `test_m0_*` … `test_m5_*`, `test_combine.py` | each model's contract, fallbacks, gates, the recipe's blend rules |
| `test_backtest.py`, `test_metrics.py`, `test_bands.py` | origins, scoring by level, one definition of bands |
| `test_forecast.py`, `test_level_correction.py`, `test_reliability.py`, `test_adjustments.py` | pre-checks (dark counters, level shifts, uncommitted code), level correction rules and limit, ranges, announced events |
| `test_forecast_report.py`, `test_output_checks.py`, `test_runs.py`, `test_live.py`, `test_run_monthly.py` | the Excel equals the parquet, output checks, archive rules, monitoring, the step chain |
| `test_io.py`, `test_build_disruptions.py`, `test_code_map.py` | header detection, disruptions file checks, every module documented |

## Documentation

- [Architecture and data flow](docs/architecture.md)
- [Design decisions and their evidence](docs/DECISIONS.md)
- [Variable decisions](docs/VARIABLE_DECISIONS.md)
- [LightGBM design log (m4)](docs/LIGHTGBM.md) · [XGBoost design log (m5)](docs/XGBOOST.md)
- [Operations: the monthly run](docs/operations.md)
- [Sample data](docs/sample-data.md)
- [Raw data inventory](docs/RAW_DATA_INVENTORY.md) and [code map](docs/CODE_MAP.md) (both generated)
- [Explainer deck](docs/traffic_forecast_explainer.pptx) · [Technical brief deck](docs/traffic_forecast_technical_brief.pptx)

The design logs cite one-off analysis scripts under `experiments/`. They were run once on production data to settle a decision and are not part of this repository; their results are recorded in the logs.

## Roadmap

Possible next steps, not built:

- Backtests on a fixed schedule in the cloud, with the leaderboard and notebook 02 refreshed automatically.
- Hierarchical reconciliation (MinT) as an alternative to bottom-up, measured against it at market level.
- Disruptions as a learned feature once a cause has enough events with a stable effect (about 15).
- Store openings in the forecast grid (planned stores enter only after they trade today).

## Limitations

- History starts in 2023, so Far (two years back) has little to learn from and is scored on 13 of 25 forecast dates.
- Promotions not yet entered for the coming year bias the forecast low (a promotion day is about +6% in production).
- The level correction rests on thin evidence (one market with a closure wave); it follows the reason for the correction and needs no threshold, but it is a judgement.
- In the backtest, a store's future rows carry its last Sunday-closing flag: a small look-ahead on about 1% of scored store-days. Production is unaffected.
- The synthetic sample reproduces the shape and the problems of the production data, not its difficulty.

## Licence and data

Code: MIT ([`LICENSE`](LICENSE)). Sample data: synthetic, generated by the scripts in `scripts/`; public holiday rules and city coordinates are public facts, store names and every number are invented.

## Author

**Juan Santos González-Llanos** · Data scientist · [LinkedIn](https://www.linkedin.com/in/juansantosgonzalezllanos)
