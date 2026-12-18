# Architecture and data flow

## The chain

```mermaid
flowchart TB
    subgraph raw [raw/ inputs]
        OP[BI export<br/>visits in/out, transactions]
        SM[Store master<br/>+ panel]
        CAL[Calendar]
        DIS[Disruptions]
        PR[Promotions]
    end
    SM --> SE[build_store_events<br/>open / closed / refurb per day]
    DIS --> BD[build_disruptions<br/>check, fill stores, measure]
    OP --> F1
    SE --> F1
    CAL --> F1
    BD --> F1
    F1[F1 operational_clean<br/>label, never drop] --> F4[F4 seasonal profiles]
    F1 --> F5[F5 lags and as-of levels]
    CAL --> F2[F2 calendar events<br/>Easter / Christmas aligned dates]
    SM --> F3[F3 store attributes<br/>forecast grid to 2028]
    F2 --> F5
    F2 --> F6
    PR --> F6[F6 promotions]
    F3 --> F4
    F3 --> F5
    F1 & F2 & F3 & F4 & F5 & F6 --> C[(canonical.parquet<br/>history + forecast rows)]
    C --> BT[backtest.py<br/>25 month-end origins]
    C --> FC[forecast.py<br/>18 months from the last data day]
    BT --> LB[(leaderboard.csv<br/>predictions per run)]
    LB --> FC
    FC --> LC[level correction<br/>ranges, adjustments]
    LC --> XL[store_day.parquet · entity_day · total_day<br/>business Excel · run.yaml]
    XL --> AR[runs.py archive]
    XL --> LV[live.py monitoring<br/>live WAPE, bias alerts]
```

`run_monthly.py` chains it in this order: `store_events` (only when the master is newer) → `disruptions` → `f1` … `f6` → `canonical` → `inventory` → `code_map` → `tests` → `forecast` → `archive` → `monitoring` → `notebook_01/03/04`. Every step is a script that also runs alone; `--from <step>` resumes after a fix and `--list` prints the steps. The backtests are not part of the monthly run: they are re-run when the recipe or the data changes.

## Folders

Code and data live apart. In production the code is in git and the data in a shared drive; here the data root defaults to the bundled sample (`DATA_ROOT`, `data/io.py`).

```
<DATA_ROOT>/
├── raw/            operational/ store_master/ calendar/ promotions/ (+ sources not used)
├── processed/      features/<feature>.parquet + _manifest.csv · canonical/canonical.parquet + _manifest.csv
├── models/         production/<run_id>/model.pkl (latest) · production/archive/
└── outputs/        forecasts/production/<run_id>/ (latest) · forecasts/production/archive/ · forecasts/one_off/
                    evaluation/backtest/<model>/<run_id>/ · evaluation/leaderboard.csv · evaluation/live/
                    logs/ · ad_hoc/
```

Every path is in `config/paths.yaml`, read only through `data/io.py`; every input file is named once, there.

## Contracts

**Features** (`data/feature_engineering/README.md`): one script and one parquet per feature, a manifest row per build (source hash, rows, date range), idempotent, past-only. `build_canonical.py` stops if a feature is older than its inputs; `forecast.py` stops if the canonical table is older than a feature.

**Labels, not deletions.** F1 keeps `visits_raw` untouched and writes `visits` (the target, null where invalid), `state` (traded / closed / unobserved), `state_reason` (first matching rule), `is_target` and one `qflag_*` per quality rule. Nothing is dropped, so every decision can be audited and reversed.

**The canonical table** holds every history row (2023 to the last data day) and the forecast rows (F3's store-days after it, to 2028-12-31) of stores not excluded, minus days a store will not trade: Sundays of stores that close on Sundays, holidays on which it was closed in every past year, and in ES and DK Sundays it did not open on a year earlier.

**Which column may a model use at horizon h** (header of `data/canonical/build_canonical.py`):

| Columns | Rule |
|---|---|
| `visits*`, `transactions`, `state*`, `is_target`, `qflag_*` | never an input (same-day facts) |
| `lag_1y*`, `lag_2y*`, their promotion status | only where the lag's age ≥ h (`_alt` +7 days, `_smooth` −14) |
| F4 profiles | the version of h's band (`_near`, `_mid`, `_far`) |
| `as_of_*`, `closes_sundays` | taken from the forecast date's row, never the target row |
| calendar, last year's calendar (`cal_1y_*`), store facts, promotions | known in advance, any h |

`modelling/design_matrix.py` enforces it for every model, and `tests/test_leakage.py` checks it.

**Models** (`modelling/README.md`): one interface (`fit`, `predict`, `save`, `load`). `fit` gets rows dated ≤ the forecast date; `predict` gets the design matrix for the target rows; a model returns NaN where it cannot forecast and the seasonal-naive fills it, so every model covers the same rows. Global models (m3-m5) learn from past forecasts replayed at every month-end before the forecast date (`design_matrix.training_frame`), with every input gated exactly as at forecast time.

## Run safety

- A forecast run writes to `<run_id>.partial` and is renamed only when complete; a crash leaves no half-written run.
- A production run stops if git cannot name the code (uncommitted `.py`, `config/` or `requirements`); `run.yaml` records the commit, the input files read and the package versions. A `--one-off` run only warns.
- Pre-checks warn on old data, stores without traffic or without a valid day for 28 days, stores added or dropped since the last run, a promotion calendar ending within 90 days and announced disruptions without a decision; a store's like-for-like moving 40% or more against its country stops the run until a person decides.
- Output checks after the run: integrity (duplicates, gaps, non-positive values, totals that do not add up) and the Excel equal to the parquet stop the run; revisions against the previous run, like-for-like against last year and steps at band edges warn.
- The archive is its own step after the forecast, so a failed forecast moves nothing; it keeps the latest run of each of the 5 previous months and moves hand-made files to `outputs/ad_hoc/`.
