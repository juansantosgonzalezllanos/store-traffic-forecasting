# data/feature_engineering

One script per feature (F1-F6, run in this order). The canonical join is `data/canonical/build_canonical.py`.

## Contract for every script

- Name: `f<n>_<feature>.py`, e.g. `f1_operational_clean.py`.
- Reads raw sources via `config/paths.yaml` (and earlier feature outputs where needed, e.g. F4 and F5 read F1).
- Writes **one parquet** to `processed/features/<feature>.parquet`.
- Grain: one row per `store` x `date` (or per `date` / `country` x `date` for calendar-type features), with those keys as columns.
- Appends one row to `processed/features/_manifest.csv`: feature, source hash, rows, min/max date, built_at, expected cadence.
  - `expected_cadence` is a note for people (when the feature should be rebuilt); no code reads it (review fix E3,
    2026-12-15). Freshness is enforced elsewhere, on every run: `check_fresh` in `data/canonical/build_canonical.py`
    stops if a feature file is older than any of its inputs, and `forecast.py` stops if the canonical table is older
    than any feature file; `run_monthly.py` rebuilds every feature each month anyway.
  - The manifest is written only by code, never edited by hand, so it keeps rows of features since renamed or retired
    (e.g. `store_state`, 2026-10-20): the latest row per feature that exists is the one that counts.
- Idempotent: rerunning on the same inputs gives the same output.
- Past-only: lags and rolling stats never look ahead (tested in `tests/`).
- Runnable on its own: `python data/feature_engineering/f1_operational_clean.py`.
