# Operations: the monthly run

In production the forecast is refreshed **once a month**, as soon as the previous month's traffic is in the BI tool. One command does the work; the person running it supplies fresh inputs before and reads the checks after. Most problems are in the data (a sensor, the export, a file left open), not in the model.

## 1. Inputs

Only the traffic export changes every month; the other files change when the business changes them. Save each file with the same name in the same folder and close it before running.

| File | When | What to do |
|---|---|---|
| `raw/operational/operational_traffic_transactions.xlsx` | every month | Export the daily store matrix (ingoing, outgoing, transactions) from 1 January 2023 to yesterday. Title rows above the header and the spelling of the headers (`Visits`, `visits`, `[visits]`) are detected |
| `raw/promotions/Instore promotions.xlsx` | when promotions are confirmed | Every day once in the `Daily` sheet (offer and tier). A day without a promotion is forecast as no promotion, so a missing one biases the forecast low |
| `raw/store_master/StoreMasterData.xlsx` | when stores open, close or are refurbished | Save the new master; the run rebuilds `StoreEvents` when the master is newer |
| `raw/calendar/disruptions.xlsx` | when an outside event happens or is announced | Add a row in `Events` (white columns); the run fills the grey ones |

## 2. Run

```bash
python run_monthly.py              # every step, in order; stops at the first failure
python run_monthly.py --list       # the steps
python run_monthly.py --from forecast   # resume after fixing what stopped it
```

Everything is printed and written to `outputs/logs/run_monthly_<time>.log`.

| Step | What it does |
|---|---|
| `store_events` | Rebuilds the open/closed calendar per store, only if the master changed |
| `disruptions` | Checks `disruptions.xlsx`, fills stores of regional and city events, measures past events, suggests an `adjust` % for announced ones |
| `f1` … `f6` | The six features: cleaning and labels, calendar, store facts, profiles, lags, promotions |
| `canonical` | Joins them; stops if a feature is older than its inputs |
| `inventory`, `code_map` | Regenerate `docs/RAW_DATA_INVENTORY.md` and `docs/CODE_MAP.md` |
| `tests` | The test suite |
| `forecast` | Pre-checks, the recipe's fits, the 18-month forecast, level correction, ranges, adjustments, Excel, output checks |
| `archive` | Previous runs to `archive/` (latest of each of the 5 months before); safe to repeat |
| `monitoring` | Scores every kept run against what has happened; bias alerts |
| `notebook_01/03/04` | Re-run the data, forecast and monitoring notebooks with their outputs |

## 3. Read the checks

The `forecast` step prints its checks; they are also in the run's `run.yaml` and in notebook 03, section 1. **A stop** means the run did not finish; **a warning** means it finished and someone must explain the warning before the forecast is shared.

| Check | Kind | What to do |
|---|---|---|
| Code not committed / git missing | stop | Commit, or use `--one-off` for a test run |
| Feature older than its inputs; canonical older than a feature | stop | Re-run from the step named |
| A store's like-for-like over 8 weeks moved ≥ 40% against its country | stop | A broken counter: exclude the store in F1 with a reason. A real change: add it to `level_shift.accepted` with who and when |
| … moved ≥ 25% | warning | Find out why before sharing |
| A store without traffic for 28 days; with traffic but no valid day for 28 days | warning | Ask the store or sensor owner; exclude a broken counter |
| Stores added or dropped since the last run | warning | Expected after an opening, a closure or an exclusion |
| Data older than 7 days | warning | Check the export date |
| Promotion calendar ends within 90 days | warning | Ask the business for the next promotions |
| Announced disruption without an `adjust` | warning | Decide the adjustment (0 is a decision) |
| Integrity, Excel ≠ parquet | stop | A bug: do not share; the run stays `.partial` |
| Revision > 5% vs the previous run (entity-month) | warning | Find the reason (new data, a promotion, a level factor) and tell the business |
| Like-for-like > 10% vs last year (entity-month) | warning | Usually Easter moving or promotions missing |
| Year-on-year step > 5% at a band edge | warning | A model edge, not the business: look at the band's members |

Then open `notebooks/03_production_forecast.ipynb` (the forecast against last year per market, ranges, what it is made of, adjustments, Excel equal to the files) and `notebooks/04_forecast_monitoring.ipynb` (how the previous runs did). Every **Check** cell must show ✅; a failed check stops the notebook.

## 4. Monitoring: three questions

**Is it as accurate as we said?** The live entity-day WAPE of the Near band (a market's day, next 4 weeks) against the backtest headline and against seasonal-naive on the same days. Live is thin at first: a monthly run adds about a month of Near days, Mid days arrive from the second month, Far days a year after a run.

**Is a market drifting?** For each kept run, band and market, the traffic that came in against the run's own 80% range for a market-month. About one check in five lands outside by chance; outside in the same direction on two runs in a row is drift. Check the data first (a dark sensor, a closure, a reopening), then the business (a promotion missing, a new store), then the level correction.

**Did the level correction do something sensible?** Per market, actual ÷ forecast over the last 91 days of earlier forecasts (made at most 91 days ahead). Where a store of the market closed in the last year and the forecasts ran low, the new forecast is raised by the gap, never above what the closed stores had and never above +10%. It never lowers a forecast. Factors at or a little above 1.00, moving little between runs, are normal; a factor at the cap needs a look.

## 5. Share

Send `outputs/forecasts/production/<run_id>/forecast_<run_id>.xlsx`. Its About tab names the run, the data end, the promotions known, the level factors and how to read the tabs (daily, ISO weekly, monthly; quarter, period and full year; per store, market and total; forecast, 80% range, last year, change and like-for-like, adjusted visits where an announced disruption has an `adjust`). Commit the notebooks with their outputs and the regenerated docs.

## 6. Less often

| Job | Command |
|---|---|
| A one-off forecast (a scenario, a promotion question) | `python modelling/forecast.py --one-off <name>`: `outputs/forecasts/one_off/`, never archived |
| Apply an announced disruption to an existing run | fill `adjust`, `python data/sources/build_disruptions.py`, then `python modelling/adjustments.py --run <run_id>` |
| Rebuild a run's Excel | `python modelling/forecast_report.py --run <run_id>` |
| Re-run the backtests (recipe or data changed) | `python modelling/backtest.py --model <name>` for each member, then `--model production --from-runs`; re-run notebook 02 and the model notebooks |
| Upgrade packages | In a separate environment: upgrade, run the tests and a one-off forecast, compare with the latest run, then re-create `requirements-lock.txt` |
| Archive a run by hand | Never: `python modelling/runs.py` is safe to repeat |
