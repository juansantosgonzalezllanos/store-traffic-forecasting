# Sample data

The repository ships with a synthetic sample for **JSG Inc**, a fictional retailer: 62 measured stores in five markets, daily traffic from 1 January 2023 to 15 December 2026, and every other raw file the pipeline reads. It is built by one script, deterministic for a given seed, and committed under `data/sample/raw/`:

```bash
python scripts/make_sample_data.py            # rebuild data/sample/raw/ (seed 7, ~15 s)
python scripts/make_sample_data.py --seed 11  # another draw of the same story
```

Nothing in it comes from a real company's data. Formats, column names, sheet names and quirks (bracketed BI headers, a banner above the store master header, the odd casing of a calendar column) are the production ones, so the code runs unchanged.

## Files

| File | Grain | What it holds |
|---|---|---|
| `raw/operational/operational_traffic_transactions.xlsx` | store × day | BI export: `[visits]` (ingoing), `[Sum of outgoing_visits]`, `[transactions]`, ISO keys. A row exists when there is traffic or a sale |
| `raw/store_master/StoreMasterData.xlsx` | store | Store master behind a report banner (`Printed: 2026-12-16`): entity, name, ownership, opening, closing and renovation dates, status, size (nSQM), location type, city, postal code, coordinates. Includes rows the pipeline must leave out (no counter, franchise, cancelled and recoded, a project not opened, another market) |
| `raw/store_master/ValidTrafficStoreList.xlsx` | store | The measured-store panel: 62 stores with a trusted counter |
| `raw/store_master/StoreEvents.parquet` | store × day | Open/closed and refurbishment flags, built from the master by `data/sources/build_store_events.py` |
| `raw/calendar/calendar.xlsx` | day | 100 flag columns, 2021-2028: public and regional holidays of DK, ES, IT, GB and SE, Easter, Black Friday, Valentine's, Halloween, Mother's and Father's Day, school breaks. Built by `scripts/sample_calendar.py` from public rules |
| `raw/calendar/disruptions.xlsx` | event | 23 outside events (strikes, storms, floods, heat, a nationwide power cut), 10 marked `use_in_model = Y`, 2 announced for 2027 (one with an `adjust` %). `build_disruptions.py` fills the measured columns |
| `raw/promotions/Instore promotions.xlsx` | day / week | Promotion calendar 2024-2027 (name, offer, tier); 2027 holds only what is "confirmed so far" (winter and spring) |
| `raw/benchmark_index/`, `raw/weather/`, `raw/campaigns/` | | Sources tested and not used as features; only listed in the inventory |

## How the traffic is made

```
visits = store level × country weekday shape × store year shape (pooled toward its country)
         × December / Easter / Black Friday / January effects × holiday effect or closure
         × promotion lift (tier 1 +10%, tier 2 +3%) × market trend × store drift × market shocks × noise
```

- **Level** by country and location type (terminal > mall > street), lightly scaled by size.
- **Seasonality**: a month shape per country, interpolated to days, with a store's own departure from it (random yearly waves); tourist stores get a summer bump.
- **Holidays**: each store closes on a holiday with a fixed habit (Christmas Day everywhere, Easter Sunday in DK, GB and SE, most national holidays in Spain), the same every year, so the "always closed on this holiday" rule has something to learn. Open holidays move traffic up or down.
- **Sundays**: most Spanish stores close on Sundays except in December (and summer for malls), two stop Sunday opening from 2024; two Danish stores open every other Sunday; UK Sundays are shorter.
- **Noise**: an AR(1) store component, daily noise and a shock shared by each market (weather and the like).
- **Transactions** follow visits with a store conversion around 0.32 (higher in December); **outgoing** visits match ingoing within about 1%.

## The cases the code was written for

Every store list and rule in `data/feature_engineering/f1_operational_clean.py` and the modelling layer has a counterpart in the sample, so each fix is exercised:

| Case | Sample stores | Code that handles it |
|---|---|---|
| Both sensors undercount (conversion jumps, invisible to the in/out check) | ES011012 from May 2025 | `EXCLUDED_STORES` |
| Counter dark for four months, then back | GB011017 | `EXCLUDED_STORES` until ~4 weeks of data; `forecast.silent_stores` |
| Counter dark since June / no traffic and no sales since November | IT011009, IT011011 | `EXCLUDED_STORES` |
| Broken counter: ~70 visits a day while sales are normal | IT011013 from September 2026 | `EXCLUDED_STORES`; `forecast.dark_stores` (B1) |
| Partly failing sensor: −45% like-for-like vs its market | GB011019 | `forecast.level_shifts` (B2) found it; `EXCLUDED_STORES` |
| A week missing from the export, then back | IT011010 | stays in (the F1 comment) |
| Short history, then a gap of 4-17 months | IT011004, GB011006, IT011002 | `HISTORY_START` |
| Outgoing sensor faulty, ingoing fine | DK011003 | `INOUT_EXEMPT` |
| In and out disagree for a few weeks | GB011008, SE011003 | family 2, `inout_div` |
| Repeated counts, zero with sales, fewer visits than sales | ES011010, GB011011, scattered | family 1 |
| Sensor outages while trading; quiet days with normal conversion; days not opened | IT011007, ES011004, GB011010, scattered | family 3, `low_run` / `low_level`, `low_demand`, `no_sales` |
| Three months without data in a year | ES011014 (Aug-Oct 2024) | m2's gate: target days in every calendar month |
| Counters installed in autumn 2024 in older stores | GB011015, GB011016, GB011018, GB011020 | m0's level fallback moved like the country |
| New stores with set-up days | IT011014, ES011013, SE011006 | `pre_opening` |
| Refurbishments, closed or trading through | DK011004, ES011003, GB011003, IT011006, SE011002 | `refurb` |
| Closures with closing-down sales (+25% in the last week) | DK011002, DK011005, DK011007 (2026), GB011014, ES011006 (small, Oct 2026) | `closing_down`; level correction after a closure, limited to the closed stores' share |
| The stores left gain part of the closed stores' visitors | DK01 from March 2026 | level correction (`shrink_after_closure`) |
| Outside events marked for the model | 10 events, e.g. ES01 power cut 2025-04-28, ES01 floods 2024-10-30 | `disruption` label; `build_disruptions.py` measures each |
| Announced events | IT01 strike 2027-01-23 (adjust −12%), ES01 strike 2027-02-11 (no adjust) | `adjustments.py`; the forecast pre-check warns on the one without a decision |
| Promotion calendar ending soon | 2027 holds winter and spring only | the forecast pre-check `PROMO_AHEAD_DAYS` |

Store ids keep the production shape (entity code + store number: `DK011003` is store 1003 of entity `DK01`), because the code reads the entity from the first four characters and the country from the first two. Store names are invented (`<city> <descriptor>`), on public city coordinates and postal codes.

## A history of monthly runs

On real data the monthly runs accumulate: each new forecast learns its level correction from the runs the business already received, and monitoring scores them against what happened. A fresh sample has none, so `python scripts/replay_monthly_runs.py` makes one production run as of each of the last five month-ends (July to November 2026), with the archive step after each, before `run_monthly.py` makes the run from the data end. Each replayed run fits only on data up to its own forecast date (the backtest's `forecast_at`); two things come from today's view, as in the backtest: the 80% ranges (from the latest backtest) and the store exclusions in F1. Without the replay the pipeline still runs; monitoring reports that no run has scored days yet and notebook 04 is skipped.

## What the sample is and is not

- It reproduces the **shape** of the production data and its problems, so the pipeline, the tests and the notebooks run end to end and every rule fires.
- It does not reproduce the **difficulty** of real traffic: day to day it is smoother, so Near and Mid score better than in production; its markets drift down in ways two years back cannot see, so Far scores about as in production, with a larger bias. Results on the sample show how the pipeline works; the production results (quoted in the README and in `docs/DECISIONS.md`) are the ones that say how good the method is.
- The calendar's public holidays are real; its school breaks are typical national patterns, not official regional dates.
