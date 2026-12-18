# Variable decisions (step 2)

Which sources and columns the forecast uses, with the evidence for each. **Evidence numbers are production results** (the panel described below); the sample in `data/sample/` has the same columns and cases, not the same numbers.
Settled 2026-09-08, **closed 2026-10-19**, small revisions to 2026-10-23, Christmas alignment 2026-10-27, last year's calendar and smoothed lags 2026-10-30, disruptions 2026-11-20, closing-down week 2026-11-25, 2027 promotions 2026-11-30, store exclusions to 2026-12-17. Reopen only with a dated note here.
What exists in `raw/` is in `RAW_DATA_INVENTORY.md` (generated, here on the sample); why the pipeline is built as it is, in `DECISIONS.md`.

## Panel

`raw/store_master/ValidTrafficStoreList.xlsx` is the authoritative store list. In production: **about 150 stores** in five markets, about 177,000 traffic store-days from 2023-01-01 (sample: 62 stores, about 79,000).

Variance shares and correlations below were measured on an earlier extract of the production panel. Total variance of log ingoing traffic 0.4075; known-in-advance structure (store, store x weekday, country x week-of-year, holidays, lifecycle) reaches R2 0.735.

## Use

| Variable | Evidence | Decision |
|---|---|---|
| **Ingoing visits** (target) | Reporting's definition of footfall | Target |
| **Outgoing visits** | median in/out gap 0.90% | Quality gate only, not a feature |
| Store identity | **51.1%** of variance alone | Largest single driver |
| Store x day of week | **+11.7pp** | Weekday shape differs per store (F4 `weekday_index_*`) |
| Country x week of year | **+9.8pp** | Christmas dominates (F4 `week_index_*`, store shape pooled toward country, K = 26) |
| Holiday + school flags | +0.7pp | Per country, 2021-2028 |
| Event distance (Easter, Black Friday, Christmas) | lag-364 WAPE 0.273 near Easter vs 0.162 elsewhere | Moving feasts need distance, not calendar position |
| Days since opening | +0.2pp | Recomputed per row from the Opening date, not "Latest opening date" (that is the reopening after a refurbishment) |
| Lag 364 / 371 | corr 0.239 / 0.203 | Only lag reaching past one month. F5 `lag_1y` (Easter-aligned; same calendar date on 23-31 Dec) and `lag_2y` for the Far band, with `lag_*_age` for exact horizon gating |
| **Last year's calendar** (2026-10-30) | 170 of 360 public-holiday country-days (2023-28) have a lag day that was not a holiday, and 142 normal days have one that was (fixed-date holidays move weekday; Ascension is outside the Easter alignment). m3 on days around a holiday, Far: WAPE 0.338, +24% bias | F2 `cal_1y_*` / `cal_2y_*`: the aligned day's holiday, holiday name, regional holiday, day before/after, bridge day, school holiday, shopping event. Calendar, so no lag gate |
| **Smoothed last-year value** (2026-10-30) | m3 on normal days (half its error) no better than m0 (Mid 0.143 vs 0.142; m2 0.134): a single day last year is noisy | F5 `lag_1y_smooth` / `lag_2y_smooth`, next to the raw lags (never replacing them): median of the aligned day and the same weekday ±1-2 weeks (at least 3 of 5 clean); gated at lag age − 14 (its newest day), so the gate stays exact. An input for the ML models, never the starting value: as m3's Mid anchor it won on 3 design dates but lost on all 23 (2026-10-31: Mid 0.1487 vs 0.1466 with the raw day; holidays 0.300 vs 0.245, as the median removes last year's holiday). m4 confirms with importance and an ablation |
| **Christmas alignment** (2026-10-27) | seasonal-naive WAPE on 23-31 Dec: 0.19 → 0.15 Near, 0.25 → 0.17 Mid, 0.32 → 0.17 Far | On 23-31 Dec F2 `aligned_date_*` = the same calendar date one (two) years back, not the same weekday; `lag_*_age` 365-366 (730-731) keeps the horizon gate exact |
| Short lags 1-28d | corr 0.437 (1d), 0.298 (7d), 0.119 (28d) | Dead by ~4 weeks. Built as F5 `as_of_*` on the **forecast** date, so they are valid at every horizon |
| Transactions | 99.9% coverage | Lagged only, never same-day (F5 `as_of_tx_mean_*`) |
| **Store trend** | stores ~2% below last year (median) | F5 `as_of_yoy_28d/91d/364d`, capped 0.5-2.0. The model stage still tests whether it helps |
| **In-store promotions** | +6.2% traffic on promotion days (vs same weekday last year without one); tier 1 +10.9%, tier 2 +2.7% | `Daily` sheet 2024-2027 (2027 added 2026-11-30: 2027 will have promotions, entered as the business confirms them); no promotions in 2023 (0, not unknown), and a day of the file without one, or in 2028 (outside the file), is "no promotion" (a known value). Needed so a 2027 day without a promotion is not forecast with last year's uplift (F6). `lag_1y_promo_*` / `lag_2y_promo_*` keep their traffic lag's horizon gate (2026-11-04): the flag only explains that day's traffic, so both are known or blank together |
| nSQM | filled for every panel store (80-490 m²) | The only size measure |
| LocationType | Street, Mall, Terminal | |
| Latitude / longitude | filled for all stores | Store attributes |
| **Closing date** | 8 panel stores closed in production (a closure wave in one market, two elsewhere; sample: DK011002, DK011005, DK011007, GB011014, ES011006) | Ends a store's rows only; no `days_to_closing` feature. Closed stores keep their history for training (avoids survivorship bias) and are not forecast |
| **Refurbishment days** (label, not feature) | 174 panel days, 7 stores | `state_reason = refurb`, `is_target = 0`: the forecast is for normal trading, and a depressed refurbishment week would otherwise leak into next year's lag and profile. Accepted residual bias: unrecorded refurbishments stay in |
| **Closures** | `StoreEvents.parquet`, from Closing date / Store Status only | The Closing date is the last trading day: closed = date > Closing date |
| **Staff floor** (2026-10-23) | 23 target days had ≤ 20 visits, 17 on Sundays | A day with ≤ 20 ingoing visits is never a target (no transactions → `no_sales`, otherwise `low_level`): the relative family 3 rule has no reference level in early 2023 or at Sunday-light stores |
| **Excluded stores** | Only demonstrably broken sensors, each with a dated reason: both sensors undercounting (conversion jumps, invisible to the in/out check), counters dark for months while the master says Open, a counter reading ~70 a day while sales are normal, a −46% like-for-like on days labelled clean (found by the B2 level-shift check). A store comes back in when its data returns (one did after a week missing from the export). Sample: the six stores in `EXCLUDED_STORES` | History kept, not forecast (all labelled `excluded_store`) |
| **Closing-down week** (label, not feature; 2026-11-25) | 8 stores closed: they move like their market until the last week, which runs +23% against it (median; +21% to +71% in the market with the closure wave) | F1 `closing_down`: the last 7 days up to the Closing date of a store closed for good, not a target, raw kept (50 store-days). The stores left in the market gain traffic (like-for-like −10% to −14% before the closures, +5% to +10% after): handled by the level correction after the model, not as a feature (one event) |
| **Disruptions** (2026-11-20) | `raw/calendar/disruptions.xlsx`: 195 events (strikes, storms, floods, power cuts), each measured on our own traffic against stores or entities that were not hit; on ordinary days an entity is within -21% / +29% of the other four 90% of the time. 11 events marked `use_in_model = Y` (observed, ≤ 10 days, -21% to -44%): 597 store-days | Explicit list kept by people (`data/sources/build_disruptions.py` checks it and measures each event): marked days are `disruption` in F1, not a target, raw kept, and left out of F5's transaction means. Only past days; announced (future) events are not a model input |
| **History start after a long gap** (2026-10-27) | Three stores with a few weeks to months of 2023 data, then 133-518 days without data; each has > 2 years of clean data since (sample: IT011004, GB011006, IT011002) | Explicit list in F1 (`HISTORY_START`): days before are `before_history_start`, not a target, raw kept. Rule behind the list: gap > 90 days followed by ≥ 2 years of data. Other gaps are filled inside the statistical models only (≤ 28 days: the same weekday's last value; > 28 days: the same days 52 weeks earlier or later, moved to the level around the gap) |

## Discard

| Variable | Evidence | Verdict |
|---|---|---|
| gSQM | about 1 in 7 panel stores have 0 (unknown); nSQM covers size | Out |
| Refurbishment as a feature | start/end filled for about a quarter of the stores; master keeps only the latest renovation | Out: incomplete records would bias the forecast |
| Opening hours | static snapshot, Sunday filled for about a third | Out: no history of changes. **Never a closure rule** |
| Special hours | free text, about a quarter filled, mostly past dates | Out |
| Catchment / cannibalisation | not measured, static | Out |
| Weather (5 variables) | strongest corr -0.057; all five under 0.2% of variance | Out |
| Consumer confidence, inflation | corr -0.004 | Out |
| Benchmark footfall index | strongest external signal, but backward-looking | Out: no future values at forecast time |
| `campaign_active` flag | active on 100% of rows | Out |
| Campaign slot | effects -2.3% to +3.7%, but the same slots recur at the same time every year | Out: week-of-year features already carry it |
| Planned openings / closures / refurbishments | not in any folder | Out: new stores never enter the training sample |
| Paid media, competitor | no data | Do not exist |
