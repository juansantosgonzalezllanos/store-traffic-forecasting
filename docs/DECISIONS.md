# Design decisions

Why the pipeline is built the way it is: each decision, its date and the evidence behind it. The original was built for one company's planning needs; **numbers in this document are production results** (about 150 stores in five markets, traffic from 2023, backtests on 25 month-end forecast dates) unless they say "sample". The code comments quote the same evidence next to the code that implements it. Variable-level decisions are in [`VARIABLE_DECISIONS.md`](VARIABLE_DECISIONS.md); the model design logs in [`LIGHTGBM.md`](LIGHTGBM.md) and [`XGBOOST.md`](XGBOOST.md).

Workflow rule throughout: **see the raw data → decide what to use → build each feature one at a time, reviewed before the next → canonical table → models in order of complexity, each against the previous ones on the same rows**.

---

## 1. Scope and target

| Decision | Why |
|---|---|
| Target = **ingoing visits**, daily, per store, 18 months (548 days) ahead | The planning horizon the business asked for; daily store grain so any aggregate (market, month, period, year) can be built |
| Outgoing visits = quality gate only | Median in/out gap 0.9%: a check on the counter, not information about demand |
| Panel = the stores with a trusted counter (`ValidTrafficStoreList`) | The reporting definition of footfall |
| **Bottom-up**: store forecasts summed to market and total, no separate market model (2026-11-19) | Stores open, close and lose sensors, so a market series is not stable; summing stores handles that and keeps every level consistent. Production market-day WAPE 0.065-0.068 on the headline dates vs 0.077-0.079 for ARIMA on the market series |
| Metric: **WAPE** (Σ\|error\| / Σ actual), bias and RMSE secondary; scored at store-day, entity-day and total-day | WAPE weights big stores and days as the business does; entity-day is the level the business plans on |
| Headline = entity-day WAPE per band on the forecast dates from 2025-04-30, total-day next to it; the all-dates WAPE kept as backup (2026-11-19) | Early dates train on less history and are pessimistic for production; the rule was fixed before the ML models' results so it is the same for every model |

## 2. Cleaning: label, never drop (F1)

`visits_raw` stays as exported; `visits` is the target, null where a rule fires; `state` / `state_reason` say why. No statistical anomaly detection: every rule is a reason a person can check.

| Rule family | Rule | Why |
|---|---|---|
| 1. Impossibility | visits < transactions; zero visits with transactions; the same non-zero count on 3+ days | Cannot be true |
| 2. In/out divergence | \|in − out\| / in > 10%, no floor | The reporting criterion; a store with a faulty outgoing sensor is exempt by name |
| 3. Implausible level | visits < 0.20 × median of the previous 8 clean same-weekday days. No sales → `no_sales` (closed); normal conversion → `low_demand` (kept: real demand); otherwise `low_level` / `low_run` | Separates a broken counter from a quiet day; past-only, and only clean days enter the reference, so an outage cannot drag it down |
| Staff floor (2026-10-23) | ≤ 20 ingoing visits is never a target | Early 2023 and Sunday-light stores have no reference level; 23 target days had ≤ 20 visits, 17 on Sundays |
| Closures | From the master's Closing date and status only (`StoreEvents`), never opening hours. The Closing date is the last trading day | Many stores have blank opening hours yet trade; reading a blank as closed removed open stores |
| Closed days | Never zero-filled; holidays without a row are `holiday_closed` | A zero would teach the model that the store sells nothing |
| Excluded stores | An explicit list, one reason each; history kept, not forecast | Only demonstrably broken sensors (both sensors undercounting, counters dark for months, a counter reading ~70 a day while sales are normal, a −46% like-for-like on clean days) |
| History start (2026-10-27) | An explicit list: a gap > 90 days followed by ≥ 2 years of data; earlier days `before_history_start` | A few weeks of data stranded before a long gap distort a store's profile |
| Disruptions (2026-11-20) | Days of outside events marked `use_in_model = Y` are `disruption` (not a target), measured on the store's own traffic against stores or markets not hit | Strikes, storms and floods would otherwise enter next year's lag. Not learned as a feature: predicting each event from the others of its cause made the error on event days 6% worse; only general strikes (−14%) and floods (−9%) helped, too few to learn |
| Closing-down week (2026-11-25) | A store's last 7 days before it closes for good are `closing_down` | Closing-down sales run +23% against the market (median of 8 closures) |
| Refurbishments | A label (`refurb`), not a feature | The master keeps only the latest renovation, so a feature would be incomplete |
| `closes_sundays` | Traded on < 10% of its last 52 weeks' Sundays, as of each day (2026-12-16) | Follows a store that changes its habit, and never looks ahead |

Result in production: 6.4% of store-days with a count are not targets, 59% of them from excluded stores; about 2.6% leaving those aside.

## 3. Features (F2-F6)

| Decision | Evidence |
|---|---|
| Moving feasts by **event distance**, not calendar position: `days_to_easter` (±28), `days_to_christmas` (−35..+7), `days_to_black_friday` (±7) | Seasonal-naive WAPE 0.26 within 10 days of Easter vs 0.15 elsewhere: Easter is the biggest failure mode |
| **Aligned dates** for every lag: within ±28 days of Easter, last year's day at the same distance from Easter; otherwise date − 364 (same weekday) | Easter moves by up to five weeks |
| **Christmas alignment** (2026-10-27): on 23-31 Dec, "last year" is the same calendar date | Seasonal-naive on those days: Near 0.19 → 0.15, Mid 0.25 → 0.17, Far 0.32 → 0.17 |
| **Last year's calendar** `cal_1y_*` / `cal_2y_*` (2026-10-30) | 170 of 360 public-holiday country-days have a lag day that was not a holiday; Ridge, Far, days around holidays: +24% bias without it |
| **Smoothed lag** `lag_*_smooth` (median of 5 same weekdays), as an input, never the starting value | As Ridge's Mid anchor it won on 3 design dates and lost on all 23 (0.1487 vs 0.1466): the median removes last year's holiday |
| Seasonal profiles: store weekday index over 52 weeks; store week-of-year index **pooled toward the country**, (n·store + K·country) / (n + K), **K = 26** | Store identity 51% of variance, store × weekday +11.7 pp, country × week +9.8 pp; K = 26 was best of 0-104 and country-only |
| Profiles in three versions, one per band, each from a window ending before the band starts | So a profile is always known when the forecast is made |
| Recent level and trend `as_of_*` taken on the **forecast date** | Short lags die within ~4 weeks (corr 0.44 at 1 day, 0.12 at 28 days); taken on the forecast date they are valid at every horizon |
| Promotions as active / tier / offer, plus the promotion status of the lag days | +6.2% traffic on promotion days (tier 1 +10.9%, tier 2 +2.7%); the model must know when last year's number was inflated |
| Dropped: weather, macro, paid media, campaign slot, opening hours, gSQM, refurbishment as a feature | Weather under 0.2% of variance; macro corr −0.004; no future values; campaign slots recur at the same time every year (week-of-year carries them) |

## 4. The canonical table

History rows plus forecast rows to 2028-12-31 for open, non-excluded stores. Future days left out: Sundays of `closes_sundays` stores; holidays on which a store was closed in every past year (≥ 2 years seen); and in ES and DK, ordinary Sundays the store did not trade on the matching Sunday a year back (2026-11-25): on the last 52 Sundays this caught 298 of 303 closed Sundays in one market and 42 of 67 in the other; not used where closed Sundays change from year to year.

## 5. Backtest design

| Decision | Why |
|---|---|
| Expanding-window, rolling origin: forecast dates = month-ends from 2024-11-30 to the last before the data end | Nov 2024 is the first month-end with a year of lags and Mid profiles in training |
| **Bands by lag availability**: Near 1-28, Mid 29-364, Far 365-548 days | What a model can know changes at 28 and 364 days; one feature set, lag columns gated by band, direct multi-horizon |
| Every model covers every target row: where it cannot forecast, seasonal-naive fills in and the share is reported (`pct_naive`) | Models are compared on the same rows |
| Origins at the data end, no reporting lag beyond a day | Production forecasts from the last data day |
| ML on log(visits), back-transformed with a bias factor learned on training rows only | Multiplicative structure; the factor was later switched off for m4/m5 (it cannot know the year's direction) |
| Tuning never sees the reported dates: validation on Sep-Nov 2024 and Jul-Sep 2025 | No leakage from model selection |

## 6. Models

| Model | Design | Key choices (evidence) |
|---|---|---|
| **m0** seasonal-naive | Same weekday last year (aligned), 7 days earlier, two years back, each only where its age allows the horizon; without a lag, the recent level moved like the country moved a year earlier | Moving the level like the country took fallback days from WAPE 0.31-0.44 to 0.18-0.21 |
| **m1** MSTL+ETS | Per store on log(visits): one 364-day season (it carries the weekdays) + damped AutoETS; 365-day gate | A separate weekly season drifted and lost to m0 in every band; Easter alignment made it worse (the shape averages years) |
| **m2** ARIMA-Fourier | Per store, two steps: a regression on calendar inputs (10 yearly waves, weekday × 2 waves, December weekdays, Easter days, Christmas days, holidays as Sundays with their own effect, events, promotions) on target days, then AutoARIMA (d = 1) on the rest; gates: 2 years and ≥ 7 target days in every calendar month | Holiday-as-Sunday took Mid holidays 0.40 → 0.17; without the month gate a store never seen in Aug-Oct forecast 10⁶¹ there; two-step beat joint estimation in every band and is ~7× faster |
| **m3** Ridge | Global, one per band, learning from past forecasts replayed at every month-end; starts from last year's value (the anchor) and learns only the correction; country / location × calendar interactions | Mixing rows with and without the anchor counted Christmas twice (+20-31% in Oct-Dec); its correction is shared by a country's stores, so it fixes what they have in common, not a store's own season |
| **m4** LightGBM | Global, one per band, same training rows; no anchor in Near/Mid, two years back in Far; 15 leaves, ≥ 800 rows per leaf; trees by early stopping on the last 91 days | Grid of 18 shapes per band on two validation sets; ratio input `lag_2y_vs_smooth` for Far (0.0990 → 0.0957); bias factor off; F4 profiles out (they would act as a hidden clock). [Design log](LIGHTGBM.md) |
| **m5** XGBoost (main model since 2026-11-13) | m4's design; depth 8 in Near/Mid, leaf-wise 15 in Far; a soft brake on small leaves (min_child_weight 100, λ 100: a leaf of n rows keeps n/(n+100) of its correction) | Grid of 12 settings per band: Near −0.006 vs m4 on both validation sets, Mid and Far ties. [Design log](XGBOOST.md) |

### Production results (all 25 forecast dates; Far scorable on 13)

| Model | Store-day Near / Mid / Far | Entity-day Near / Mid / Far | Total-day Near / Mid / Far |
|---|---|---|---|
| m0 seasonal-naive | 0.152 / 0.148 / 0.198 | 0.091 / 0.086 / 0.121 | 0.069 / 0.065 / 0.096 |
| m1 MSTL+ETS | 0.150 / 0.151 / 0.193 | 0.095 / 0.090 / 0.122 | 0.076 / 0.071 / 0.095 |
| m2 ARIMA-Fourier | 0.141 / 0.142 / 0.184 | 0.083 / 0.082 / 0.112 | 0.064 / 0.063 / 0.088 |
| m3 Ridge | 0.140 / 0.144 / 0.187 | 0.086 / 0.087 / 0.108 | 0.066 / 0.065 / 0.081 |
| m4 LightGBM | 0.130 / 0.134 / 0.187 | 0.080 / 0.074 / 0.114 | 0.059 / 0.054 / 0.087 |
| m5 XGBoost | 0.123 / 0.132 / 0.187 | 0.074 / 0.072 / 0.113 | 0.054 / 0.050 / 0.085 |
| **Production** | **0.123 / 0.131 / 0.177** | **0.073 / 0.071 / 0.106** | **0.053 / 0.050 / 0.080** |

Bias of the production recipe: −1.1% Near, +0.1% Mid, +4.0% Far. On the headline dates (from 2025-04-30) production scored about 0.064 entity-day in Near and Mid and 0.075 in Far.

## 7. The production recipe (2026-11-19, Far 2026-11-25)

- **Near and Mid**: m5, except on public holidays and within ±7 days of Easter, where the 50/50 average of m5 and m2 is used (m2 is strongest there: Mid holidays 0.154 → 0.116 entity-day on m2's own store-days). Holidays on 23-31 Dec stay with m5, as all of Christmas.
- **Far**: m5, m2 and m3 a third each, every day. Headline entity-day 0.0748 vs 0.0801 for the m5/m2 average; never more than 0.002 worse on any forecast date, better on 9 of 12.
- Each member's gaps are filled by seasonal-naive before averaging; the backtest of the combination is built from the members' saved runs (`--from-runs`), identical to a refit.

## 8. Level correction after the model (2026-11-25, revised 2026-12-10/14/16)

Per market, at each forecast date: actual ÷ forecast on the model's own earlier forecasts of the last 91 days, made at most 91 days ahead. Applied **only where a store of the market closed in the last year**, **up-only**, capped at ±10% and **at most the closed stores' share** of the market's traffic, in every band.

| Revision | Evidence |
|---|---|
| Symmetric correction rejected | It made every band worse: recent errors do not carry into the next months |
| Up-only, half the gap, everywhere | About neutral (Near 0.0639 → 0.0640): a preference for optimism, not an accuracy gain |
| Only after a closure, the full gap (C3) | The stores left take visitors the model cannot know about (the market with closures: Mid 0.0887 → 0.0869); elsewhere the correction answered noise |
| One evidence rule in backtest and production (C3) | The backtest had counted forecasts made 4-10 months ahead that production never keeps |
| In Far too (C4) | Stopping at Far put a step in the business Excel (−12.9% year on year at the Mid → Far edge; −7.7% with Far) |
| Limited to the closed stores' share (2026-12-16) | One small closure (2% of a market's traffic) had switched on a 3.4% raise; with the limit, 2.2% |

Production reads the evidence from its own kept runs first (the forecasts the business actually received) and from the latest backtest only where no run covers a day.

## 9. Ranges, adjustments, Excel

- **80% ranges** (2026-11-25): the 10th and 90th percentiles of actual ÷ forecast in the backtest from 2025-04-30, pooled per level, grain (day, week, month) and band. Later forecast dates held 78-85% inside.
- **Announced disruptions** (2026-11-26): a judgement `adjust` % per event, applied after the model (`adjusted_visits` next to the forecast). `build_disruptions.py` suggests one only for general strikes, floods and heavy rain: replayed on 178 past events, a suggestion beat no adjustment only for these three causes.
- **The Excel**: daily, ISO weekly, monthly, quarter / period / full year, per store, market and total; forecast, range, last year, change and like-for-like (clean store-days in both years only, the measure of trend).

## 10. Operations (2026-12-07 onward)

| Decision | Why |
|---|---|
| Monthly refresh with one command (`run_monthly.py`) | Runnable by someone other than its author |
| Archive keeps the latest run of each of the 5 previous months | Enough for live WAPE and the level correction's 91-day evidence |
| Runs written as `.partial`, renamed when complete; archive as its own step (A2) | A crash or a failed forecast leaves nothing half-written and moves nothing |
| Code must be committed; `run.yaml` records commit, inputs and package versions (A1) | Every forecast can be traced to its code and data |
| `requirements-lock.txt` with the exact versions the forecast is proven on (A4) | Reproducible handover; upgrades are deliberate |
| Pre-checks for dark counters (B1) and level shifts against the country (B2) | A broken counter once ran for weeks at ~5% of its level before anyone noticed; a −46% store was found only by B2 |
| Output checks (E1): integrity and Excel = parquet stop; revisions, like-for-like and band edges warn | The numbers the business sees are the ones the model produced |
| Live monitoring with bias alerts against each run's own range | The backtest is the past; live is what the business received |

## 11. Tested and not kept

Separate weekly season in m1 · Easter alignment in m1 · smoothed value as Ridge's starting point · bias factor in m4/m5 · F4 profiles in the ML models · recency weighting of training rows · horizon interactions in Ridge · a market-level model · weather, macro, paid media, campaign slot · disruptions as a learned feature · a symmetric level correction · fading the correction over Mid's last weeks.

## 12. Known limitations

- `closes_sundays` in the backtest uses each day's own flag, but a store's future rows carry its last value; the backtest therefore sees a little of the future on about 1% of scored store-days (0.7% of visits). Production is unaffected.
- History starts in 2023, so Far (two years back) has little to learn from at early forecast dates; Far is scored on 13 dates only.
- Promotions not yet entered for the coming year bias the forecast low (a promotion day is about +6%); school breaks for future years are projected from each region's rule.
- The level correction rests on thin evidence (one market with a closure wave, few forecast dates); it was chosen because it follows the reason for the correction and needs no threshold.
