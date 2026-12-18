# LightGBM: the design log of m4

How m4 was built, written step by step as it was built: for each step, the concept, how it applies to the data, what was decided and the numbers behind it. **Numbers are production results** (the backtest on the production panel), not sample results; store ids in examples are the sample's equivalents. The decisions are summarised in `DECISIONS.md`; m5 has its own log, `XGBOOST.md`, compared with this one.

## Route

| Step | What | Status |
|---|---|---|
| 1 | How LightGBM works: trees, boosting, learning rate, leaves, objective; what trees can learn that Ridge (m3) could not | ✅ 2026-11-04 |
| 2 | The data: training rows, target, inputs and why, how LightGBM treats them (no scaling, empty values, categories) | ✅ 2026-11-10 |
| 3 | Tuning without cheating: the split that never sees the 23 reporting dates; the parameters that matter | ✅ 2026-11-10 |
| 4 | First minimal model: file, tests, one forecast date, what it learned (feature importance, SHAP), tree shape | ✅ 2026-11-10 |
| 5 | Design experiments, one question at a time | ✅ 2026-11-11 |
| 6 | Full backtest, SHAP analysis, notebook `m4_lightgbm.ipynb` | ✅ 2026-11-11 · **m4 closed** |

## Step 1. How LightGBM works (2026-11-04)

**A tree** sorts the training rows with yes/no questions on the inputs ("Easter window?", "country = IT?"). Each final group is a **leaf**; its prediction is the average of its rows. At each step the tree tries every input and cut point and keeps the one that lowers the error most.

**Boosting.** Start from the average of all rows. Tree 1 is fitted to what is left over, tree 2 to what tree 1 left, and so on for hundreds of trees. Forecast = start + sum of all trees. Each tree is weak; together they add detail one correction at a time.

**Example: what trees learn that Ridge (m3) could not.** Correction to last year's value, in log (0.40 is about +49%):

| Row | Day | Country | Actual | Ridge (base + Easter + Italy) |
|---|---|---|---|---|
| A | ordinary | IT | +0.02 | +0.085 |
| B | ordinary | GB | −0.02 | −0.085 |
| C | Easter Saturday | IT | +0.40 | +0.335 |
| D | Easter Saturday | GB | +0.10 | +0.165 |

Ridge only adds effects, so it cannot say "Easter matters more in Italy": it splits the difference, and part of the Easter effect spills onto ordinary Italian days. In Ridge the fix is a hand-written interaction column (m3 has 13, all at country or location-type level; store × holiday would need thousands). A tree with two questions ("Easter?", then "Italy?") gets all four rows exactly. This is the gap m3 left: it fixes what a country's stores share, not a store's own season or holidays (Mid special days 0.190 vs m2 0.166).

**The settings that matter** (tuned in step 3):

| Setting | What it does | Default | For us |
|---|---|---|---|
| `learning_rate` | Each tree adds only this share of what it found | 0.1 | Small steps: no single tree overreacts to one odd day; costs more trees |
| `n_estimators` | Number of trees | 100 | Set by early stopping: add trees while the holdout improves |
| `num_leaves` | Groups per tree | 31 | More = finer combinations and more risk of memorising noise |
| `min_child_samples` | Minimum rows per leaf | 20 | Each store has seen 1-2 Easters: a leaf "one store × Easter Saturday" cannot be built on 2 rows, so the tree falls back to a larger group (country × Easter). Partial pooling toward country, done by the tree |
| `objective` | Which error the trees reduce | squared error | Squared aims at the average, absolute at the median; WAPE is absolute. Chosen in step 3 or 5 |

**Why "Light".** Numeric inputs are cut into ≤ 255 bins (histograms), so it tests 255 cut points instead of every value: fast. Trees grow leaf-wise (always split the leaf with the largest gain): accurate but prone to overfitting, hence `num_leaves` and `min_child_samples`. Empty values and categories are handled natively (step 2).

**Limit: trees cannot extrapolate.** A leaf is an average of past rows, so a tree never predicts outside what it has seen, and it cannot multiply: "visits = level × shape" becomes a staircase (stores at 480, 500, 520 visits a day may share a leaf "≈ 500", ±4% before any season).

**How the settings are picked.** Not a search for the ideal value: results are usually flat over a wide range, and we take a sensible point in it. Defaults for most settings; a small grid (10-30 combinations) over the 3-4 in the table; the number of trees by early stopping. The combinations are scored on a split that never sees the 23 reporting dates (step 3), or the reported WAPE flatters us. Overfitting shows as a gap between training and holdout error, and finally in the backtest, which always scores days after the training data.

**Starting the forecast from last year (m3's anchor) is not a bound on the error.** If the trees learn nothing you get roughly m0, but a wrong correction can make it worse than m0 (m3 did on Mid holidays). It does not set a floor either: the correction is limited to sizes seen in training, and last year's day brings its own noise, which the trees can partly remove because they also see the smoothed lag and recent levels. The real floor is daily noise no model predicts (weather, local events).

**Decision (Juan, 2026-11-04): the goal is the best forecast, not comparability with m3.** What the forecast starts from is the first design question of step 5, with four candidates (same inputs and rows, only the target changes):

| | Target | Starts from | Trees learn | Rows without last year |
|---|---|---|---|---|
| A | log(visits ÷ last year's same day) | level, season, weekday, holidays from last year | how this year differs | go to m0 (m3: Near 12%, Mid 8%, Far 41%) |
| B | log(visits ÷ store's recent level) | level only (variants: which level) | the whole shape | forecast |
| A else B | A where last year exists, otherwise B | either | either; trees split on "last year missing?" (in Ridge that mixing double-counted Christmas, a straight-line problem) | forecast |
| C | log(visits), lags and level as inputs only | nothing | everything, the level as a staircase; trees decide how much to trust last year | forecast |

Expectation, not a result: B beats A in Far and for young stores; C loses to B because trees cannot multiply, but it is the approach of the M5 winners and cheap to test. Each is scored at store × day (the training grain) and at sums (entity × day, total × day, possibly week or month): store errors in random directions cancel when summed, a shared bias does not, so the best store-day model is not always the best at entity level. The scorecard (which levels count, which breaks a tie) and the test dates are fixed before the results. Open: the levels the business plans on (Juan).

## Step 2. The data (2026-11-10)

Numbers: training set at forecast date 2025-09-30 (`experiments/m4_step2_profile.py`, `m4_step2a_rows.py`, `m4_step2a_it.py`).

### 2a. Training rows: past forecasts, replayed

At forecast time the model never sees the day's visits, only what was known on the forecast date. So it learns from rows built the same way: at every past month-end (an **origin**) the code (`design_matrix.training_frame`, shared with m3) rebuilds the forecast that origin would have made, with the same gaps where data was not yet known, and attaches what really happened. Every store is in it; one model per band learns from all of them (a **global** model). The backtest repeats this at each of the 23 forecast dates and scores all stores together (WAPE per band, store-day, entity-day and total-day: notebook 02 section 2).

At 2025-09-30: 119,137 real target store-days become **1,442,321 rows** (Near 106k, Mid 992k, Far 344k) from 32 origins. Non-target days (10,616) have no label and are left out. Example, IT011001 (Italian store, data since Jan 2023): 1,002 real days, 12,846 rows; Easter Saturday 2025 (actual 2,319) appears from 18 origins:

| Origin | h | Band | Last year (Easter Sat 2024) | Two years | Level 28 days | Level 364 days |
|---|---|---|---|---|---|---|
| 2025-03-31 | 19 | near | 2,540 | 2,636 | 1,972 | 2,094 |
| 2024-12-31 | 109 | mid | 2,540 | 2,636 | 3,091 | 2,103 |
| 2024-08-31 | 231 | mid | 2,540 | 2,636 | 1,589 | 2,128 |
| 2024-03-31 | 384 | far | 2,540 | 2,636 | 2,122 | 2,160 |
| 2024-02-29 | 415 | far | empty | 2,636 | 2,142 | 2,148 |

- **Gating:** from 2024-02-29, Easter Saturday 2024 (30 March) was still in the future, so it is empty. The model never sees what it could not have known.
- **The 28-day level swings with the origin's season** (3,091 in December, 1,589 in August); the 364-day level stays at about 2,100. A level to divide by (candidate B) must be the 364-day one.
- **Copies per real day within a band model:** Near 1, Mid up to 12, Far up to 7. So rows are not information (Mid: 992k rows, ~90k days); validation must split by **date**, or copies of a day sit on both sides; and `min_child_samples` counts copies (20 Mid rows can be 2 days).
- **Older origins weigh more:** origin 2024-01-31 adds 60k rows, 2025-05-31 only 17k (its targets stop at the forecast date).

**Decision (Juan, 2026-11-10):** month-end origins as they are. Production runs **every 2-3 months**, so the forecast in use is h = 1 to about 90: weekly Near origins are not needed, and early Mid gets its own look in the scorecard. Recency weighting is a step 5 test.

### 2b. Target

The four candidates of step 1 on the same rows (A, B, A else B, C). At 2025-09-30:

| Band | A vs last year: rows with a value / spread | B vs level: rows / spread | C plain: spread |
|---|---|---|---|
| Near | 58% / 0.22 | 95% / 0.37 | 0.59 |
| Mid | 75% / 0.23 | 95% / 0.37 | 0.60 |
| Far | 48% / 0.24 | 93% / 0.37 | 0.59 |

Spread = standard deviation in log. Smaller means the starting point already explains more, so less is left for the trees. A explains most but loses every row without last year (2023 and early 2024 targets).

**Decision (Juan, 2026-11-10):** all four are tested in step 5 to find the best forecast. The target is a config switch; the first model (step 4) runs **A** as a check on the code (if it does not beat m3 on that date, something is wrong). A's anchor is the raw day (m3: the smoothed value lost as anchor on holidays); raw and smoothed both stay as inputs.

### 2c. Inputs and how LightGBM treats them

| | Ridge (m3) needed | LightGBM |
|---|---|---|
| Scale | standardise, logs | nothing: a split only asks "above or below 300?" |
| Empty values | 0 plus a missing-flag column | native: at each split the empty rows go left or right, whichever is better (`lag_1y` is empty in 26-43% of Near/Mid rows) |
| Categories | one-hot (154 store columns) | native: categories sorted by their average target, cut once ("these 30 stores vs the rest" is one question) |
| Interactions | 13 written by hand | none: the trees find them |
| Event distance | one column per day | a number ("−3 to +1 days from Easter" is one split) |

Trees cannot divide, so a ratio such as last year ÷ store level cannot be built from the two columns.

**Decision (Juan, 2026-11-10): the first model uses 63 of the 65 inputs**: last year and two years (raw, alt, smoothed, promotion flags), recent level and trend, this year's calendar, last year's calendar, promotions, store facts (store as a category), `h`. Left out: the F4 profiles (`weekday_index`, `week_index`), which exist only from 2025, so "profile empty" would act as a hidden clock ("before 2025"). No year column exists. Watch `days_since_opening`: it only grows, so for old stores it partly measures time; high importance would be a warning sign.

**Step 5 tests, in groups** (not 63 single tests: each extra test on the same dates flatters the winner): (1) smoothed lags out, (2) last year's calendar out, (3) F4 profiles in, (4) ratio inputs added (last year ÷ 5-week median, last year ÷ store level), (5) store id out.

**What the model learned** is shown with feature importance (step 4) and a **SHAP analysis** (Juan, 2026-11-10: steps 4 and 6): for every forecast, how much each input pushed it up or down, which add up to the forecast. LightGBM computes it itself (`pred_contrib=True`).

## Step 3. Tuning without cheating (2026-11-10)

**The problem.** Settings, the number of trees and (step 5) the designs are all chosen by looking at errors on some days. If those are the days we report on, the reported WAPE flatters us. Every day the backtest scores is after **2024-11-30** (the first forecast date), so a choice scored only on days up to then never touches a reported day.

**Early stopping** sets the number of trees: hold out the last part of the past, add trees one by one and watch the holdout WAPE (e.g. 100 trees 0.160, 400 0.148, 600 0.147, 800 0.148: keep 600, then refit on all rows with 600). One fit, and the built-in brake on overfitting.

**How the settings are picked: once, on a clean window, then frozen** (option 3 of 3; Juan, 2026-11-10):

| Option | How | Weakness |
|---|---|---|
| 1. Per forecast date (m3) | grid on the last 91 days before each of the 23 dates | grid × 23 × 3 fits; each date tunes on one season |
| 2. Once, frozen | grid at 2024-11-30 on its last 91 days (Sep-Nov 2024, never reported) | tuned on the thinnest data (training to Aug 2024) |
| **3. Hybrid (chosen)** | settings as in 2; **number of trees by early stopping at every forecast date** on its own last 91 days | settings as in 2, but the number of trees grows with the data |

Results are usually flat over a wide range of settings, so one clean tuning is enough; when in doubt, the more cautious setting (fewer leaves, more rows per leaf).

**Overfitting check, in every fit:** WAPE on the training rows, on the holdout and (backtest) on the real test, side by side. Warning signs: training keeps falling while holdout rises; the gap grows with more complex trees; the backtest is clearly worse than the holdout promised. On a tie, the setting with the smaller gap wins.

**Three new settings.** `feature_fraction` 0.8: each tree sees a random 80% of the inputs, so not every tree leans on `lag_1y`. `bagging_fraction` 0.8: the same for rows. **Objective**: what the trees aim at. A leaf with corrections −0.05, −0.02, 0.00, +0.03 and +0.60 (a sensor glitch): squared error puts it at the mean (+0.11), absolute error at the median (0.00).

**Objective (training) vs metric (grading).** The objective decides which numbers the forecast holds: one per model. Metrics grade a forecast afterwards, as many as we like, at every level. Example: a store has 100 visits on 8 of 10 days and 150 on 2 (total 1,100). Forecast 100 (median, absolute error): store-day WAPE 9.1%, total 9% too low. Forecast 110 (mean, squared error): WAPE 14.5%, total exact. Over 30 such stores the country sum based on 100 is ~9% low every day; based on 110 the errors cancel (WAPE ~3%). **Median wins per store, mean wins per country.** The bias factor (scale so training totals match, as m3) narrows the gap; both objectives get it, since working in log also runs low.

**Hierarchy.** A second model on entity totals could give the best entity numbers, but stores would not add up to their entity (H1), or, reconciled so they do (H2), the stores lose the median gain: **a forecast that adds up cannot be median per store and mean per entity at once.** Reconciling moves the trade-off; it does not remove it.

**Decision (Juan, 2026-11-10): one store-level model, summed bottom-up.** The business plans at **entity level** but needs store forecasts for deep dives, so the most granular model fits. Hierarchical options are noted for after m4's errors are known.

**Grid** (at 2024-11-30, per band; 3 × 3 × 2 = 18 combinations, 54 fits):

| Setting | Values | Why |
|---|---|---|
| `num_leaves` | 15, 31, 63 | simple to detailed trees; 31 is the default |
| `min_child_samples` | 50, 200, 800 | counts copies (Mid up to 12 per day): ~5 to ~70 days; the brake on "one store × one Easter" leaves |
| `objective` | squared error, absolute error | median vs mean, each with the bias factor |
| fixed | `learning_rate` 0.05, `feature_fraction` 0.8, `bagging_fraction` 0.8, up to 5,000 trees, early stopping after 100 without improvement | standard values; tuning them rarely changes much and adds tests |

Each fit reports holdout WAPE (store-day and entity-day), bias, the gap to training WAPE, and for Mid the early part (days 29-90, the forecast in use between production runs). **Picking rule:** lowest holdout **entity-day** WAPE per band (the planning level); store-day reported alongside and must not be clearly worse; on a tie (within ~0.002) the simpler or more cautious setting, and a clearly larger overfitting gap counts against.

## Step 4. The first model (2026-11-10)

**Words.** *Training set*: rows the trees learn from. *Validation set*: the last 91 days before a forecast date, hidden while learning, used to choose (the code calls it `holdout`). *Test set*: the days after a forecast date, never used to choose; the backtest reports on them. *Production*: the real future, scored later as live WAPE (open item s).

### 4a. The model file

`modelling/m4_lightgbm.py`, class `LightGBMGlobal`, same interface as m0-m3 (`fit`, `predict`, `save`, `load`), config block `lightgbm` in `config/models.yaml`, 7 tests in `tests/test_m4_lightgbm.py` (learns a correction, trees by early stopping, same fit twice gives the same forecast, a store never seen still gets a forecast, fallback to m0 without last year or without a recent level, non-target days teach nothing).

**Two fits per band at every forecast date**, two separate calls to `lgb.train`, the first feeding the second through the variable `trees`. Example: Near at forecast date 2025-09-30.

```text
targets ... 2025-07-01 | 2025-07-02 ... 2025-09-30 | 2025-10-01 ... 2026-10-18
   training set        |   validation set (91 d)   |   test set (backtest only)
```

```python
early = (rows["date"] <= cutoff)                        # cutoff = 2025-07-01: True for training, False for validation
probe = lgb.train(params, train, num_boost_round=5000,  # fit 1: training set only, one tree at a time;
                  valid_sets=[valid], feval=holdout_wape,   # after each tree, WAPE on the validation set;
                  callbacks=[lgb.early_stopping(100)])      # stops 100 trees after the best one
trees = probe.best_iteration                            # -> 244 (the best validation WAPE)
model = lgb.train(params, lgb.Dataset(X, y),            # fit 2: training + validation together,
                  num_boost_round=trees)                #        exactly 244 trees, no stopping
factor = actual.sum() / fitted.sum()                    # bias factor on all training rows -> 1.011
```

`predict`: forecast = last year's value × exp(sum of the trees) × bias factor. Rows without last year, or without any recent level, return empty and the backtest fills them with m0.

### 4b. One forecast date: 2025-09-30

| Band | Rows | Trees | WAPE training / validation |
|---|---|---|---|
| Near | 61,982 | 244 | 0.097 / 0.113 |
| Mid | 743,141 | 277 | 0.095 / 0.114 |
| Far | 166,596 | 87 | 0.114 / 0.125 |

Test set (days after 2025-09-30 up to 2026-10-18, 52,970 store-days that m0-m4 all score):

| Band | m4 store-day / entity-day / bias | m3 store-day / entity-day |
|---|---|---|
| Near | **0.101** / **0.045** / +1.3% | 0.108 / 0.054 |
| Mid | **0.135** / 0.083 / +1.3% | 0.136 / **0.079** |

The code check passed (m4 beats m3 at store-day in both bands with default settings). Early Mid (h 29-90) is worse, bias +3.1%: see 4c. Far has too few test days at one forecast date to judge.

### 4c. What it learned: gain vs SHAP

- **Gain** (how much each input lowered the training error, summed over its splits) favours inputs with many values: `store` gets 19-32% of the gain.
- **SHAP** (`pred_contrib=True`): for every forecast, each input's push up or down, which add up exactly to the model's output plus a base value (−3.1%). `store` pushes only 4-7%. SHAP is what we read; gain is shown next to it as a warning of what the trees *split on*, not what *moves the forecast*.
- `lag_1y` and `lag_1y_smooth` push in opposite directions: the trees build their own "raw vs normal last year" ratio (they cannot divide, so a ratio input is a step 5 test).
- The recent level and trend matter in Near and almost nothing in Mid. The likely cause of the Mid bias: `as_of_yoy_364d` (the store's trend) is empty in 71% of Mid training rows, so the trees cannot learn "this year runs lower" there. A trend input that exists in more rows is the first step 5 test.
- `days_since_opening` ranks 35th / 33rd / 12th (Near / Mid / Far): not a hidden clock in Near/Mid; watched in Far.

### 4d. The tree shape

Grid of step 3 (18 shapes per band), run on two validation sets. Entity-day WAPE, ours = 15 leaves / 800 rows per leaf / squared error:

| Validation set | Band | Best shape | Ours | Difference | Rule (≤ 0.002 = tie) |
|---|---|---|---|---|---|
| Sep-Nov 2024 (forecast date 2024-11-30) | Near | ours, 0.0668 | 0.0668 | 0 | best |
| | Mid | 63 / 800 / absolute, 0.0868 | 0.0884 | 0.0016 | tie |
| Jul-Sep 2025 (forecast date 2025-09-30) | Near | 63 / 200 / squared, 0.0643 | 0.0659 | 0.0016 | tie |
| | Mid | ours, 0.0676 | 0.0676 | 0 | best |
| | Far | 63 / 800 / squared, 0.0687 | 0.0701 | 0.0014 | tie |

The 2024 set never touches a reported day but trains on the thinnest data (no Far rows); the 2025 set has two years of data and gives Far its first validation result, but overlaps the test days of earlier forecast dates (a slight optimism, accepted because the shape is not chosen on it alone).

**Overfitting, seen directly** (Mid, Jul-Sep 2025):

| Shape | WAPE training | WAPE validation | Gap | Rank of 18 |
|---|---|---|---|---|
| 15 / 800 / squared (ours) | 0.110 | 0.115 | **0.005** | 1st |
| 63 / 50 / absolute | **0.080** | 0.116 | 0.036 | 16th |

The detailed shape learns the training rows far better and forecasts no better. Ours has the smallest gap of the leaders in both years.

**Squared vs absolute error:** squared wins at entity level in every band and both years, as step 3 expected (the mean adds up, the median does not). Absolute also needs up to 1,465 trees and runs slower.

**Bias factor** (entity-day WAPE without → with):

| Window | Near | Mid | Far |
|---|---|---|---|
| Validation Sep-Nov 2024 | 0.0668 → 0.0671 (hurts) | 0.0884 → 0.0843 (helps) | |
| Validation Jul-Sep 2025 | 0.0659 → 0.0649 (helps) | 0.0676 → 0.0670 (helps) | 0.0701 → 0.0647 (helps) |
| Test from 2025-09-30 | | hurts | |

It helps when the year runs below last year and hurts when it runs above: it is a constant (~+1.1%) that cannot know the year's direction. Kept, switchable, tested over all forecast dates in step 5 (Juan is hesitant: one forecast date proves nothing).

Every shape forecasts Jul-Sep 2025 too low (ours: Near −1.3%, Mid −1.6%, Far −4.9%): no setting fixes it, so it is an input problem (the trend, 4c), not a settings problem.

**Decision (Juan, 2026-11-10): 15 leaves, 800 rows per leaf, squared error, for all three bands**, frozen for every forecast date (`config/models.yaml`). The number of trees is still chosen at every forecast date by early stopping. Scripts: `experiments/m4_step4_fit_one.py`, `m4_step4_score_one.py`, `m4_step4_explain.py`, `m4_step4_grid.py` (results `_m4_grid_<date>.csv`).

## Step 5. Design tests (from 2026-11-10)

**The bench** (Juan, 2026-11-10). Designs are chosen on validation sets too, never on the test set. Four forecast dates whose validation sets join into one year:

```text
forecast date   2024-12-31     2025-03-31     2025-06-30     2025-09-30
validation set  Oct-Dec 2024 | Jan-Mar 2025 | Apr-Jun 2025 | Jul-Sep 2025
                Black Friday,  winter          Easter        summer
                Christmas                      (20 Apr)
```

Per design, date and band: fit 1 only (learn on the training set, early stopping on the validation set), predictions on the validation set at the best number of trees. Pooled over the four sets: **entity-day WAPE decides; a change must win by more than 0.002**, otherwise the simpler model stays; store-day, bias and early Mid alongside. The later validation days are test days of earlier forecast dates, so the backtest at those dates is slightly optimistic: accepted, the validation phase only. Far has validation days only from 2025 (two sets). Script: `experiments/m4_step5_bench.py <test>`.

**Rule (Juan, 2026-11-10): empirical results decide**, also against a design we expected to win.

### Test 1. Trend: no change

Hypothesis from step 4: the store trend (`as_of_yoy_*`) is empty in many Mid rows, so the trees cannot learn "this year runs lower". Variant 1a adds a **country trend** (median of the country's store trends on the forecast date, ≥ 3 stores) as three new inputs, next to the store's own (not filling it in: "store trend unknown" stays visible).

Entity-day WAPE, pooled (scored on the days A forecasts itself):

| Band | Today | + country trend | Verdict |
|---|---|---|---|
| Near | 0.0854 | 0.0845 | tie (−0.0009) |
| Mid | 0.0847 | 0.0849 | tie |
| Far | 0.0851 | 0.0873 | worse |

**Why: a trend fades with the horizon.** Slope of the correction (this year ÷ last year on the target day) on the store's 91-day trend on the forecast date, training rows at 2025-09-30 from 2024 forecast dates (1 = the trend carries on in full, 0 = it says nothing):

| Days ahead | 1-28 | 29-90 | 91-180 | 181-270 | 271-364 |
|---|---|---|---|---|---|
| Slope | 0.34 | 0.28 | 0.19 | 0.10 | 0.05 |

A store 10% below last year today is ~3% below next month and ~0% in a year. Most Mid rows are 91-364 days ahead, so the trees rightly ignore the trend there (SHAP push: Mid ~0.2%, Near ~2%); a country average of the same signal cannot do better. `experiments/m4_step5_trend_persist.py`.

**The step 4 "Mid bias" was one period.** Bias per validation set swings ±3% (Mid: −0.1%, −3.5%, +3.1%, −1.6%) and nearly cancels over the year (Near −0.4%, Mid −0.5%, Far −2.1%): year-level moves nothing known on the forecast date can foresee.

**Decision (Juan, 2026-11-10): no trend change, 63 inputs stay.** 1b (learn only from rows that could know a trend) dropped: it would chase a signal that is not there at Mid horizons. Far running low over the year is for the bias factor test.

### Test 2. Starting point: C in Near and Mid, A in Far

The four candidates of step 1, same inputs and rows. Scored on the same days for all: every validation day of a store with a recent level; where a design does not forecast (A without last year), m0 fills in, as in production (m0 fitted at each row's own origin). Entity-day WAPE, pooled:

| Band | A last year | B level | A else B | C none |
|---|---|---|---|---|
| Near | 0.0936 | 0.0971 | 0.0913 | **0.0882** |
| Mid | 0.0891 | 0.0977 | 0.0939 | **0.0861** |
| Far, all days | 0.1741 | 0.1584 | **0.1439** | 0.1512 |
| Far, days with two years back | **0.0990** | 0.1188 | 0.1026 | 0.1099 |

**Near and Mid: C wins, and not only on the extra rows.** On A's own days C still wins (Near 0.0801 vs 0.0854, Mid 0.0829 vs 0.0870), in 3 of 4 validation sets, and at store-day (Near 0.146 vs 0.149, Mid 0.140 vs 0.146). The quarter A wins is Mid Oct-Dec (0.0863 vs 0.0909): last year's same day carries Black Friday and Christmas straight in. Watched in the backtest.

**Why C wins against the expectation of step 1.** A starts from last year's single day, noise included (a rainy day last year), and the trees must undo it (step 4: `lag_1y` and `lag_1y_smooth` pushed in opposite directions). C gets last year as one input among raw, smoothed, two years back and the recent levels, and the trees decide per row how much to trust each. The staircase (trees cannot multiply) gets fine with many small trees: C uses 1,000-2,000 trees instead of 200-500, ~3× the fitting time. B is worst: dividing by the 364-day level helps less than letting the trees use the level freely.

**A else B is not a fair result:** mixing two kinds of target broke the fit (1 tree at 2024-12-31 Near and Mid, 12-15 trees in Far twice), as mixing did in m3. Not repaired: C already uses last year where it exists and the level otherwise, by itself.

**Far: A, judged on the days with two years back.** The days without it exist in validation only because the data starts in 2023 (at 2024-12-31 no Far validation day had `lag_2y`, and m0's plain level scored 0.31). Production Far targets are in 2027-28, where nearly every store has two years back. There A wins by 0.011.

**Decision (Juan, 2026-11-10): Near and Mid C (no starting point, the trees learn log(visits)), Far A (two years back, the trees learn the correction).** Config: an empty anchor list means no starting point (`anchor: {near: [], mid: [], far: [lag_2y, lag_2y_alt]}`). Training rows are now the rows `predict` forecasts: a starting point and a recent level on the origin (the bench's rule). In Near and Mid, SHAP pushes now explain the whole forecast, not a correction. Test added (8 m4 tests, 143 in total).

### Test 3. Store id: kept

| Band | With store id | Store id out |
|---|---|---|
| Near | **0.0882** | 0.0931 |
| Mid | **0.0861** | 0.0917 |
| Far (days with two years back) | **0.0990** | 0.1020 |

Without it, worse in every band, in Mid in all four validation sets, at store-day too (Mid 0.140 → 0.147). Gain (19-32%) overstates `store` against SHAP (4-7%), but a 4-7% push is each store's own pattern: the project's core question, store-specific seasonality partially pooled, answered by the trees (the id where the data supports it, `min_child_samples` 800 sends thin patterns back to larger groups). Without the id the trees rebuild it from latitude and longitude in many more trees (Mid up to 2,504 instead of 1,359): identity is not removed, only made clumsier to learn. The run with the id reproduces test 2's C exactly (bench stable).

**Decision (Juan, 2026-11-10): store id stays.** No change.

### Test 4. Ratio inputs: one, for Far

Trees cannot divide, so a ratio of two inputs is only approximated with many splits. Four candidates, first as a group, then narrowed (entity-day WAPE, pooled; Far on days with two years back):

| Band | Today | + 4 ratios | + 2 two-year ratios | **+ `lag_2y_vs_smooth`** |
|---|---|---|---|---|
| Near | **0.0882** | 0.0898 | 0.0883 | 0.0887 (tie) |
| Mid | **0.0861** | 0.0875 | 0.0863 | 0.0866 (tie) |
| Far | 0.0990 | 0.0965 | 0.0960 | **0.0957** |

The four: last year ÷ its 5-week median ("was last year's day special?"), last year ÷ the store's 364-day level, and the same two for two years back. With C (Near/Mid) the trees already weigh raw against smoothed last year, so the ratios add noise. Far starts from the raw day two years back (A) and must know whether that day was special: `lag_2y_vs_smooth` ranks **2nd of all inputs in Far**, better in both Far validation sets (Apr-Jun 0.1171 → 0.1145, Jul-Sep 0.0748 → 0.0697), store-day 0.155 → 0.151, bias ~0. Before 2025 the two-year ratios are empty (no 2022 data), so the first two validation sets are identical by construction.

**Decision (Juan, 2026-11-10): add `lag_2y_vs_smooth`**, one input for all bands (one feature set). Computed in the model, not in the data: config `ratio_inputs: {lag_2y_vs_smooth: [lag_2y, lag_2y_smooth]}`, `inputs()` divides, empty where either side is (keeps both columns' horizon gate). Test added (144 in total). Inputs: 64.

### Test 5. Bias factor: off

One fit, every forecast scored without and with the factor (actual ÷ fitted on the training rows, 1.011-1.021). Entity-day WAPE, pooled:

| Band | Without | With | Bias without → with |
|---|---|---|---|
| Near | **0.0887** | 0.0914 | 0.0% → +1.6% |
| Mid | **0.0866** | 0.0885 | −0.5% → +0.8% |
| Far (days with two years back) | 0.0957 | 0.0951 | +0.1% → +1.2% |

Per quarter it helps only where the quarter ran low (Mid Jul-Sep 2025, bias −3.7%: 0.0690 → 0.0664) and hurts where it ran high (Mid Apr-Jun, +3.3%: 0.0956 → 0.1032): a constant cannot know the year's direction (as in step 4).

**Why it existed, and the caveat.** A model on log(visits) runs low when turned back into visits (exp of an average log is below the average): on the training rows by 1-2%, the factor. On the validation year that shortfall disappears because the year ran flat to falling. Without the factor the model is unbiased over this year; if traffic grows it could run ~1% low. The full backtest (step 6, test days into 2026) reports bias per forecast date, and live WAPE in production is the final check.

**Decision (Juan, 2026-11-10): no bias factor** (worse in Near, a tie just under the rule in Mid and in Far: the simpler wins). Config `bias_factor: false`; the factor is still computed and stored as a diagnostic (`factor_seen`: how low the model runs on its own training rows). Test added (145 in total).

### Test 6. F4 profiles: kept out

The store's weekday and week-of-year shapes (`weekday_index`, `week_index`, band version). Correction to step 2c: they are not "only from 2025" but grow with the origin year (Mid week shape: 1% of rows from 2023 origins, 53% from 2024, 77% from 2025), so "empty" mostly means "an early origin": the hidden-clock risk stands.

| Band | Today | + F4 profiles |
|---|---|---|
| Near | **0.0887** | 0.0935 |
| Mid | 0.0866 | 0.0861 (tie) |
| Far (days with two years back) | 0.0957 | 0.0954 (tie) |

Near shows the signature: `weekday_index` ranks 3rd-6th of 66 inputs (SHAP push ~7%) while WAPE gets worse, most in Oct-Dec 2024 (0.0871 → 0.1030), where the profile is emptiest. A large push with a worse forecast = the trees read something other than the shape. The shape itself is already learned from store id, weekday, ISO week and last year's days.

**Decision (Juan, 2026-11-10): F4 profiles stay out.** No change.

### Test 7. Inputs out: none

Two groups that both answer "was last year's day special?": 7a smoothed lags (`lag_1y_smooth`, `lag_2y_smooth`), 7b last year's calendar (16 `cal_1y_*`/`cal_2y_*` columns), and 7c both. Pooled entity-day WAPE:

| Band | Today | 7a | 7b | 7c |
|---|---|---|---|---|
| Near | 0.0887 | 0.0892 | 0.0892 | 0.0902 |
| Mid | 0.0866 | 0.0865 | **0.0846** | 0.0858 |
| Far (days with two years back) | 0.0957 | 0.0963 | 0.0963 | 0.0956 |

**By type of day** (entity-day; ⚠ clear loss):

| Band | Type of day | Today | 7a | 7b | 7c |
|---|---|---|---|---|---|
| Mid | 23-31 Dec | 0.181 | 0.170 | 0.192 ⚠ | 0.190 ⚠ |
| Mid | Public holiday | 0.210 | 0.198 | 0.202 | 0.194 |
| Mid | Black Friday ±3 | 0.088 | 0.091 | 0.087 | 0.090 |
| Mid | Normal | 0.079 | 0.080 | 0.077 | 0.078 |
| Near | 23-31 Dec | 0.220 | 0.215 | 0.228 ⚠ | 0.206 |
| Near | Easter ±7 | 0.120 | 0.122 | 0.124 | 0.126 ⚠ |
| Far | Easter ±7 | 0.122 | 0.123 | 0.130 ⚠ | 0.128 ⚠ |

**The lesson: an overall WAPE hid a Christmas loss.** 7b's Mid gain is normal days; on Christmas (Mid, Near) and Easter (Far) it is clearly worse. Last year's calendar tells the trees that last year's matching day was a holiday or a different weekday: normal days do not need it, holidays do. 7a ties overall and is mixed on special days (better at Christmas and holidays in Mid, slightly worse at Near Easter and Mid Black Friday). Special-day groups are small (Near: 607 Christmas store-days), so the pattern across bands matters more than one number; Far Christmas and Black Friday are untested (no two-years-back value in Oct-Dec 2024, m0 in every version).

**Decision (Juan, 2026-11-11): nothing out, 63 inputs + 1 ratio.** 7b and 7c lose on Christmas and Easter. 7a is a tie, which by the pre-set rule would go to fewer inputs; Juan kept it: no measurable gain and a small risk on the days the business cares about most. **New rule for input removals:** they must not lose on Christmas, Easter or holidays, even on a tie; the type-of-day split (Easter ±7, 23-31 Dec, Black Friday ±3, public holiday, normal) is standard from here.

### Test 8. Recency weighting: none

**The concept.** LightGBM can give each training row a weight: a row with weight 0.5 counts half as much when the trees choose their splits and leaf values. Recency weighting gives recent rows more say. We weighted by the target day's age with a half-life: `weight = 0.5 ** (age_months / half_life)`, so with a 12-month half-life a day from one year ago counts 0.5 and one from two years ago 0.25. The validation set stays unweighted (every day counts the same when we score).

Pooled entity-day WAPE:

| Band | Today (equal weights) | Half-life 24 months | Half-life 12 months |
|---|---|---|---|
| Near | **0.0887** | 0.0906 | 0.0912 |
| Mid | **0.0866** | 0.0870 | 0.0880 |
| Far (days with two years back) | 0.0957 | 0.0956 | 0.0957 |

Store-day agrees (Near 0.1465 / 0.1471 / 0.1476, Mid 0.1398 / 0.1408 / 0.1412), so do early Mid (0.0924 / 0.0941 / 0.0951) and Mid bias (−0.5% / −0.9% / −1.1%).

**By type of day** (entity-day):

| Band | Type of day | Today | 24 months | 12 months |
|---|---|---|---|---|
| Mid | Public holiday | **0.210** | 0.225 | 0.237 |
| Mid | Black Friday ±3 | **0.088** | 0.091 | 0.092 |
| Mid | 23-31 Dec | 0.181 | **0.173** | 0.181 |
| Mid | Easter ±7 | **0.126** | 0.126 | 0.129 |
| Mid | Normal | **0.079** | 0.080 | 0.080 |
| Near | Public holiday | **0.177** | 0.184 | 0.200 |
| Near | Easter ±7 | **0.120** | 0.127 | 0.135 |
| Near | Black Friday ±3 | **0.066** | 0.067 | 0.070 |
| Near | 23-31 Dec | 0.220 | 0.222 | **0.215** |
| Far | Public holiday | **0.255** | 0.258 | 0.260 |

**Why it loses.** A store meets each holiday once a year, so the older years hold half or more of all holiday and Easter examples. Down-weighting them mutes exactly the rare days, and the stronger the weighting, the worse they get (Mid public holidays 0.210 → 0.225 → 0.237). Normal days gain nothing in return: the recent level already reaches the trees through the recent-level inputs (`as_of_*`) and the store id, so weighting adds nothing there.

**Decision (Juan, 2026-11-11): no recency weighting.** All rows count the same. No change to the model.

### Step 5 result

| Test | Decision |
|---|---|
| 1. Trend input | No change |
| 2. Starting point | C (log(visits)) in Near and Mid, A (two years back) in Far |
| 3. Store id | Kept |
| 4. Ratio inputs | `lag_2y_vs_smooth` added |
| 5. Bias factor | Off |
| 6. F4 profiles | Kept out |
| 7. Inputs out | None |
| 8. Recency weighting | None |

Validation entity-day WAPE, pooled over Oct 2024-Sep 2025: Near 0.0936 → **0.0887**, Mid 0.0891 → **0.0866**, Far (days with two years back) 0.0990 → **0.0957**, from the step 4 model to the step 5 model. The model that goes to the full backtest: C / C / A, 63 inputs + 1 ratio, 15 leaves / 800 rows per leaf / squared error, no bias factor, equal weights.

## Step 6. Full backtest, SHAP, notebook (2026-11-11)

### 6a. The backtest: the first time m4 sees the test set

**The concept.** Steps 3-5 only ever looked at **validation sets** (the 91 days before a forecast date, and the four-date bench). The **test set** is the 23 month-end forecast dates (Nov 2024 to Sep 2026), each scored on the 18 months after it. Every model m0-m4 runs through the same `modelling/backtest.py` on the same days, so the scores compare directly. m4 was not changed after seeing these numbers.

**How it ran.** Juan ran it in PowerShell (`python -u modelling\backtest.py --model lightgbm | Tee-Object ...`), about 70 minutes, run `2026-11-11_1240`. At each forecast date: fit (both fits, all three bands), forecast every store, m0 fills the days m4 cannot forecast. A crash on the final print (`→` in cp1252 when output is piped) came after the results were saved; `backtest.py` now prints in UTF-8.

**Result**, entity-day WAPE (the level the business plans on); store-day and total-day in notebook 02:

| Band | m4 | m3 | m2 | m0 | m4 bias | Days m4 hands to m0 |
|---|---|---|---|---|---|---|
| Near | **0.0827** | 0.0872 | 0.0849 | 0.0927 | −0.7% | 0.0% |
| Mid | **0.0785** | 0.0888 | 0.0826 | 0.0878 | +0.6% | 0.1% |
| Far, all 11 dates | 0.1168 | **0.1127** | 0.1143 | 0.1192 | +3.5% | 41.4% |
| Far, from Apr 2025 (6 dates) | **0.0682** | 0.0686 | 0.0762 | 0.0817 | −0.7% | 22.8% |

Store-day: Near 0.133 (best before: m3 0.141), Mid 0.137 (m2 0.143). Total-day: Near 0.061, Mid 0.058 (best of all models).

### 6b. Checks on the saved predictions (no refit)

Read-only scripts on the backtest files (`experiments/m4_step6_checks*.py`), m4 vs m0/m2/m3 on the same 1,057,934 scored store-days:

1. **Far loses only at its first three forecast dates.** On the days m4 forecasts itself: Jan-Mar 2025 0.10-0.11 vs m3 0.08; from Apr 2025 on, m4 ties m3 (0.060-0.074) and beats m2. The reason is the data start: a Far training example needs a target day with two years back that has already happened, and with data from 2023 those exist only from January 2025. On 2025-01-31 the Far trees learn from one month of target days; on 2025-03-31 from three, with no Easter (Far Easter bias −8%). In production Far will have about 20 months.
2. **Bias per forecast date** stays within ±5% in Mid (+4-5% at 2024-11/12 in every model: the slow 2025; −1 to −3% on the 2026 dates, as m3). Near swings ±8% on 140 entity-days per date, mean −0.7%. No drift: the bias factor stays off.
3. **Mid Oct-Dec**, the bench's worry (A beat C there): m4 is best, Oct 0.059 / Nov 0.066 / Dec 0.083 (m2 0.069 / 0.079 / 0.106).
4. **By type of day, Mid:** m4 best on normal days (0.076 vs m2 0.081), 23-31 Dec (0.098 vs 0.114), Black Friday ±3 (0.046 vs 0.058), tied at Easter ±7 (0.099). **Public holidays 0.208 vs m2 0.129**, the same in Near. **1-15 January +9-11% too high** (m0 best).
5. Far Christmas and Black Friday cannot be judged: no forecast date has two years back there, so every model uses m0.

**Recency-weighted WAPE** (a forecast date's weight halves every 12 months back) was tried for reporting: Near 0.078, Mid 0.076 (m4 best), Far 0.109 (m3 0.105). It does not fix Far, because all Far dates are within one year and get similar weights.

**Decision (Juan, 2026-11-11):** notebook 02's scoreboard shows a **"Far, from Apr 2025"** row for every model, next to the full Far row, never instead of it. The cut was picked after seeing the results; it is defended by a structural reason (Far training depth) and applies to every model. The best model per band is in bold in each column.

### 6c. SHAP: how one forecast is split into the inputs' pushes

**The concept.** SHAP is built on **Shapley values** from game theory (1953). For one forecast, the inputs are the players and the payout is forecast − base value (the trees' average output). An input's SHAP value is its **average extra contribution over every order in which the inputs could join**. The values always add up exactly to the payout. An interaction (an input that matters only together with another) is split between the two.

**Our proof**, in the notebook (section 4): a 3-input model (`weekday`, `is_public_holiday`, `as_of_mean_28d`) on ES011004, All Saints, Saturday 1 Nov 2025. We walked the trees for all 8 teams and averaged the 6 orders:

| | weekday | is_public_holiday | as_of_mean_28d |
|---|---|---|---|
| Added when joining first (nothing else known) | +0.326 | +0.151 | +0.664 |
| Holiday added after "Saturday" is known | | **−0.002** | |
| **Shapley value** (average over 6 orders) | +0.279 | +0.121 | +0.747 |
| LightGBM TreeSHAP (`pred_contrib`) | +0.279 | +0.121 | +0.747 |

The holiday adds +0.15 when nothing is known and nothing once "Saturday" is known: that is the interaction, and SHAP gives it +0.12, the average.

**TreeSHAP** gets the same answer without trying 2⁶⁴ teams: at a split on an input that is "unknown", the row goes down both branches, weighted by how many training rows went each way. "Removing" an input therefore means "average over what the training data did there", not retraining.

**What SHAP does not tell you:** (1) whether an input makes the forecast *better* (test 6: `weekday_index` had a top-6 push and made WAPE worse); (2) how to split credit between look-alike inputs (`lag_1y` / `_alt` / `_smooth`; `store` / latitude / longitude), so we read drivers; (3) cause and effect in the world. Pushes are on the log scale: +0.10 = ×1.105.

**In the code.** `components()` in `modelling/m4_lightgbm.py`:
```python
shap = f["model"].predict(X, pred_contrib=True)              # 64 pushes + base value per row
contrib = pd.DataFrame(shap[:, :-1], index=rows.index, columns=X.columns)
out = contrib if detail else contrib.T.groupby(contrib.columns.map(driver)).sum().T
# yhat = exp(anchor + base_value + sum of pushes) x factor
```
Drivers use m3's groups (plus `iso_week`, `day_of_year` → calendar, `lag_2y_vs_smooth` → two years back), so the m3 and m4 notebooks read the same. A test checks that the pushes add up to `predict()`, by driver and input by input (146 tests).

### 6d. What SHAP found (notebook `m4_lightgbm.ipynb`, fit on 2025-09-30, identical to the backtest)

- **What moves the forecast.** Near: the last 7 days (`as_of_mean_7d`) lead, then store, weekday, last year. Mid: store and last year lead, then weekday, last year smoothed, day of year. Far: `lag_2y_vs_smooth` leads, pushing **down** when two years back was a peak and up after a dip: the trees undo two years back's special days, which is why it was added (test 4).
- **Gain vs SHAP, corrected.** Step 4c found gain overstating `store` (19-32% of gain, 4-7% of SHAP) when the trees learned a correction on top of last year. With no starting point in Near/Mid (test 2), the store id carries each store's size, and the two agree: Near 14% of gain / 17% of SHAP, Mid 27% / 24%, Far 40% / 38%.
- **Number of trees on 2025-09-30:** Near 1,418, Mid 1,655, Far 38. Far stops early because its examples cover only nine months there; it leans on the starting point. Mid store-day WAPE by trees used: 1 tree 0.425, 10 0.315, 100 0.142, 300 0.137, 1,655 0.132.
- **Weak spot 1, public holidays: one push per holiday, whatever the weekday.** All Saints 2025 fell on a Saturday; `holiday_name` = all_saints pushes **+0.21 (+23%)**, learned from 2023 (a Wednesday) and 2024 (a Friday), and the Saturday adds +0.12 on top: ES011004 forecast 5,389, actual 3,633. The weekday push did learn that a Saturday holiday is less of a Saturday, but the holiday push adds the lift back. Backtest, Near + Mid: **Saturday holidays +24%** too high, **Monday holidays −13%** too low (m2: +2%, −2%; m2 counts a holiday as a Sunday of that store). With at least 800 examples per leaf, the trees cannot learn "this holiday on this weekday" from 2-3 occurrences. About 1% of days.
- **Weak spot 2, early January counted twice.** On 2-3 January, last year's values push +21-27% (last year's matching days were peak days, as m0 sees) and `day_of_year` 2-3 adds another +9-27% **in every country**. Backtest: 2-3 Jan m4 +28% / +19%, m0 −5% / +6%; 1-15 Jan +9-11%. The same trap m3 fell into with Christmas. About 3% of Mid days.

**Decision (Juan, 2026-11-11): no fix in m4.** The forecast is refreshed at most every 6 months, and the two weak spots are about 1% and 3% of days. Juan's rule, **one model, one idea**: m4 does not copy m2's "holiday as a Sunday". Where the weak spots are handled is decided in plan step 6, when the production forecast is chosen from our own models (e.g. m2 on public holidays in a combination).

### m4 closed (Juan, 2026-11-11)

m4 is the main model: best in Near and Mid at every level, tied with m3 in Far once Far has enough history, smallest bias without a bias factor. Frozen as built: no further tuning on the reporting dates. Final design, every number above:

| Choice | Value | Where decided |
|---|---|---|
| Training rows | past month-ends replayed (`training_frame`), rows with a starting point and a recent level | steps 2, 5 |
| Starting point | Near, Mid: none (log visits); Far: two years back, correction learned | test 2 |
| Inputs | 63 + `lag_2y_vs_smooth`; F4 profiles out; store id in | steps 2, tests 3, 4, 6, 7 |
| Tree shape | 15 leaves, 800 rows per leaf, squared error, learning rate 0.05, 80% inputs and rows per tree | steps 3, 4 |
| Number of trees | early stopping on the last 91 days, then refit on all rows | step 3 |
| Bias factor | off (kept as a diagnostic) | test 5 |
| Weights | equal (no recency weighting) | test 8 |
| Explanation | `components()`, SHAP by driver or by input | step 6 |

Next: m5 XGBoost (`XGBOOST.md`, compared with this log).

**Update (Juan, 2026-11-13): m5 XGBoost is the main model.** It keeps every m4 decision above except the tree settings (depth 8 in Near and Mid, leaves down to 100 examples shrunk by λ = 100) and beats m4 in Near (entity-day 0.0765 vs 0.0827) and Mid (0.0747 vs 0.0785) on the full backtest; Far a tie. m4 stays as a benchmark and a candidate for plan step 6. Details: `XGBOOST.md`.
