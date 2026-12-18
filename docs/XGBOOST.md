# XGBoost: the design log of m5

How m5, the main model, was built, step by step, compared with `LIGHTGBM.md` (m4) throughout: the concept, how it applies to the data, what was decided and the numbers behind it. **Numbers are production results**, not sample results; store ids in examples are the sample's equivalents. The decisions are summarised in `DECISIONS.md`.

## Route

| Step | What | Status |
|---|---|---|
| 1 | How XGBoost works vs LightGBM: tree growth, the λ brake on small leaves, defaults | ✅ 2026-11-12 |
| 2 | The setup, converted from m4: tree shape (leaves, depth, rows per leaf), data container, categories | ✅ 2026-11-12 |
| 3 | Tuning: grid of XGBoost's own settings, m4 as reference on the same validation days | ✅ 2026-11-12 |
| 4 | First model `modelling/m5_xgboost.py` + tests, one forecast date next to m4 | ✅ 2026-11-12/13 |
| 5 | Design tests: none (m4's design carried over; steps 3-4 gave no reason) | ✅ skipped |
| 6 | Full backtest, SHAP, notebook `m5_xgboost.ipynb`, m5 vs m4 | ✅ 2026-11-13 · **m5 closed, the main model** |

**Decision (Juan, 2026-11-12): m5 takes over m4's design as it is**: training rows (`training_frame`), starting point (none in Near/Mid, two years back in Far), 63 inputs + `lag_2y_vs_smooth`, store id in, F4 profiles out, no bias factor, equal weights, number of trees by early stopping then refit. Those 8 decisions were about our data, not the library; re-running them on the same validation sets would make the winners look better than they are. m5 changes only the library and its settings.

## Step 1. How XGBoost works, compared with LightGBM (2026-11-12)

**Same model family.** XGBoost (2014, paper 2016) is boosted trees exactly as in `LIGHTGBM.md` step 1: start from an average, each new tree fits what the earlier ones left, forecast = start + sum of the trees. LightGBM (2017) took over XGBoost's maths and changed how the trees are grown. The differences are in how each tree grows and in the defaults.

**Difference 1: how a tree grows.**

```text
LightGBM (leaf-wise, m4: 15 leaves)         XGBoost (depth-wise, default depth 6)
always split the single best leaf           split every leaf on a level, then go deeper

        [all]                                        [all]
       /     \                                     /       \
   [IT]       [rest]                           [IT]         [rest]
   /   \                                      /    \        /     \
[Easter] [no]                              [Eas.] [no]   [Eas.]  [no]
  /  \                                      ...    ...    ...    ...
 ...  ...   <- can go deep on one side      <- balanced: depth 4 = up to 16 leaves
```

LightGBM spends its leaves where the error falls most (lopsided trees, deep on one corner). XGBoost builds balanced trees (`max_depth`), which overfit less easily and are a bit less precise per tree. XGBoost can also grow leaf-wise (`grow_policy: lossguide` + `max_leaves`), nearly a LightGBM.

**Difference 2: the brake on small leaves, λ (`lambda`).** Both libraries compute a leaf's value as

```text
leaf value = sum of the residuals in the leaf ÷ (rows in the leaf + λ)
```

λ acts like λ extra rows with correction 0 in every leaf: a large leaf barely moves, a small one is pulled toward 0, and if λ is large enough the split is not made at all. **XGBoost's default is λ = 1, LightGBM's 0 (m4 uses 0)**; m4 brakes with a hard rule instead (800 rows per leaf).

Demo (scratch script): 2 rows "one store × Easter Saturday" (+0.40, +0.30) and 800 ordinary rows (+0.05), one tree, one split, learning rate 1:

| λ | Easter leaf | Ordinary leaf | What happened |
|---|---|---|---|
| 0 | 0.350 | 0.0500 | plain average of the 2 rows |
| 1 | 0.233 | 0.0499 | 0.70 ÷ (2 + 1) |
| 10 | 0.050 | 0.0501 | no split: its gain turned negative, the 2 rows stay in the big leaf |
| `min_child_weight` 800, λ = 1 | 0.051 | 0.051 | the hard rule: no leaf under 800 rows |

LightGBM with `lambda_l2` gives the same numbers (0.350 / 0.233 / 0.051): shared maths, different defaults. For us λ is a soft version of "800 rows per leaf": a store × holiday leaf is shrunk toward the larger group rather than banned. Whether that helps m4's weak spot (one `holiday_name` push whatever the weekday) is to be tested, not assumed.

Two related settings: `min_child_weight` is XGBoost's rows per leaf (strictly a weight; for squared error each row weighs 1, so a row count; default 1). `gamma` is the minimum gain for a split to be kept (default 0).

**Difference 3: defaults side by side.**

| What | XGBoost, default | LightGBM, default | m4 uses |
|---|---|---|---|
| Step size | `eta` 0.3 | `learning_rate` 0.1 | 0.05 |
| Tree size | `max_depth` 6 (≤ 64 leaves) | `num_leaves` 31 | 15 leaves |
| Rows per leaf | `min_child_weight` 1 | `min_child_samples` 20 | 800 |
| Brake on leaf values | `lambda` **1** | `lambda_l2` 0 | 0 |
| Minimum split gain | `gamma` 0 | `min_gain_to_split` 0 | 0 |
| Rows per tree | `subsample` 1 | `bagging_fraction` 1 | 0.8 |
| Inputs per tree | `colsample_bytree` 1 | `feature_fraction` 1 | 0.8 |
| Bins per numeric input | `max_bin` 256 | `max_bin` 255 | 255 |
| Empty values | learned direction per split | same | native |
| Categories | `enable_categorical=True` + pandas category | `categorical_feature` | native |
| SHAP | `pred_contribs=True` | `pred_contrib=True` | `components()` |

The histogram trick behind "Light" (≤ 255 bins per input) is in XGBoost too since 2017 (`tree_method: hist`, the default in 3.1.1, our version).

**What to expect.** Same family, inputs and rows: m5 should land close to m4 (in the M5 competition and most comparisons the two are near ties). Worth building as (1) a check that m4's results are not a library quirk, (2) a candidate for step 6 combinations, (3) learning: λ and balanced trees are the new ideas.

## Step 2. m4's setup, converted (2026-11-12)

Script: `experiments/m5_step2_tree_shape.py` (m4 refitted at 2025-09-30, identical to the backtest, 206 s; then XGBoost on the same Near rows; shapes only, no scoring).

### 2a. What m4's trees really look like

"15 leaves" does not say how deep a tree goes:

| | Near | Mid | Far |
|---|---|---|---|
| Trees | 1,418 | 1,655 | 38 |
| Leaves per tree | 15 (every tree) | 15 | 15 |
| Depth, median tree | 8 questions | 7 | 6 |
| Depth, deepest tree | 14 | 14 | 11 |
| Rows in the smallest leaf | 812 | 831 | 827 |

One real Mid tree (no. 500): leaf depths 2, 2, 3, 3, 4, 4, 5, 6, 6, 6, 6, 7, 7, 7, 7.

```text
level 1  lag_1y
level 2  store, store
level 3  lag_2y_alt, store
level 4  iso_week, cal_2y_holiday_name
level 5  store, lag_1y_smooth
level 6  day_of_year, weekday, store
level 7  store, store
```

Two leaves stop after 2 questions (large plain groups); four go 7 deep ("last year high × these stores × two years back × week × these stores × day of year × these stores"). Leaf-wise growth spends the leaves where the detail pays.

### 2b. The same Near rows grown by XGBoost

106,098 rows, 64 inputs, 1,418 trees, 800 rows per leaf, learning rate 0.05, 80% rows and inputs:

| | LightGBM m4 | XGB depth 4 | XGB depth 6 | XGB leaf-wise, 15 leaves |
|---|---|---|---|---|
| Leaves per tree, mean | 15.0 | 9.0 | 16.2 | 15.0 |
| Trees with 15+ leaves | 100% | 6% | 53% | 100% |
| Depth, median / max | 8 / 14 | 4 / 4 | 6 / 6 | 9 / 14 |
| Rows in the smallest leaf | 812 | 830 | 810 | 813 |
| Time for 1,418 trees | 6 s | 10 s | 14 s | 14 s |

- **Depth 4 is not "about 16 leaves"** (step 1 said so on paper): with 800 rows per leaf many branches cannot split, so 9 leaves on average, at most 4 conditions per leaf. Adding trees cannot rebuild a 7-condition "and" exactly: a clearly simpler model than m4.
- **Depth 6** grows as many leaves as m4, balanced, never more than 6 questions.
- **Leaf-wise 15 is almost a copy of m4.** The faithful translation.
- **XGBoost is about 2× slower**: m4's 70-minute backtest suggests ~2-2.5 hours for m5 (an estimate, measured in step 4).

### 2c. The conversion, setting by setting

| m4 (LightGBM) | m5 (XGBoost) | Same? |
|---|---|---|
| `objective: regression` | `objective: reg:squarederror` | same |
| `learning_rate: 0.05` | `eta: 0.05` | same |
| `num_leaves: 15` | `max_depth` (depth-wise) or `max_leaves: 15` + `grow_policy: lossguide` | tuned (step 3) |
| `min_child_samples: 800` | `min_child_weight: 800` | same for squared error (each row weighs 1) |
| `lambda_l2: 0` (default) | `lambda: 1` default | tuned (step 3) |
| `feature_fraction: 0.8` | `colsample_bytree: 0.8` | same |
| `bagging_fraction: 0.8`, `bagging_freq: 1` | `subsample: 0.8` | same (XGBoost resamples every tree) |
| `max_bin: 255` | `max_bin: 255` (default 256) | set equal |
| `seed: 0`, `deterministic: true` | `seed: 0` | same |
| categories as pandas category | the same + `enable_categorical=True` | close (below) |
| empty values | native, learned direction | same |
| early stopping 100, up to 5,000 trees | `early_stopping_rounds=100`, `num_boost_round=5000` | same |
| `pred_contrib=True` | `pred_contribs=True` | same (SHAP) |

The data side does not change: m5 reuses m4's `anchor()` and `inputs()`, so the trees see exactly the same rows and columns.

**Data container.** LightGBM's `Dataset(..., reference=train)` becomes `QuantileDMatrix(..., ref=train)`: the validation set uses the training set's bins, built directly without a full copy of the data (Mid has 850k training rows at 2025-09-30). `max_bin` must be given to both, or XGBoost refuses.

**Early stopping on WAPE in visits**, two traps:

```python
params = {..., "disable_default_eval_metric": 1}   # otherwise XGBoost also tracks RMSE and may stop on it
def wape_visits(pred, dvalid):                     # (predictions, data) -> (name, value)
    return "wape", wape(np.exp(y_valid + base_valid), np.exp(pred + base_valid))
probe = xgb.train(params, dtrain, 5000, evals=[(dvalid, "valid")],
                  custom_metric=wape_visits, early_stopping_rounds=100)
trees = probe.best_iteration + 1                   # XGBoost counts trees from 0, LightGBM from 1
```

**Categories (store id).** Both sort the stores by their average correction and cut once. XGBoost allows up to 64 categories on one side of a split (LightGBM 32); LightGBM adds its own smoothing on category splits (`cat_smooth` 10, `cat_l2` 10), XGBoost uses the general λ. `store` is m4's biggest input (Mid 24% of SHAP), so this is close, not identical: XGBoost defaults kept, `store`'s SHAP checked in step 4.

### 2d. Why λ is only a real choice if the 800-row minimum moves

λ works in rows. A leaf whose average correction is +0.20:

| Rows in leaf | λ = 1 | λ = 10 | λ = 100 |
|---|---|---|---|
| 800 (m4's minimum) | 0.200 | 0.198 | 0.178 |
| 100 | 0.198 | 0.182 | 0.100 |
| 20 | 0.190 | 0.133 | 0.033 |

Two ways to brake: **hard** (m4: no leaf under 800 rows, λ ≈ 0; a "one store × Saturday holiday" leaf cannot exist) and **soft** (XGBoost's idea: small leaves allowed, shrunk by how thin they are; closer to the project's "partially pooled toward country", a possible handle on the holiday weak spot). Changing λ while keeping 800 tests nothing, so step 3 moves both.

**Decisions (Juan, 2026-11-12):** m5 is tuned, not copied: XGBoost gets its own chance with its own settings (the leaf-wise + hard brake setting, m4's copy, is in the grid). `gamma` left out (overlaps with λ). m5 vs m4 is decided on the backtest (step 6), not on the tuning.

## Step 3. Tuning (2026-11-12)

**The grid.** Tree shape (depth-wise 4 / 6 / 8, leaf-wise 15 = m4's copy) × brake (hard: 800 rows, λ 0; mid: 200 rows, λ 10; soft: 100 rows, λ 100) = 12 settings per band, the rest at m4's values. m4 (LightGBM, as frozen) fitted on the same rows as the reference. Fit 1 only (early stopping on the validation set). Two validation sets, as m4's tree shape (step 4d): Sep-Nov 2024 (forecast date 2024-11-30, never a reported day, no Far rows) and Jul-Sep 2025 (2025-09-30, Far's only one). Christmas and Easter are in neither: judged in the backtest (Juan). Script `experiments/m5_step3_grid.py <date>` (Juan ran both dates in one PowerShell window, one after the other), results `_m5_grid_<date>.csv` and `_by_day.csv`.

**Result.** Entity-day WAPE minus m4's (negative = XGBoost better; > 0.002 counts):

| Setting | Near 2024 | Near 2025 | Mid 2024 | Mid 2025 | Far 2025 | Mean |
|---|---|---|---|---|---|---|
| depth 8 / soft | **−0.0062** | **−0.0058** | +0.0005 | +0.0006 | +0.0036 | −0.0015 |
| depth 8 / mid | −0.0084 | 0.0000 | −0.0022 | +0.0007 | +0.0037 | −0.0012 |
| leaf-wise 15 / soft | −0.0051 | −0.0011 | +0.0022 | +0.0012 | **−0.0004** | −0.0006 |
| depth 6 / mid | −0.0104 | +0.0032 | +0.0001 | +0.0024 | +0.0023 | −0.0005 |
| leaf-wise 15 / hard (m4's copy) | −0.0046 | +0.0092 | +0.0005 | +0.0041 | +0.0035 | +0.0025 |
| depth 4 / hard (worst) | −0.0003 | +0.0143 | +0.0013 | +0.0095 | +0.0018 | +0.0053 |
| *m4 itself* | *0.0872* | *0.0687* | *0.0756* | *0.0690* | *0.0644* | |

Near: XGBoost wins clearly (depth 8 / soft, ~0.006 in both windows, three times the margin). Mid: a tie (nothing beats m4 by > 0.002 in both windows). Far: a tie at best (every setting stops at ~40 trees).

**Why the soft brake helps Near and not Mid: a row means something different per band.**

| Band | Copies of each real day | 800 rows ≈ | 100 rows ≈ |
|---|---|---|---|
| Near | 1 | 800 store-days | 100 store-days |
| Mid | up to 12 | ~70 store-days | ~8 store-days |

In Near the hard brake is ~10× stricter in real days: a leaf "this store × Saturdays" (~100 days) cannot exist. The soft brake allows it and shrinks it by how thin it is. In Mid the 800 rows are already loose.

**By type of day** (entity-day): the soft brake is better on Near normal days (0.087 → 0.079, 0.068 → 0.062) and Near public holidays (0.215 → 0.186, 0.127 → 0.114), mixed on Mid public holidays (0.206 → 0.178 in 2024, 0.096 → 0.114 in 2025), worse on Far public holidays (0.134 → 0.195 depth 8; 0.174 leaf-wise, 294 store-days) and on Black Friday (Mid 0.104 → 0.113). Not the fix for m4's holiday weak spot.

**Warnings.**
- Overfitting gap (store-day, validation − training): depth 8 / soft Near 0.051 / 0.042, Mid 0.046 / **0.063**, vs m4 0.026 / 0.023 and 0.034 / 0.034. Deep trees with small leaves learn the training rows far better and the validation less so: it wins Near anyway; in Mid, a tie, it is the known risk the backtest tests.
- **Early stopping can stop too early.** In Near 2025, XGBoost's copy of m4 stopped after 148 trees (m4: 1,418), training WAPE worse than validation: the validation WAPE most likely flattened for 100 trees around tree 150. Part of "hard brake loses" there is the stopping rule. The chosen settings ran 1,400+ trees there; the validation curve is looked at in step 4.
- Speed: depth 8 / soft 373 s per Mid fit vs m4 89 s: the backtest may take 3-4 hours.
- The Near gain most likely comes from the soft brake rather than the library (untested): LightGBM has the same brake (`lambda_l2` with fewer `min_child_samples`). m4 stays frozen as built (Juan, 2026-11-11).

**Decision (Juan, 2026-11-12): settings per band, the soft brake (100 rows per leaf, λ 100) in every band.** Near and Mid depth-wise, depth 8; Far leaf-wise, 15 leaves. The rest at m4's values. Config: per-band override of the shared parameters. m5 vs m4, band by band, is decided on the backtest, then which model serves which horizon in plan step 6.

## Step 4. The model file and one forecast date (2026-11-12/13)

### 4a. The code: m4's class, a different library

`modelling/m5_xgboost.py`, class `XGBoostGlobal`, **inherits m4's `LightGBMGlobal`** and replaces only the calls to the library. Everything else (training rows, starting point, inputs, the order of the two fits in `_fit_band()`, `predict()`, SHAP `components()`) is shared code, so the two cannot drift apart.

```python
class XGBoostGlobal(LightGBMGlobal):          # m4's inputs(), _fit_band(), fit(), predict(), components()
    def band_params(self, band): ...          # shared params + this band's override (Far: leaf-wise 15)

    def _pick_trees(self, params, X, y, X_hold, y_hold, holdout_wape):    # fit 1: how many trees
        probe = xgb.train(params, train, 5000, evals=[(valid, "holdout")],
                          custom_metric=holdout_wape, early_stopping_rounds=100, evals_result=log)
        trees = probe.best_iteration + 1      # XGBoost counts from 0

    def _train(self, params, X, y, trees):    # fit 2: every row, that many trees
        return _Booster(xgb.train(params, all_rows, num_boost_round=trees), trees)
```

(Until 2026-12-16 m5 had its own copy of `_fit_band()`; review fix F4 left one, in m4, that calls these two functions. Same forecasts.)

- `_Booster` wraps the XGBoost model so it answers `predict(X, pred_contrib=...)` exactly like a LightGBM model: m4's `predict()` and `components()` run unchanged.
- Each fit keeps its **validation curve** (`holdout_curve`: WAPE after every tree), to see where early stopping stopped.
- **Config:** block `xgboost` takes over m4's block with one YAML line (`<<: *m4`); only `class`, `params` and the new key `params_by_band` are its own. Checked: every other key is identical to m4's.
- **Tests:** `tests/test_m5_xgboost.py`, 10 tests (156 in total): m4's behaviour on m4's test data, plus the per-band settings, the refit having exactly the early-stopping number of trees, and save/load.

**Toy finding.** One test failed at first: on m4's made-up test data (3 stores, all dropping 20%), m5 missed the drop more (Near validation WAPE 0.134 vs m4 0.030). Not the store id (0.135 without it), not the number of bins (0.136 with 1,024 or 4,096), but **where the cut sits**: with `tree_method: exact` (no bins) m5 scores 0.031. XGBoost's binned method cuts right at a training value; LightGBM and `exact` cut between two values. The toy drop is seen in only 6 values of the recent level, so a new level just past them lands on the "before the drop" side. Dense real data does not show it (step 3: Near bias −3.0% vs m4 −2.3%; backtest Near −1.0% vs −0.7%). The test limit was loosened from 8% to 20% with the reason written into it.

### 4b. One forecast date: 2025-09-30

Script `experiments/m5_step4_fit_one.py` (Juan ran it; fit 674 s vs m4 206 s).

| Band | Trees m5 / m4 | Validation WAPE m5 / m4 | Gap (validation − training) m5 / m4 | Fit seconds m5 / m4 |
|---|---|---|---|---|
| Near | 1,481 / 1,418 | **0.1152** / 0.1221 | 0.042 / 0.023 | 48 / 25 |
| Mid | 1,557 / 1,655 | 0.1216 / 0.1199 | **0.063** / 0.034 | 611 / 171 |
| Far | 38 / 38 | 0.1183 / 0.1174 | −0.014 / −0.014 | 9 / 3 |

- **The model file reproduces the step 3 grid exactly** (validation 0.1152 / 0.1216 / 0.1183): the code is the setting we tuned.
- **No early-stopping stall:** the curves keep falling slowly to the best tree (Near: 100 trees 0.125, 500 0.117, 1,481 0.115).
- **Test set** (52,970 store-days after 2025-09-30), entity-day: Near m5 0.0468 vs m4 **0.0450**, Mid **0.0703** vs 0.0775 (early Mid 0.0594 vs 0.0671), Far 0.0603 vs **0.0596**. The reverse of validation (Near won there, Mid tied): one date decides nothing.
- **SHAP by driver** (share of the mean push, m5 / m4): store Near 29% / 20%, Mid 33% / 28%; recent level Near 20% / 32%; promotions Mid 6.4% / 3.6%. Small leaves let store-specific and thin signals through. Consequence: m5 leans more on promotions, so it is more sensitive to the business assumption "no promotions from 2027".

## Step 6. Full backtest, checks, notebook (2026-11-13)

### 6a. The backtest

Run `2026-11-13_0944` (Juan, ~2.5 hours; m4 70 minutes). Entity-day WAPE on the same 1,057,934 scored store-days for every model:

| Band | **m5** | m4 | m3 | m2 | m0 | m5 bias |
|---|---|---|---|---|---|---|
| Near | **0.0765** | 0.0827 | 0.0872 | 0.0849 | 0.0927 | −1.0% |
| Mid | **0.0747** | 0.0785 | 0.0888 | 0.0826 | 0.0878 | +1.1% |
| Far, all 11 dates | 0.1162 | 0.1168 | **0.1127** | 0.1143 | 0.1192 | +3.7% |
| Far, from Apr 2025 | 0.0696 | **0.0682** | 0.0686 | 0.0762 | 0.0817 | −0.6% |

Store-day Near 0.126 (m4 0.133), Mid 0.136 (0.137); total-day Near 0.056 (0.061), Mid 0.053 (0.058). Best at every level in Near and Mid.

### 6b. Checks on the saved predictions (`experiments/m5_step6_checks.py`)

**Consistent, not an average of luck.** Forecast dates where m5 beats m4 (entity-day):

| Band | m5 better | m5 better by > 0.002 | m4 better by > 0.002 | Median m5 − m4 |
|---|---|---|---|---|
| Near | 19 of 23 | 19 | 3 | −0.0064 |
| Mid | 21 of 22 | 13 | 1 | −0.0024 |
| Far | 3 of 11 | 2 | 3 | +0.0002 |

Mid's one clear loss is the first date, 2024-11-30 (0.1185 vs 0.1003, bias +5.8%): the thinnest training data, where deep trees with small leaves overfit most. Production always has more data.

**By type of day** (entity-day, m5 vs m4): Mid normal 0.073 vs 0.076, 23-31 Dec 0.091 vs 0.098, Black Friday 0.042 vs 0.046, Easter 0.096 vs 0.099, public holidays 0.166 vs 0.208 (m2 **0.129**). Near normal 0.072 vs 0.077, public holidays 0.169 vs 0.211 (m2 0.125), 23-31 Dec 0.130 vs 0.166 (bias −4.7%), Easter 0.121 vs 0.116.

**m4's weak spots, halved, not solved** (Near + Mid):

| | m5 | m4 | Best |
|---|---|---|---|
| Saturday holidays, bias | +13% | +24% | m2 (WAPE 0.051 vs m5 0.144) |
| Monday holidays, bias | −12% | −13% | m2 |
| 1-15 January, WAPE | 0.124 | 0.145 | m0 0.104 |

The soft brake let some "this holiday × this weekday" leaves exist (the hope of step 3), but m2, which treats a holiday as that store's Sunday, stays far better on holidays: a question for plan step 6.

### 6c. The notebook (`notebooks/m5_xgboost.ipynb`, fit on 2025-09-30, identical to the backtest)

- **m5's trees are much bigger, not only balanced:** Near and Mid average **85 and 133 leaves per tree** (m4 15), at most 8 deep (m4 up to 14). 82% of Near and 70% of Mid leaves hold fewer than 800 examples, so they could not exist in m4. Far is almost m4 (15 leaves, 23% under 800).
- **The brake on real leaves** (Mid, 207,109 leaves): 43% hold 100-199 examples, keep ~57% of their correction and answer quietest; leaves of 200-799 answer loudest (the "this store × this kind of day" leaves); leaves of 3,000+ keep 99%.
- **SHAP:** `store` leads in every band (Near 29%, Mid 33%, Far 47%); `school_holiday` and `promo_offer` show as distinct pushes in Near and Mid. **Watch item: `days_since_opening` is third in Far** (high values push down ~2%): it only grows, so for old stores it partly measures time (m4's hidden-clock warning, step 2c). Small, but checked first if Far drifts in production.
- **Holidays:** the push on Saturday holidays fell from +12.4% (m4) to +5.3%; All Saints 2025 in ES011004 forecast 4,413 (m4 5,389, actual 3,633). Monday holidays unchanged (−12%).
- **Early January:** 2-3 January +22% / +6% (m4 +28% / +19%), but **1 January +57%** (m4 +30%): one thin day a year, mostly closed. **Christmas Eve** in the example store slightly double counted (m5 +13%, m4 +2.5%: `day_of_year` and `days_to_christmas` on top of last year's Christmas Eve).
- **Checks:** the SHAP parts add up to the forecast within 0.01% (XGBoost computes in 32-bit floats: differences up to 0.0024%, the check allows 0.01%); identical to backtest run `2026-11-13_0944` on all 56,535 days m5 forecast on 2025-09-30.

### 6d. What we learned from m5

- **The tree library was not the point; the brake was.** Same data, inputs and recipe; the gain came from letting small leaves exist and shrinking them by how thin they are. LightGBM has the same brake (`lambda_l2` with fewer rows per leaf): untested, and not needed now that m5 has it.
- **"Rows per leaf" means different things per band.** In Near one example is one store-day (800 rows = 800 days); in Mid one day appears up to 12 times (800 rows ≈ 70 days). The hard brake was ~10× stricter in Near, which is where m5 gained most.
- **Validation and test can disagree on one date** (step 4: Near won on validation, Mid on test). Only the 23 dates settle it.
- **Deeper trees cost time and overfit more on thin data:** Mid fit 3.6× slower, Mid gap 0.063 vs 0.034, the one clear Mid loss on the first forecast date.

**Decision (Juan, 2026-11-13): m5 XGBoost is the main model**, frozen as built (no further tuning on the reporting dates). m4 stays a benchmark and a candidate for plan step 6, where the production forecast is chosen per horizon (m2 on public holidays, m0 in early January and an m4/m5 average in Mid are the candidates the checks point to).

### m5 closed: final design

| Choice | Value | Where decided |
|---|---|---|
| Training rows, starting point, inputs, number of trees, no bias factor, equal weights | m4's, unchanged | m4 (`LIGHTGBM.md`), kept by Juan 2026-11-12 |
| Tree growth | Near and Mid depth-wise, depth 8; Far leaf-wise, 15 leaves | step 3 |
| Brake | leaves down to 100 examples, λ = 100 (a leaf of n keeps n ÷ (n + 100) of its correction) | step 3 |
| Rest | learning rate 0.05, 80% of rows and inputs per tree, 255 bins, squared error | m4's values, step 2 |
| Code | `XGBoostGlobal` inherits m4's class, replaces only the library call | step 4 |
| Explanation | `components()` (SHAP via XGBoost's `pred_contribs`), notebook `m5_xgboost.ipynb` | step 6 |
