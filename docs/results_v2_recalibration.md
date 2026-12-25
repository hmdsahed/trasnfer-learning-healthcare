# Results v2: recalibrate, adapt or train locally? (Bangladesh target)

> **Correction, 25 Dec 2026: treat the results at 50 to 1,000 labels as provisional.** The label
> budgets here were drawn stratified by the label, so even 50 people had exactly the target's
> share of cases. A real clinic would not have that. It makes low-label results look better and
> steadier than they are, most of all for recalibration. Results with no target labels or with
> all of them are not affected. Budgets are now drawn at random; rerun with
> `notebooks/06_random_label_budgets.ipynb`. To reproduce the numbers below, use
> `--budget-sampling stratified`.

Aggregate results only. No person-level data is in this repository.

The question behind the novelty claim (see the literature notes): with a few local
labels, should Bangladesh **recalibrate** a foreign model, **adapt** it, or **train
its own**? v1 compared adapting with local training. This adds the recalibration
competitor that Costa 2026 and Akinwumi argue for, and calibration measures.

## What was added

- Two strategies (`src/transfer/strategies.py`). Both keep the source model unchanged
  and fit a small correction on the Bangladesh label budget only:
  - `recal_intercept`: re-estimate the intercept (calibration-in-the-large).
  - `recal_logistic`: re-estimate intercept and slope of the source model's logit.
  Both are monotone, so ROC-AUC equals the source model's whenever the slope is positive.
- Calibration metrics on the held-out test set for every strategy
  (`src/evaluation/metrics.py`):
  - calibration intercept (ideal 0) and slope (ideal 1)
  - observed/expected cases (O/E, ideal 1; above 1 means the model predicts too low)
  - scaled Brier: 1 - Brier / Brier of always predicting the test prevalence. 0 means
    no better than the prevalence; higher is better.
- Same splits, label budgets and 5 seeds as v1, so all strategies share each test set.

![Scaled Brier vs number of Bangladesh labels](figures/scaled_brier_bangladesh_v2.png)

## Key numbers (logistic regression, mean of 5 splits)

**Foreign models used as they are** under-predict in Bangladesh:

| Task | Source | AUC | O/E | Calibration slope | Scaled Brier |
| --- | --- | --- | --- | --- | --- |
| Diabetes | US | 0.655 | 1.15 | 0.48 | 0.001 |
| Diabetes | Korea | 0.662 | 1.74 | 0.49 | 0.007 |
| Diabetes | US + Korea | 0.658 | 1.58 | 0.50 | 0.008 |
| Hypertension | US | 0.732 | 1.72 | 0.66 | 0.057 |
| Hypertension | Korea | 0.740 | 1.67 | 0.67 | 0.075 |
| Hypertension | US + Korea | 0.733 | 1.73 | 0.67 | 0.059 |

**Scaled Brier by number of Bangladesh labels, Korea as source** (the best source in v1):

| Strategy | 50 | 100 | 250 | 1,000 | all |
| --- | --- | --- | --- | --- | --- |
| Diabetes: train locally | -0.095 | -0.089 | -0.005 | 0.039 | **0.051** |
| Diabetes: adapt (pooled) | 0.006 | 0.004 | 0.028 | 0.037 | 0.038 |
| Diabetes: recalibrate, intercept only | -0.008 | -0.012 | -0.006 | -0.006 | -0.004 |
| Diabetes: recalibrate, intercept + slope | -0.004 | -0.001 | **0.029** | 0.035 | 0.035 |
| Hypertension: train locally | 0.083 | 0.113 | **0.143** | **0.156** | **0.158** |
| Hypertension: adapt (pooled) | 0.112 | 0.125 | 0.134 | 0.137 | 0.136 |
| Hypertension: recalibrate, intercept only | 0.121 | 0.118 | 0.118 | 0.119 | 0.120 |
| Hypertension: recalibrate, intercept + slope | **0.133** | **0.133** | 0.138 | 0.140 | 0.140 |

US and US + Korea follow the same pattern; with the US as source, pooling is the best
diabetes option at 50-100 labels (0.022 and 0.017). Full tables are in each run's
`summary.csv` (columns `brier_scaled_*`, `cal_intercept_*`, `cal_slope_*`, `oe_ratio_*`).

**Share of the Brier gain from full local training that recalibration recovers**
(Costa 2026 reports 85% for Korea and 95% for Brazil):

| Task, source | Intercept only, 50 labels | Intercept + slope, 50 labels | Intercept + slope, 1,000 labels |
| --- | --- | --- | --- |
| Hypertension, US | 45% | 55% | 68% |
| Hypertension, Korea | 56% | 70% | 78% |
| Hypertension, US + Korea | 50% | 60% | 70% |
| Diabetes, US | -29% | -5% | 54% |
| Diabetes, Korea | -33% | -24% | 62% |
| Diabetes, US + Korea | -36% | -29% | 54% |

## What this shows

1. **Foreign models are badly miscalibrated for Bangladesh.** They predict 1.6-1.7
   times too few cases (US diabetes: 1.15). Any recalibration brings O/E to 0.97-1.03
   with only 50 labels, and so does local training. Ranking (AUC) is a separate
   problem that recalibration cannot fix.
2. **Hypertension, 50-100 labels: recalibrate (intercept and slope).** It is the best
   option for every source, ahead of adapting and well ahead of local training.
   From 250 labels, local training wins.
3. **Diabetes, under 250 labels: adapt, don't recalibrate.** Intercept-only
   recalibration makes the Brier score *worse* than the foreign model as it is: the
   source models' calibration slope is 0.48-0.50 (its risks are too spread out), so raising
   the average raises the highest risks too far. Intercept-and-slope recalibration needs
   about 250 labels (about 25 cases). Below that the slope estimate is unstable and
   sometimes negative, which reverses the ranking: AUC 0.53-0.60 with a standard
   deviation of about 0.17. Pooling is the safest option at 50-100 labels. Local training
   catches up at about 1,000 labels.
4. **Recalibration recovers less here than Costa found for Korea and Brazil**: 55-78%
   for hypertension, and nothing for diabetes below 250 labels. Bangladesh is further
   from the US and Korea than Korea and Brazil are from the US, and the features differ
   (no smoking).
5. **Pooled models under-predict (O/E 1.1-1.2)** because each country gets equal weight.
   Recalibrating the pooled model on the same labels is a cheap next step.
6. **Answer to the decision question so far:** it depends on the disease *and* the label
   count. Hypertension: recalibrate below about 250 labels, then train locally.
   Diabetes: adapt below about 250 labels, then either adapt or recalibrate (intercept
   and slope) up to about 1,000, then train locally. This is the case for the adaptive
   part of the thesis: a rule that picks the strategy from the label count, chosen on
   the adaptation data only.

XGBoost shows the same pattern (US + Korea source). The exception: XGB warm start is
the best hypertension option with all labels (scaled Brier 0.162).

## Caveats

- Unweighted; no survey weights in training or evaluation.
- The Bangladesh split is by person, not by survey cluster (see the literature notes).
- Brier and O/E use each split's test prevalence. With 5 splits, differences under
  about 0.005 in scaled Brier should not be read as real.
