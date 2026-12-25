# First baselines: NHANES ↔ KNHANES (v0, 21 Dec 2026)

> **Correction, 25 Dec 2026: treat the results at 50 to 1,000 labels as provisional.** The label
> budgets here were drawn stratified by the label, so even 50 people had exactly the target's
> share of cases. A real clinic would not have that. It makes low-label results look better and
> steadier than they are, most of all for recalibration. Results with no target labels or with
> all of them are not affected. Budgets are now drawn at random; rerun with
> `notebooks/06_random_label_budgets.ipynb`. To reproduce the numbers below, use
> `--budget-sampling stratified`.

**Status:** pipeline check, not thesis results. Korea and the US are both data-rich, so
this tests the split/budget/strategy machinery before the real low-resource target
(STEPS or DHS) is added. Re-run with `notebooks/03_baselines.ipynb` before quoting numbers.

## Setup

- Features: core tier (`src/models/features.py`). Diabetes: age, sex, BMI, education,
  smoking, SBP, DBP, BP medicine. Hypertension: age, sex, BMI, education, smoking,
  diagnosed diabetes. No glucose, HbA1c or label-defining BP inputs.
- Target split 70/30 (adaptation/test), stratified, 5 seeds. Nested label budgets
  from the adaptation part only: 50, 100, 250, 500, 1000 people, 5%, 20%, 100%.
- Thresholds: Youden's J on out-of-fold training predictions, never on the test set.
- Models: logistic regression and XGBoost with fixed settings, no tuning yet.
- NHANES 2011-2018: 8,160 diabetes-labelled people, 18,399 hypertension-labelled
  (from the table uploaded on 13 Dec, with the fasting-subsample label fix applied).
  KNHANES 2016-2024: 41,087 and 43,044.

## Test ROC-AUC, logistic regression (mean of 5 seeds)

| Experiment | source only | target only, 50 | pooled, 50 | target only, 250 | pooled, 250 | target only, all |
| --- | --- | --- | --- | --- | --- | --- |
| US → Korea, diabetes | 0.803 | 0.710 | 0.792 | 0.778 | 0.802 | 0.811 |
| Korea → US, diabetes | 0.805 | 0.739 | 0.790 | 0.804 | 0.807 | 0.810 |
| US → Korea, hypertension | 0.801 | 0.758 | 0.795 | 0.803 | 0.804 | 0.815 |
| Korea → US, hypertension | 0.817 | 0.794 | 0.825 | 0.828 | 0.832 | 0.839 |

![AUC vs number of target labels](figures/auc_vs_budget_logreg_v0.png)

## What it shows

1. **The source helps most when target labels are scarce.** With 50-100 labelled target
   people, pooling or using the source model gains 0.03-0.08 AUC over target-only and
   has much lower variance between seeds. From about 250-1,000 labels, target-only
   catches up.
2. **Some negative transfer.** For US → Korea hypertension with all target labels,
   pooled (0.806) is below target-only (0.815): adding the source hurts once there is
   enough target data (hypothesis H3).
3. **The ceiling is about 0.81-0.84 AUC** with these 5-8 non-lab features, in both
   countries. Transfer can't beat what the features allow.
4. **XGBoost needs more data.** With 50 target labels, XGBoost target-only does not
   split at all (AUC 0.50). Logistic regression is the stronger small-data baseline;
   warm-starting XGBoost from the source avoids the collapse.
5. **US → Korea is an easy pair.** Source-only is already within 0.01 of the
   full-target model. A low-resource target with a different population and survey
   (Bangladesh STEPS/DHS) is where the methods should be tested.

## Next steps

- Add the real target (Bangladesh STEPS 2018 / BDHS 2017-18) once the data arrive.
- Multi-source (US + Korea) vs single-source transfer.
- Calibration and recalibration for source models (Brier already recorded).
- Survey weights are ignored in training and evaluation; decide whether to use them.
