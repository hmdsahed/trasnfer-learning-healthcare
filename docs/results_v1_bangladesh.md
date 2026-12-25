# Results v1: US and Korea → Bangladesh (low-resource target)

> **Correction, 25 Dec 2026: treat the results at 50 to 1,000 labels as provisional.** The label
> budgets here were drawn stratified by the label, so even 50 people had exactly the target's
> share of cases. A real clinic would not have that. It makes low-label results look better and
> steadier than they are, most of all for recalibration. Results with no target labels or with
> all of them are not affected. Budgets are now drawn at random; rerun with
> `notebooks/06_random_label_budgets.ipynb`. To reproduce the numbers below, use
> `--budget-sampling stratified`.

Aggregate results only. No person-level data from any survey is in this repository.

## Setup

- Target: Bangladesh DHS 2017-18 adult biomarker module, 11,922 adults aged 18-69
  (`src/data/bdhs.py`, details in `docs/feature_dictionary.md`). Diabetes 10.2%,
  hypertension 25.8%.
- Sources: NHANES 2011-2018 (US), KNHANES 2016-2024 (Korea), and both stacked.
- Features: the core tier **without smoking**, which Bangladesh did not collect (the
  runner drops features that are empty in the target, for every strategy, so source
  models use the same inputs). Diabetes: age, sex, BMI, education, SBP, DBP, BP medicine.
  Hypertension: age, sex, BMI, education, diagnosed diabetes.
- Same protocol as v0: one 70/30 adaptation/test split of Bangladesh per seed, nested
  label budgets from the adaptation part only (50, 100, 250, 500, 1000 people, 5%, 20%,
  100%), Youden threshold from out-of-fold training predictions, 5 seeds.
- Reproduce: `notebooks/04_bangladesh_transfer.ipynb`, or
  `python -m src.experiments.run_baselines --source <us.csv> [<kr.csv>] --target <bd.csv> --task dm ...`

![AUC vs number of Bangladesh labels](figures/auc_vs_budget_bangladesh_v1.png)

## Test ROC-AUC (mean of 5 seeds)

Logistic regression unless marked XGB. "All" = the whole adaptation part (7,790 people
for diabetes, 8,341 for hypertension).

**Diabetes**

| Source | source only (0 labels) | target only, 50 | pooled, 50 | XGB warm start, 50 | target only, 250 | pooled, 250 | target only, all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| US | 0.655 | 0.567 | 0.664 | 0.666 | 0.642 | 0.675 | 0.689 |
| Korea | 0.662 | 0.567 | 0.645 | 0.677 | 0.642 | 0.674 | 0.689 |
| US + Korea | 0.658 | 0.567 | 0.651 | 0.678 | 0.642 | 0.675 | 0.689 |

**Hypertension**

| Source | source only (0 labels) | target only, 50 | pooled, 50 | XGB warm start, 50 | target only, 250 | pooled, 250 | target only, all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| US | 0.732 | 0.722 | 0.727 | 0.713 | 0.746 | 0.732 | 0.753 |
| Korea | 0.740 | 0.722 | 0.733 | 0.734 | 0.746 | 0.741 | 0.753 |
| US + Korea | 0.733 | 0.722 | 0.729 | 0.733 | 0.746 | 0.736 | 0.753 |

Standard deviations are in each run's `summary.csv`. Target-only with 50-100 labels is
very unstable (diabetes AUC sd 0.11 at 100 labels); pooled and warm start are within
about 0.03.

## What this shows

1. **Bangladesh is much harder than the US/Korea pair.** With every Bangladesh label
   the best AUC is 0.69 for diabetes and 0.75 for hypertension, against 0.81-0.84 in
   v0. Fewer features (no smoking, no waist, no activity) and a leaner population
   (median BMI 22) both play a part.
2. **For diabetes, the source countries clearly help below about 500 labels.** With 50
   Bangladesh labels, target-only gets 0.57 while source-only already gets 0.66 and XGB
   warm start from US + Korea gets 0.68. Target-only only catches up at about 500 labels.
3. **For hypertension, transfer helps only at 50-100 labels, and only a little**
   (+0.01). From 250 labels on, target-only wins and pooling is slightly negative.
4. **Korea is a better source than the US** for both tasks (source-only 0.662 vs 0.655
   and 0.740 vs 0.732), perhaps because Korean adults are closer in body size (a guess,
   not tested). Stacking both
   sources is no better than Korea alone.
5. **Pooled logistic regression plateaus** at the source's level (about 0.676 for
   diabetes) even with all Bangladesh labels, because each domain gets equal weight.
   A weight that shifts towards the target as labels grow is an obvious next method.
6. **Source-only models are miscalibrated for Bangladesh**: with a threshold chosen on
   the source, sensitivity drops to 0.37-0.42. Recalibrating the threshold with a few
   target labels is cheap and should be part of every transfer method.

## Caveats

- Unweighted metrics; survey weights are not used in training or evaluation yet.
- No tuning; same fixed model settings as v0.
- DHS glucose is a single finger-prick measurement, NHANES and KNHANES use venous lab
  assays, so the diabetes label is noisier in Bangladesh.
