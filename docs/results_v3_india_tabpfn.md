# Results v3: India as a source; TabPFN (Bangladesh target)

> **Correction, 25 Dec 2026: treat the results at 50 to 1,000 labels as provisional.** The label
> budgets here were drawn stratified by the label, so even 50 people had exactly the target's
> share of cases. A real clinic would not have that. It makes low-label results look better and
> steadier than they are, most of all for recalibration. Results with no target labels or with
> all of them are not affected. Budgets are now drawn at random; rerun with
> `notebooks/06_random_label_budgets.ipynb`. To reproduce the numbers below, use
> `--budget-sampling stratified`.

Aggregate results only. No person-level data is in this repository.

## Why

HMD asked whether more data or deep learning would raise accuracy. Two tests that fit
the thesis story:

1. **India (NFHS-5, 2019-21) as a source.** It is closer to Bangladesh than the US or
   Korea. Is a *nearer* source better than a *richer* one?
2. **TabPFN**, a pretrained transformer for small tables, which beat other models
   below about 200 labels in a DHS anemia study (Brima 2026).

Same Bangladesh splits, label budgets and 5 seeds as v1 and v2.

## India: data

`src/data/nfhs5.py`; details in `docs/feature_dictionary.md`. 699,229 adults with a
measured BMI (87% women; women 18-49, men 18-54), hypertension 14.2%. Glucose was a
random test, so the diabetes label exists only for the 9,900 people who had fasted 8+
hours (10.6%), a small self-selected group: **the hypertension comparison is the clean
one.** Each source is capped at 50,000 labelled people per country
(`--max-source-rows 50000`, stratified, the same sample for every seed).

## India: results (logistic regression, mean of 5 splits)

**Hypertension.** Scaled Brier: 0 = always predicting the prevalence; higher is better.

| Source | AUC, foreign model as is | Scaled Brier, as is | O/E, as is | Pooled, 100 labels (AUC / Brier) | Pooled, all labels (AUC / Brier) |
| --- | --- | --- | --- | --- | --- |
| US | 0.732 | 0.057 | 1.72 | 0.730 / 0.117 | 0.734 / 0.123 |
| Korea | 0.740 | 0.075 | 1.67 | 0.735 / 0.125 | 0.742 / 0.136 |
| **India** | 0.733 | **0.119** | **1.19** | **0.739 / 0.126** | **0.748 / 0.146** |
| US + Korea + India | 0.731 | 0.101 | 1.36 | 0.737 / 0.125 | 0.742 / 0.135 |
| Bangladesh only (local) | | | | 0.726 / 0.113 | 0.753 / 0.158 |

**Diabetes** (India label from 9,900 fasted people only):

| Source | AUC, as is | Scaled Brier, as is | O/E, as is | Pooled, 50 labels (AUC / Brier) | Pooled, 1,000 labels (AUC / Brier) |
| --- | --- | --- | --- | --- | --- |
| US | 0.655 | 0.001 | 1.15 | 0.664 / 0.022 | 0.676 / 0.037 |
| Korea | 0.662 | 0.007 | 1.74 | 0.645 / 0.006 | 0.677 / 0.037 |
| **India** | **0.672** | -0.096 | **0.60** | 0.617 / -0.033 | **0.684 / 0.042** |
| US + Korea + India | 0.648 | 0.005 | 1.02 | 0.649 / 0.014 | 0.678 / 0.040 |
| Bangladesh only (local) | | | | 0.567 / -0.095 | 0.678 / 0.039 |

## What this shows

1. **A nearer source is better calibrated, not better at ranking.** For hypertension
   the Indian model used as it is predicts much closer to Bangladesh's real level
   (O/E 1.19 against 1.7 for the US and Korea). Its scaled Brier with **zero**
   Bangladesh labels (0.119) beats local training with 100 labels (0.113). But its AUC
   (0.733) is no better than Korea's (0.740).
2. **India is the best source to pool with for hypertension from 100 labels on** (at 50
   labels Korea is slightly better). At
   all labels it nearly matches local training (AUC 0.748 against 0.753).
3. **For diabetes, India ranks best but over-predicts.** Its model as is has the highest
   AUC of any source (0.672), but predicts about 1.7 times too many cases. This is
   probably because its fasted group is not typical. Below 250 labels, India is the
   worst source to pool with. At 1,000 labels, pooling with India slightly beats local
   training (AUC 0.684 against 0.678). Treat this with care given the label.
4. **Adding India to US + Korea changes little.** More countries in one pool did not
   help, as with US + Korea in v1. Choosing the source matters more than adding sources.
5. **The ceiling did not move.** No source pushes hypertension above the AUC from local
   training (0.753) or diabetes much above 0.69. This is consistent with the limit being
   the few features per person, not the amount of data.

## TabPFN (run in Colab by HMD, T4 GPU)

The code is in `src/models/baselines.py` (`--models tabpfn`), using the TabPFN v2
checkpoint. It ran locally in Colab with no hosted API, so no survey rows left the
session. Licence: the `tabpfn` package is Apache-2.0, and the v2 checkpoint is not
gated. v2 takes at most 10,000 training rows, so Korea is subsampled for source-only,
pooled and recalibration. Source: Korea, the best source in v1. Mean of 5 splits.

The India runs in the same Colab session reproduced the numbers above exactly, which
confirms the pipeline gives the same result in both places.

**Train locally (Bangladesh labels only): TabPFN against logistic regression.**
Values are AUC / scaled Brier.

| Labels | Diabetes, logreg | Diabetes, TabPFN | Hypertension, logreg | Hypertension, TabPFN |
| --- | --- | --- | --- | --- |
| 50 | 0.567 / -0.095 | **0.585 / 0.011** | 0.722 / 0.083 | 0.724 / **0.101** |
| 100 | 0.586 / -0.089 | **0.602 / 0.017** | 0.726 / 0.113 | 0.728 / 0.112 |
| 250 | 0.642 / -0.005 | 0.647 / **0.017** | 0.746 / 0.143 | 0.746 / 0.141 |
| 500 | 0.675 / 0.033 | 0.674 / 0.031 | 0.750 / 0.153 | 0.752 / 0.154 |
| 1,000 | 0.678 / 0.039 | 0.682 / 0.040 | 0.752 / 0.156 | 0.753 / 0.157 |

**With Korea as the source (TabPFN):**

| Strategy | Diabetes, 50 labels | Diabetes, 1,000 labels | Hypertension, 50 labels | Hypertension, 1,000 labels |
| --- | --- | --- | --- | --- |
| Korea only (0 labels) | 0.671 / 0.007 | | 0.742 / 0.065 | |
| Pooled | 0.671 / 0.010 | 0.672 / 0.020 | 0.739 / 0.069 | 0.741 / 0.110 |
| Recalibrate (intercept + slope) | 0.540 / -0.001 | 0.671 / 0.037 | **0.742 / 0.137** | 0.742 / 0.143 |

What this shows:

1. **TabPFN is the better local model when labels are very few, mainly in calibration.**
   With 50-250 diabetes labels it keeps a positive scaled Brier, whereas logistic
   regression is worse than predicting the prevalence. Its AUC is higher by about
   0.02. From 500 labels the two are the same. For hypertension the gain is small
   (scaled Brier 0.101 against 0.083 at 50 labels).
2. **TabPFN does not beat transfer at small label counts.** With 50 diabetes labels,
   TabPFN on Bangladesh alone (AUC 0.585) is still far below a Korean model (0.671),
   or logistic regression pooled with Korea (0.645). Transfer still matters most below
   250 labels.
3. **Pooling inside TabPFN works badly.** In its 10,000-row context, Korea rows far
   outnumber Bangladesh rows, so the pooled model behaves like the Korean one and
   predicts 1.5-1.8 times too few cases. TabPFN gives no way to weight the two countries
   equally, as logistic regression does.
4. **The best hypertension result with 50 labels is now a recalibrated TabPFN Korea model:**
   AUC 0.742 and scaled Brier 0.137, against 0.740 and 0.133 for recalibrated logistic
   regression. The difference is small.
5. **The deep-learning question has a clear answer.** A strong pretrained model did not
   raise the ceiling (AUC about 0.69 for diabetes and 0.75 for hypertension). The limit
   is the information per person, not the model.

## Why intercept-and-slope recalibration fails for diabetes at 50-100 labels

The low, unstable AUC (0.53-0.61, sd about 0.15) is not noise spread across all splits.
In 1-2 of the 5 splits, the fitted slope is **negative**. With 50 labels there are only
about 5 diabetes cases, so the slope can come out with the wrong sign. A negative
slope reverses the source model's ranking, so the AUC in those splits is 1 minus the
usual value (about 0.34 instead of 0.66); the other splits keep the source AUC. Seen
for every source (US, Korea, India, all three) and for TabPFN.

A standard guard is to refit with the intercept only when the slope comes out zero or
negative (a ranking-preserving fallback). The results above do not use it. It is a
candidate rule for the adaptive method: never let recalibration reverse the foreign
model's ranking.

## Caveats

- India's sample is young and mostly female (BMI measured only for women 15-49 and men
  15-54), unlike Bangladesh (18-69, both sexes).
- Unweighted; split by person, not survey cluster.
