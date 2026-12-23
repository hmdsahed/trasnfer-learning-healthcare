# Results v3: India as a source; TabPFN (Bangladesh target)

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

## TabPFN

The code is ready (`--models tabpfn`; `src/models/baselines.py`), but the model could
not be run here. It downloads its weights from Hugging Face, which this build
environment cannot reach. **It runs in Colab via `notebooks/05_india_and_tabpfn.ipynb`
(T4 GPU).** It runs locally inside Colab with no hosted API, so no survey rows leave
the session.

- Licence: the `tabpfn` package is Apache-2.0. The default TabPFN v2 checkpoint
  downloads without a licence prompt. Newer checkpoints (v2.5 and later) are gated
  behind a licence acceptance; set `TABPFN_VERSION` to use them.
- Size: v2 takes at most 10,000 training rows, so Korea is subsampled for
  `source_only`, `pooled` and recalibration (stratified, seeded).
- Setup: Korea as source (the best in v1); strategies target-only, source-only,
  pooled and intercept-and-slope recalibration; budgets 50-1,000; 5 seeds.

Results will be added here once the Colab run is done.

## Caveats

- India's sample is young and mostly female (BMI measured only for women 15-49 and men
  15-54), unlike Bangladesh (18-69, both sexes).
- Unweighted; split by person, not survey cluster.
