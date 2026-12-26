# Results v5: adapting foreign models with only a published report (Bangladesh)

**Status, 26 Dec 2026.** The method passed the rule written before the test
([rule](report_only_pass_rule.md)): 3 of 4 settings, 3 needed. The fourth missed by 0.0002, so
this is a narrow pass. The novelty is **not settled**: two recent papers are close (see below).
Scaled Brier, higher is better. Aggregate results only, 50 splits, logistic regression.

| Report on | Method | Best model from the report alone | Foreign models, overall rate matched | Local model, ~4,000 records | Passes |
| --- | --- | --- | --- | --- | --- |
| Diabetes, 500 people | **0.046** | 0.032 | 0.015 | 0.057 | yes |
| Diabetes, ~4,000 people | **0.059** | 0.048 | 0.016 | 0.057 | yes |
| Hypertension, 500 people | **0.149** | 0.143 | 0.125 | 0.163 | yes |
| Hypertension, ~4,000 people | **0.158** | 0.153 | 0.128 | 0.163 | no: +0.0048, 0.005 needed |

No Bangladesh record is used by the method, only group shares and rates.

## The method

1. Build people whose group shares follow the report, with input correlations from a source country.
2. Correct a foreign model a little, so that its average risks agree with the reported rates.
3. Keep the foreign model's effect for inputs the report does not describe.
4. Average over source countries, and mix 70/30 with a model made from the report alone.

## Attempts to break it (20 splits, whole villages kept together)

| Question | Gain over the best report-only model |
| --- | --- |
| Hypertension report of 200 / 500 / 1,000 / ~4,000 people | 0.018 / 0.007 / 0.006 / 0.005 |
| Diabetes report of 200 / 500 / 1,000 / ~4,000 people | 0.028 / 0.016 / 0.012 / 0.011 |
| Hypertension rates [really printed in a paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8235611) | 0.004 (0.160 against 0.156) |
| **Only age, sex, BMI and education as inputs**, hypertension 500 / ~4,000 | 0.001 / 0.000 |
| **The same**, diabetes 500 / ~4,000 | 0.006 / 0.000 |

**Where the gain comes from.** In Bangladesh it comes almost only from inputs the report does not
describe: blood pressure for diabetes and diagnosed diabetes for hypertension. The report cannot
say how they act; the foreign model can. For the inputs in the report, the foreign model
adds almost nothing there. With Korea, the US and India as targets it usually adds more.

## Close papers

- Zhang and Rothenhäusler, [Summary-powered prediction under distribution shift](https://arxiv.org/abs/2609.30908)
  (Sept 2026). Updates a source model with target subgroup means and no target records. It also
  uses the mean of each input within each subgroup, which survey reports usually do not print. **It must
  be a rival in the paper.** A rough version we wrote for one-way reports was unstable, which is
  not a fair test of their method.
- [Developing accurate risk prediction models using biased electronic health record data](https://arxiv.org/abs/2612.08273)
  (Dec 2026). Adds a new predictor using target summaries and synthetic target people, but starts
  from a base model that is already calibrated in the target.

What still looks different here: a distant country, only one-way rates and shares, inputs the report
does not cover, and no calibrated local model. This was a short search, not a systematic review.

## Limits

- One target survey. The report and the test people come from the same survey; a report from
  another survey, such as Bangladesh 2022, is the needed next test.
- About 60 variants were compared on other countries before the method was frozen. On Bangladesh this
  version was run once; the earlier methods run there are listed in the rule.
- The 50 splits reuse the same people, so winning most splits is not a significance test.
