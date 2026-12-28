# Results v5: adapting foreign models with only a published report (Bangladesh)

**Status, 26 Dec 2026.** The method passed the rule written before the test
([rule](report_only_pass_rule.md)): 3 of 4 settings, 3 needed. The fourth missed by 0.0002, so
this is a narrow pass. **The second test, with a report from another survey, did not pass** (next
section). The novelty is not settled either: two recent papers are close (see below).
Scaled Brier, higher is better. Aggregate results only, 50 splits, logistic regression.

| Report on | Method | Best model from the report alone | Foreign models, overall rate matched | Local model, ~4,000 records | Passes |
| --- | --- | --- | --- | --- | --- |
| Diabetes, 500 people | **0.046** | 0.032 | 0.015 | 0.057 | yes |
| Diabetes, ~4,000 people | **0.059** | 0.048 | 0.016 | 0.057 | yes |
| Hypertension, 500 people | **0.149** | 0.143 | 0.125 | 0.163 | yes |
| Hypertension, ~4,000 people | **0.158** | 0.153 | 0.128 | 0.163 | no: +0.0048, 0.005 needed |

No Bangladesh record is used by the method, only group shares and rates.

## Second test: a report from the 2022 survey (not passed)

Rates printed in two papers on the 2022 survey, tested on all adults of the 2017-18 survey. The
[rule](report_only_pass_rule.md) was written first: at least 0.005 above every rival, for both.

| Method | Hypertension | Diabetes |
| --- | --- | --- |
| **Published-report method** | 0.113 | 0.033 |
| Best model from the report alone | 0.112 | 0.032 |
| Gain (95% interval, resampling villages) | 0.001 (-0.002 to 0.004) | 0.001 (-0.006 to 0.009) |
| Foreign models, overall rate matched | 0.074 | -0.012 |
| Entropy balancing | 0.063 | 0.019 |
| Zhang and Rothenhaeusler, own step rule | -0.131 | -0.129 |
| The same, with estimated input means | -0.047 | -0.315 |
| The same, best fixed step picked afterwards | 0.110 | 0.036 |

The wrong overall level dominates: in this test the reports are 5 points too low for hypertension
and 6 points too high for diabetes.

## Comparison with Zhang and Rothenhaeusler

Our own version of their method, written from the paper. It works as intended when source and target are
close: US 2011-16 to US 2017-18 gives 0.301 for hypertension, the same as ours, and 0.181 for
diabetes, better than ours (0.162). Across distant countries its step is far too large. Averaged over Korea, US,
India and US 2017-18 as targets, both diseases and both report sizes: ours 0.171, theirs -0.211,
theirs with input means and the best single step 0.162. Their paper warns about large shifts.
Their own code was not run.

## A possible next question: an old report plus a few tested people

Exploratory, no rule was set, 40 splits. The 2022 report is corrected with a few tested people from
the 2017-18 survey (level and slope only).

| Hypertension / diabetes | 0 | 50 | 100 | 250 | 500 people |
| --- | --- | --- | --- | --- | --- |
| Report method + tested people | 0.113 / 0.032 | 0.140 / 0.042 | **0.147 / 0.050** | 0.157 / 0.053 | 0.159 / 0.055 |
| Report-only model + tested people | 0.106 / 0.031 | 0.131 / 0.033 | 0.138 / 0.040 | 0.147 / 0.043 | 0.149 / 0.046 |
| Foreign model + tested people, no report | 0.096 / 0.017 | 0.114 / 0.000 | 0.123 / 0.021 | 0.137 / 0.031 | 0.140 / 0.035 |

A local model on 4,000 people scores 0.165 / 0.055. The report-only row uses the average of its
straight and curved versions. With an old US or Korean report on a later survey (US 2011-12 to
2017-18, Korea 2016-17 to 2023-24) the old report was still nearly right, and 50 to 100 tested
people made the result **worse** in all four cases. So a method must decide how far to trust the old report.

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

- [Learning from Label Proportions and Covariate-shifted Instances](https://arxiv.org/abs/2411.12334): needs target
  inputs. [DRUM](https://arxiv.org/abs/2605.24212) (May 2026) handles inputs missing in the target, but
  needs target records of the other inputs.

What still looks different here: a distant country, only one-way rates and shares, inputs the report
does not cover, and no calibrated local model. This was a short search, not a systematic review.

## Limits

- One target country. In the first test the report and the test people come from the same survey.
- About 60 variants were compared on other countries before the method was frozen. On Bangladesh this
  version was run once; the earlier methods run there are listed in the rule.
- The 50 splits reuse the same people, so winning most splits is not a significance test.
