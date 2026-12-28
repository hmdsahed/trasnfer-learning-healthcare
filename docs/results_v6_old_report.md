# Results v6: an old report plus a few tested people (Bangladesh)

**Status, 26 Dec 2026. Not passed: 4 of 6 settings, 5 needed** ([rule](old_report_pass_rule.md)).
The part that was meant to be new, learning how far to trust the old report, did worse than a simple
correction of level and spread in all but one setting. Scaled Brier, higher is better. 100 splits, whole villages
kept together, report of 2022, people from 2017-18. Aggregate results only.

| Disease, tested people | Method | Only level and spread corrected | Report alone + people | Foreign models + people | Passes |
| --- | --- | --- | --- | --- | --- |
| Diabetes, 50 | 0.045 | 0.045 | 0.039 | 0.017 | yes |
| Diabetes, 100 | 0.048 | 0.049 | 0.042 | 0.022 | yes |
| Diabetes, 250 | 0.053 | 0.055 | 0.046 | 0.032 | yes |
| Hypertension, 50 | 0.139 | 0.141 | 0.137 | 0.121 | no: +0.002 |
| Hypertension, 100 | 0.147 | 0.149 | 0.143 | 0.128 | no: +0.004 |
| Hypertension, 250 | 0.152 | 0.154 | 0.146 | 0.134 | yes |

A local model on about 4,000 people scores 0.056 for diabetes and 0.165 for hypertension. With no
tested people the method scores 0.033 and 0.112.

## What this means

1. **An old report is worth hundreds of tested people here.** The method with 50 people (0.139 / 0.045) scores
   above the foreign models with 500 people and no report (0.137 / 0.037).
2. **Simple corrections keep winning.** Learned updating, learned trust and evidence weighting all
   failed to beat a fixed, held-back correction of level and spread.
3. The simple correction would have met the margins in 5 of 6 settings. It was not the method named in the rule,
   so this is **not a pass**.
4. With only 4 to 7 inputs, every good method ranks people about equally (AUC near 0.75 and
   0.70). Little room is left for a new method on these data.
