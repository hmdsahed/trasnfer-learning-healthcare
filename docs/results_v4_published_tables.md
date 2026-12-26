# Results v4: adapting a foreign model with published tables (Bangladesh)

**Status, 26 Dec 2026.** Notebook 8 passed its rule in 8 of 8 settings (6 needed). The follow-up
checks below confirm the gain is real, but show that **most of it comes from the tables, not from
the foreign model**. Scaled Brier, higher is better. Aggregate results only.

## Notebook 8 (50 splits, average of four sources)

| What is used from Bangladesh | Hypertension | Diabetes |
| --- | --- | --- |
| Overall prevalence only | 0.125 | 0.008 |
| 100 labels, fixed shrinkage 0.5 | 0.122 | 0.016 |
| 250 labels, fixed shrinkage 0.5 | 0.129 | 0.030 |
| **All tables** | **0.164** | **0.057** |
| Local model trained on about 4,000 people | 0.163 | 0.057 |

## Checks (Korea and US as sources, 12 to 20 splits)

| Question | Hypertension (Korea / US) | Diabetes (Korea / US) |
| --- | --- | --- |
| Table people, people without outcomes and test people overlap? | No, none in any split | No |
| Same gain when whole villages or blocks are kept together? | Yes: 0.164 / 0.164 | Yes: 0.052 / 0.052 |
| Coarser rows as in a published paper, rounded to 0.1% | 0.159 / 0.162 | 0.056 / 0.057 |
| **Same tables, no foreign model at all** (simple model of age, sex, BMI, education) | 0.152 | 0.043 |
| The same with curves for age and BMI | 0.155 | 0.049 |
| Report with 500 people: with foreign model | 0.146 / 0.149 | 0.040 / 0.039 |
| Report with 500 people: no foreign model | 0.144 | 0.029 |
| **No Bangladesh inputs either**, only the report | 0.117 / 0.140 | 0.042 / 0.040 |
| Numbers printed in [a published paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8235611) (hypertension) | 0.159 / 0.161 | not tried |

## What this means

1. Tables can stand in for the survey's own patient records: same score as a local model.
2. The overall prevalence was too weak a rival. The right one is a **simple model fitted from the
   tables alone**. Against it the foreign model adds 0.004 to 0.010 for hypertension and 0.007 to
   0.014 for diabetes with a full-size report.
3. The clearest room left is when a country has **only a report**: no local inputs. The score
   then falls to 0.117 to 0.140 for hypertension. Small reports are the second case.

## Limits

- The published numbers come from the same survey as the test people, so that row is slightly
  optimistic. A fair test needs a report from another survey.
- One target country, logistic regression, and features the tables happen to cover. Blood pressure,
  used for diabetes, is not in the tables; only the foreign model brings it.
- "No local inputs" was a first attempt: source people reweighted to the group shares in the report.
