# Learned updating (proposed method, under test)

**Status, 26 Dec 2026: stopped.** It passed in 5 of 16 Bangladesh settings and needed 12. Averaged over all
settings it scored 0.064 and 0.070 with 50 and 100 labels; fixed shrinkage with strength 0.5 scored
0.064 and 0.072. What comes next is in `docs/problem_search.md`. The text below was written before that test.

## Idea

Keep the foreign model and correct its logit with an intercept and a slope fitted on the few
local labels. Hold the correction back by how much regions *inside* the source countries differ
from each other, and let the local labels loosen it if the new country is further away. Code:
`src/transfer/learned_update.py`.

Regions are survey strata within a survey round, which every table already has: district by
urban/rural in India, region-based strata in Korea and Bangladesh, masked strata in the US.

## Check on real India data (hypertension, logistic regression)

Scaled Brier, higher is better. 8 random splits per target state, so small differences mean little.

| Strategy | Uttar Pradesh to 9 states: 50 / 100 / 250 labels | Rest of India to 4 states: 50 / 100 / 250 labels |
| --- | --- | --- |
| Source model as it is (0 labels) | 0.082 | 0.093 |
| Recalibrate, intercept | 0.061 / 0.078 / 0.082 | 0.082 / 0.090 / 0.097 |
| Recalibrate, intercept and slope | 0.032 / 0.067 / 0.079 | 0.057 / 0.078 / 0.092 |
| Pooled | 0.050 / 0.071 / 0.083 | 0.069 / 0.083 / 0.095 |
| Train locally | -0.037 / 0.022 / 0.062 | 0.003 / 0.039 / 0.078 |
| Fixed shrinkage, sd 0.25 | 0.081 / 0.083 / 0.084 | 0.094 / 0.094 / 0.097 |
| Learned prior, no loosening | 0.083 / 0.084 / 0.084 | 0.094 / 0.094 / 0.097 |
| **Learned updating** | 0.075 / 0.081 / 0.083 | 0.086 / 0.090 / 0.096 |

## What this shows

1. The learned prior does as well as the best hand-set strength, without having to guess it.
2. The loosening step costs accuracy inside one country, where it is not needed. It is meant for a
   distant country. If it does not pay off in Bangladesh, it should be dropped or made more cautious.
3. With 50 to 100 labels, the source model as it is stays hard to beat inside one country.

## Pass rule for the Bangladesh test (fixed before the results)

With 50 and 100 labels, learned updating beats the best current strategy and is at least as good as
the best fixed shrinkage, in at least 12 of 16 settings (4 sources, 2 diseases, 2 label counts).
