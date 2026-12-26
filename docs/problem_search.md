# Looking for a problem with room for a new method

**Status, 26 Dec 2026:** learned updating did not pass its Bangladesh test (5 of 16 settings, 12
needed; fixed shrinkage did as well). Before building another method, each candidate problem was
checked for room: how far is the best simple rule from what plenty of local data would give?
Checks use the India survey with states as populations, except where Bangladesh is named.
Scaled Brier, higher is better. Aggregate results only, exploratory.

| Candidate problem | Finding | Verdict |
| --- | --- | --- |
| Adapt a foreign model with a country's **published tables**, no patient labels | Tables beat 250 local labels (below) | **Test in Bangladesh next** |
| Use more questions (wealth, urban, tobacco, alcohol, height) or a tree model | AUC 0.724 with 4 inputs, 0.724 with 9, 0.722 with trees (hypertension) | No room |
| Learn diabetes from plentiful random glucose instead of few fasting tests | AUC 0.670, against 0.677 from fasting tests | No room |
| Learn how much to trust each foreign source | Below pooling with fixed shrinkage | No room found |
| Choose which people to label | +0.001 at most (hypertension), none (diabetes) | No room |

## Published tables

One random source state, 28 target states. The "report" gives prevalence overall and by age, sex, BMI
class and education, from about 3,000 people per state (fewer in small states) who are not used otherwise.

| What is known about the target | Hypertension | Raised random glucose |
| --- | --- | --- |
| Nothing (foreign model as it is) | 0.068 | 0.019 |
| 50 / 100 / 250 labels, fixed shrinkage 0.5 | 0.065 / 0.069 / 0.073 | 0.028 / 0.032 / 0.036 |
| Overall prevalence only (**the simple rule**) | 0.079 | 0.041 |
| All tables | 0.083 | 0.043 |
| Local model trained on half of the state's people | 0.085 | 0.044 |

- Between Indian states the detailed tables add only 0.004 and 0.001 over the overall prevalence.
- Countries differ in more than overall prevalence. In notebook 7, with 1,000 Bangladesh labels,
  correcting the level alone (close to knowing the overall prevalence) averaged 0.067; correcting level and slope
  averaged 0.086. That gap is the room a method could win.
- **With small reports it failed:** for fasting diabetes in India (9 states with 400+ tested people) detailed tables
  scored below the overall prevalence alone (-0.005 against 0.006, with age crossed by sex). A real method
  must handle small and noisy tables.

## Closest work found (page summaries only, not a systematic review)

- [Singh et al., UAI 2025](https://arxiv.org/html/2411.12334): labelled source plus group averages in the
  target, on non-health data. Assumes the same outcome risk given the inputs in both places and trains on the source data.
- [Risk projection from summary statistics, 2020](https://arxiv.org/pdf/2003.01850): updates a survival model from a
  population's summary statistics.
- WHO cardiovascular risk charts are recalibrated to regions with published rates.
- Still open as far as found: only a fixed foreign model is shared, outcome risk differs between countries,
  tables overlap and are noisy, and a few labels may be added.

## Rule for going on (fixed before the results)

`notebooks/08_published_tables_bangladesh.ipynb`: all tables beat the overall prevalence by at least 0.005 on
average and beat 100 labels, in at least 6 of 8 settings. If not, this problem is dropped too.
The notebook makes the "report" from part of the survey. Published Bangladesh 2017-18
[prevalence by age, sex, education and BMI](https://pmc.ncbi.nlm.nih.gov/articles/PMC8235611) exists, so real tables can be used later.
