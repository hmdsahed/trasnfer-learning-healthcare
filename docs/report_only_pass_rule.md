# Published-report method: rule for the Bangladesh test

**Written on 26 Dec 2026, before this method was run on Bangladesh.** The commit that adds this
file also holds the frozen method (`src/transfer/report_only.py`) and its test.

- **Setting:** only a report on Bangladesh is available: group shares and disease rates by sex,
  6 age bands, 3 BMI classes and 4 education levels, rounded to 0.1%. No individual record is used,
  with or without outcomes. Sources: US, Korea and India, combined ("all").
- **Test:** 50 splits; 30% test people; the report is made from other people. Two diseases and two
  report sizes (500 people and about 4,000) give four settings.
- **Fair rivals:** (1) the best of three models made from the report alone, picked after seeing the
  scores, which favours the rival; (2) foreign models shifted to the overall rate.
- **Pass:** scaled Brier at least 0.005 above **both** rivals in at least **3 of 4** settings.
- **Fail:** anything else. The method is then not tuned on Bangladesh; the research question changes.

## What was tried before freezing

About 60 variants on Korea, the US, India and 20 Indian states as targets. They varied the size of
the allowed correction, its curves, the way target people are built, uncertainty weighting, blood
pressure matched to reported hypertension rates, and the mix with the tables-only model.
Average gain of the frozen version there (14 settings, equal weight): 0.015 over the best
tables-only model and 0.007 over the overall-rate shift. In these 14 settings it passed both
margins in 5, so it is not a safe bet.

Two things weaken this as a blind test. Earlier, different methods were already tested on the same
Bangladesh survey, so we knew that tables help there. A first attempt at this setting, reweighted
source people, was also run on it (0.117 to 0.140 for hypertension, about 0.04 for diabetes).
