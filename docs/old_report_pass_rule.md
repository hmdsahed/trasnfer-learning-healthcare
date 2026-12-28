# Old report plus a few tested people: rule for the Bangladesh test

**Written on 26 Dec 2026, before the frozen method was run on Bangladesh.**

- **Setting:** the printed 2022 report ([hypertension](https://pmc.ncbi.nlm.nih.gov/articles/PMC13809506),
  [diabetes](https://pmc.ncbi.nlm.nih.gov/articles/PMC12487037/)), US, Korean and Indian models, and
  50, 100 or 250 tested people from the 2017-18 survey. The report is from the wrong year.
- **Test:** 100 splits, whole villages kept together, 40% test people. Two diseases and three
  numbers of tested people give six settings.
- **Rivals, each with the same tested people:** (1) a model made from the report alone; (2) foreign
  models without the report. Each is corrected in level and spread with five strengths of
  correction, and the best strength is picked after seeing the scores, which favours the rival.
- **Pass:** scaled Brier at least 0.005 above both rivals, and not below the uncorrected method
  with no tested people, in at least 5 of 6 settings.
- **Also shown:** the same starting point with only level and spread corrected. The method is
  only worth its extra parts if it beats this too.

## Honest limits, known now

- **This is not a blind test.** A first look with an almost identical method was already run on these
  data (`results_v5_report_only.md`), and it scored about 0.01 above both rivals.
  A blind test needs the 2022 survey records.
- 38 versions were compared on 28 cases: US and Korean reports 6 to 8 years old, reports with another
  definition of the disease, and Indian reports from another state. Averaged over kinds of case and 50 to 500 people:
  this method 0.168, only level and spread 0.168, foreign models without the report 0.160,
  the report alone 0.144. **The parts that learn whom to trust added almost nothing there.**
