# Feature dictionary (draft)

Checked on 13 Dec 2026 against: NHANES public-use codebooks (2015-16 cycle as reference),
the Bangladesh DHS 2017-18 adult biomarker file (`RECH7`) and the Bangladesh STEPS 2018
data dictionary. Other STEPS and DHS surveys follow the same instruments, but every
survey must be re-checked when downloaded. "verify" marks items not yet confirmed.

## Tiers

- **Core tier (main experiments):** present in NHANES, STEPS and DHS, so any survey can
  be a source or target.
- **Extended tier (ablation):** present in NHANES and STEPS only. Usable when the target is
  a STEPS survey; not usable with DHS sources or a DHS target.

Pre-screening rule: no feature may need a blood test. Glucose, HbA1c and cholesterol are
therefore excluded as predictors.

## Core tier

| Feature | Standard coding | NHANES | STEPS (Bangladesh 2018) | DHS (Bangladesh 2017-18, RECH7) | Diabetes task | Hypertension task |
| --- | --- | --- | --- | --- | --- | --- |
| age | years, restricted to 18-69 | RIDAGEYR (DEMO) | age | household roster age (merge) | yes | yes |
| sex | 0 female, 1 male | RIAGENDR (DEMO) | sex | household roster sex (merge) | yes | yes |
| bmi | kg/m^2 from measured height and weight | BMXBMI (BMX) | m11, m12 | sbbm (sb304c, sb304d) | yes | yes |
| education | 0 none, 1 primary, 2 secondary, 3 higher | DMDEDUC2 (DEMO), map US levels | c5 | sb306 | yes | yes |
| current_smoker | 0/1, smoked tobacco | SMQ020 + SMQ040 (SMQ) | t1 | sb311c | yes | yes |
| sbp, dbp | mmHg, mean of 2nd and 3rd readings | BPXSY2-3, BPXDI2-3 (BPX) | m5a/b, m6a/b | sb323a/b, sb332a/b | yes | **no, label** |
| bp_med | 0/1 | BPQ050A (BPQ) | m7 / h3 verify | sb318a | yes | **no, label** |
| diabetes_status | 0/1, from the diabetes label | from DIQ + GLU | from h7a, h8, b5 | from sb327a, sb335b | **no, label** | optional, verify use |

Diabetes task: **8 features** (age, sex, bmi, education, current_smoker, sbp, dbp, bp_med).
Hypertension task: **5 features**, or 6 with diabetes_status.

## Extended tier (NHANES + STEPS)

| Feature | Standard coding | NHANES | STEPS | DHS | Note |
| --- | --- | --- | --- | --- | --- |
| waist_cm | cm | BMXWAIST | m14 | not in BDHS 2017-18; NFHS-5 for women 15-49 / men 15-54 only | |
| physical_activity | MET-min/week, GPAQ scoring | PAQ (GPAQ-style items, 2007-2018 cycles; verify 2021-23) | p1-p15 | not collected | |
| alcohol_current | 0/1, past 30 days | ALQ, verify item per cycle | a5 | not in BDHS 2017-18 | Very low prevalence in Bangladesh |

Adds up to **3 features**: 11 for diabetes, 8-9 for hypertension.

## Considered and excluded

| Feature | Reason |
| --- | --- |
| urban/rural | Not in NHANES public files (geography below national level is restricted). Present in STEPS (`urbanrural`) and DHS (household file). Keep as metadata for domain analysis, not as a predictor |
| family history of diabetes | NHANES only (MCQ300C); not found in Bangladesh STEPS 2018 or BDHS RECH7. NHANES has no family history of hypertension |
| fruit/vegetable servings | STEPS (d1-d4) only; NHANES uses 24-hour dietary recall, not comparable |
| total cholesterol | Needs a blood test, which breaks the pre-screening rule. Could be a sensitivity analysis |
| smokeless tobacco | Important in South Asia (STEPS t12); NHANES and DHS coverage differs, verify |

## Metadata kept on every row (not predictors)

`dataset_id`, `country_id`, `survey_year`, `survey_weight`, `urban` (where available),
`label_source_dm`, `label_source_htn`.
