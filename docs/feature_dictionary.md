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

## NHANES implementation notes (`src/data/nhanes.py`)

- Population: examined in the MEC (RIDSTATR = 2), age 18-69, not pregnant (RIDEXPRG != 1).
- `education`: DMDEDUC2 is asked only of ages 20+, so 18-19 year olds have missing
  education. "Less than 9th grade" maps to primary (NHANES has no "no schooling" code).
- `sbp`, `dbp`: mean of readings 2-4 where present, else reading 1. Diastolic 0 is
  treated as missing.
- `bp_med`: BPQ050A, with BPQ020 = 2 or BPQ040A = 2 meaning "not on medicine".
- `diabetes_diagnosed`: DIQ010 = 1. Borderline (3) counts as not diagnosed.
- `alcohol_current`: drank at least monthly in the past 12 months. The question changed
  in 2017-18 (ALQ121) from 2011-16 (ALQ120Q/U); STEPS asks about the past 30 days.
- `physical_activity_met_min`: GPAQ scoring, MET 8 vigorous, 4 moderate and transport.
  Any domain with refused/don't know makes the total missing.
- `dm_label`: defined only for the fasting subsample (WTSAF2YR > 0, met the 8-24 h
  fast), for positives and negatives alike, so it is comparable with STEPS/DHS fasting
  glucose. An earlier version also labelled diagnosed people outside the subsample,
  which pushed prevalence to 24-30% (selection bias); fixed. Use `fasting_weight` for
  weighted estimates. First real run: 8,160 labelled, 15.8% unweighted, 10-14%
  weighted by cycle.
- `dm_label_a1c`: sensitivity label for nearly everyone examined (HbA1c >= 6.5% or
  fasting glucose >= 126 or diagnosed or on medication). STEPS and DHS have no HbA1c,
  so it is for NHANES-only analyses.
- `physical_activity_met_min`: set to missing when total activity exceeds 16 h/day
  (GPAQ cleaning rule).
- `survey_weight` = WTMEC2YR / number of cycles combined.
- To verify against real data: glucose comparability across 2011-2018 cycles, and that
  the PAQ variable names are unchanged in 2011-2016.

## KNHANES (South Korea) implementation notes (`src/data/knhanes.py`)

Checked against the real 2016-2024 files (HN16_ALL to HN24_ALL, SAS): every variable
below exists in all nine years with the same codes. `python -m src.data.knhanes --check`
repeats this check on any new year.

| Feature | KNHANES variable | Coding used | Difference from NHANES |
| --- | --- | --- | --- |
| age, sex | age, sex | sex 1 male, 2 female | none |
| education | edu (recoded education) | 1 elementary or less -> 1, 2 middle -> 2, 3 high -> 2, 4 college+ -> 3 | Korean school system; "middle school" grouped with secondary |
| bmi, height, weight, waist | HE_BMI, HE_ht, HE_wt, HE_wc | as measured | none expected |
| sbp, dbp | HE_sbp, HE_dbp | final BP = mean of 2nd and 3rd readings | same averaging |
| bp_med | DI1_2 | 1-4 taking (daily to < 15 days a month) -> 1; 5 not taking, 8 not applicable (no diagnosis) -> 0; 9 -> missing | NHANES asks yes/no; KNHANES asks frequency |
| diabetes_diagnosed | DE1_dg | 0/1; 8 (not applicable, age 18) and 9 -> missing | 18-year-olds get the youth questionnaire, so their diagnosis is missing |
| dm medication | DE1_31 insulin, DE1_32 oral | 1 = yes; 8 = not diagnosed | none |
| current_smoker | BS3_1 | 1 daily, 2 sometimes -> 1; 3 former, 8 never -> 0; 9 -> missing | same concept (cigarettes) |
| alcohol_current | BD1_11 | 3-6 (monthly or more) -> 1; 1, 2, 8 (never drank) -> 0; 9 -> missing | same definition as NHANES |
| physical_activity_met_min | BE3_71-74 vigorous work (8), BE3_75-78 vigorous leisure (8), BE3_81-84 moderate work (4), BE3_85-88 moderate leisure (4), BE3_91-94 transport (4) | GPAQ: days x (hours x 60 + minutes) x MET | KNHANES uses GPAQ; NHANES uses GPAQ-style items |
| fasting glucose | HE_glu, valid if HE_fst >= 8 h | mg/dL | NHANES fasts only a subsample; in KNHANES about 95% get `dm_label` |
| HbA1c | HE_HbA1c | % | none |
| pregnancy exclusion | HE_prg | 1 = pregnant now | (LW_pr is "ever pregnant", not used) |
| weights | wt_itvex, kstrata, psu | weight / number of years | no separate fasting weight; `fasting_weight` = survey weight for fasted people |

The label rules are shared code (`src/harmonization/labels.py`), so both datasets use
exactly the same definitions.

First real run (2016-2024): 43,497 adults aged 18-69, `dm_label` for 41,087,
`htn_label` for 43,044. Diabetes 9-13% unweighted (8-12% weighted), hypertension
25-28% (22-25% weighted), both rising slightly over time.

## Bangladesh DHS 2017-18 implementation notes (`src/data/bdhs.py`)

Checked against the real Household Member Recode (`BDPR7RFL.DTA`): variable labels,
value labels and the distribution of every code.

**Who was measured.** DHS picked about one in four households for the adult biomarker
module (`shelig` = 1; 5,198 of 19,457 households). Every member aged 18+ in those
households was eligible (14,706 people, the only rows with `sb310` filled). 13,134
agreed to BP measurement (`sb310` = 1). The loader keeps them, then ages 18-69 and
not pregnant: **11,922 adults**. Glucose was measured in the same people; it counts as
fasting only if they had not eaten for 8+ hours (`sb334h` = 1; 97%).

| Feature | DHS variable | Coding used | Difference from NHANES / KNHANES |
| --- | --- | --- | --- |
| age, sex | hv105, hv104 | sex 1 male, 2 female | none |
| education | sb306 | 0 none, 1 primary, 2 secondary, 3 higher | same 4 levels |
| bmi, height, weight | sbbm (/100), sb304d (/10), sb304c (/10) | 9994-9998 special codes -> missing | none |
| sbp, dbp | sb315a/b, sb323a/b, sb332a/b | mean of readings 2 and 3, else reading 1; 994-996 -> missing | same averaging |
| bp_med | sb318a | 1 taking; 0 not taking; never told high BP (sb317b = 0) or BP never checked (sb316 = 0) -> 0 | same concept |
| diabetes_diagnosed | sb326b | 0/1; glucose never measured (sb325 = 0) or never heard of diabetes (sb324 = 0) -> 0 | same concept |
| dm medication | sb327a | 1 = taking | insulin and pills in one question |
| fasting glucose | sb335b | mmol/L x 10 -> mg/dL (x 18.016); 994-996 -> missing; valid if sb334h = 1 | finger-prick point-of-care meter (variable labelled "plasma blood glucose"), not a venous lab assay |
| current_smoker | none | missing | **not collected**: `sb311c` is "smoked in the last 30 minutes" (a BP pre-check), and the women's tobacco items `v463*` are empty ("na") in this survey; the men's recode was not used |
| waist, activity, alcohol | none | missing | not collected |
| HbA1c | none | missing | not collected (`dm_label_a1c` equals `dm_label`) |
| pregnancy exclusion | sb304b, sb3prg | 1 = pregnant | none |
| weights | hv005 (/1e6), hv021 PSU, hv022 strata | household weight | DHS gives no separate biomarker weight in the PR file |

First real run: 11,922 adults; `dm_label` for 11,129 (diabetes 10.2%, weighted 10.3%),
`htn_label` for 11,916 (hypertension 25.8%, weighted 25.1%). In people aged 35+:
diabetes 14.1%, hypertension 37.2%. Not yet compared with the DHS final report (which also includes ages 70+ and uses survey weights).

## India NFHS-5 (DHS 2019-21) implementation notes (`src/data/nfhs5.py`)

Checked against the real Household Member Recode (`IAPR7EFL.DTA`).

**Who was measured.** BP and glucose were measured for every household member aged 15+
(about 2 million people). Height and weight, and so BMI, exist only for women aged 15-49
and for men aged 15-54 in the male subsample. Because BMI is a core feature, the loader
keeps adults 18-69 **with a measured BMI** who are not pregnant: **699,229 adults, 87%
women, aged 18-49 (women) or 18-54 (men)**. Older adults are not represented.

| Feature | NFHS-5 variable | Coding used | Difference from the other surveys |
| --- | --- | --- | --- |
| age, sex | hv105, hv104 | 1 male, 2 female; 3 (transgender, 183 people) excluded | none |
| education | hv106 | 0 none, 1 primary, 2 secondary, 3 higher; 8 -> missing | same 4 levels |
| bmi, height, weight | ha40/hb40 (/100), ha3/hb3, ha2/hb2 (/10) | 9994-9998 -> missing | women 15-49 and male subsample only |
| sbp, dbp | shb18, shb25, shb29 (s/d) | mean of readings 2 and 3, else reading 1; 994-996 and 0 -> missing | same averaging |
| bp_med | shb21 | 1 taking; 0 not; never told high BP (shb20 = 0) or never checked (shb19 = 0) -> 0 | "told on two or more occasions" |
| diabetes_diagnosed | shb56 | 0/1; glucose never checked (shb55 = 0) -> 0 | "told on two or more occasions" |
| dm medication | shb57 | 1 = taking | none |
| fasting glucose | shb74 (mg/dL; 995-998 special codes) | valid only if shb53 (last ate) and shb54 (last drank other than water) are both 8+ hours | **random test**: only 1.4% (9,987) had fasted, a self-selected group |
| current_smoker | not mapped | missing | sh25 "smokes or uses tobacco" includes chewing tobacco |
| alcohol_current | sh26 | "drinks alcohol" 0/1 | not "monthly or more" |
| pregnancy exclusion | ha54 | 1 = pregnant | none |
| weights | hv005 (/1e6), hv021 PSU, hv023 strata | national household weight | |

First real run: 699,229 adults; `htn_label` for 697,229 (hypertension 14.2%, weighted
13.8%; low because the sample is young and mostly female); `dm_label` for 9,900 fasted
people (diabetes 10.6%, weighted 11.5%).
