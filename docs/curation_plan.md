# Plan for building the curated multi-source dataset

Status: **proposal**, not yet approved by the supervisor. Items marked
*verify* need to be checked against the official codebooks once the data are downloaded.

## 1. Core idea

Build the combined dataset from **population health surveys that use standardised
instruments and measure the outcome the same way**, instead of pooling unrelated
hospital or Kaggle-style datasets. Two survey families make this realistic:

- **WHO STEPS** (STEPwise approach to NCD risk factor surveillance): the same
  questionnaire, physical measurements and fasting glucose protocol in many countries,
  including Bangladesh and many African countries.
- **DHS** (Demographic and Health Surveys): the same core questionnaire across
  countries; some rounds add blood pressure and blood glucose.

Plus **NHANES** (USA) as a large, fully public, data-rich source.

Because instruments are shared, feature definitions, units and outcome definitions can
be matched on their meaning, which addresses the main failure of the earlier
US/Bangladesh attempt (only 3 loosely matching columns).

## 2. Prediction tasks

The thesis is not limited to diabetes. The same pipeline supports two outcomes, and the
thesis can use both or keep whichever proves feasible.

**Pre-screening in adults, using only information available before a blood test or
clinical diagnosis.** Both labels are cross-sectional (current status), not future onset.

### Task A: diabetes

- **Label (same rule in every dataset):** 1 if measured fasting plasma glucose
  >= 126 mg/dL (7.0 mmol/L), **or** self-reported diagnosis by a health worker, **or**
  currently taking diabetes medication. Otherwise 0.
- Glucose and HbA1c build the label only, never predictors. This avoids the leakage
  and circularity issue noted in the handover.
- Captures diagnosed and undiagnosed diabetes.

### Task B: hypertension

- **Label:** 1 if mean measured SBP >= 140 mmHg **or** DBP >= 90 mmHg, **or** currently
  taking blood pressure medication. Otherwise 0. (A >= 130/80 variant can be a
  sensitivity analysis.)
- Measured BP and BP medication build the label, so **they must be removed from the
  feature set for this task**. Measured glucose and diabetes status can be features here
  only if they would be known at screening time: decide and document.
- Hypertension is measured in every STEPS, DHS biomarker and NHANES survey, has higher
  prevalence than diabetes (less extreme class imbalance) and gives a second check that
  findings are not specific to one disease.

## 3. Candidate datasets

| Dataset | Country | Role | Outcome measure | Access | Notes |
| --- | --- | --- | --- | --- | --- |
| NHANES (several cycles, e.g. 2011-2018, 2021-2023) | USA | Source | Fasting glucose (fasting subsample), HbA1c, DIQ questionnaire | Public domain, direct download | Merge DEMO, BMX, BPX, DIQ, SMQ, PAQ, GLU files on SEQN. Fasting glucose only in morning subsample; survey weights |
| WHO STEPS surveys, other countries (e.g. South/Southeast Asia, Africa) | Several | Source(s) | Fasting glucose, self-report, medication | WHO NCD Microdata Repository, request per survey | Same instrument as Bangladesh STEPS: best feature match. Access conditions include sharing planned publications with WHO and offering co-authorship to the survey coordinator (*verify per survey*) |
| India NFHS-5 (2019-21, DHS) | India | Source | **Random** (not fasting) glucose, self-report | DHS Program registration, biomarker terms of use | Very large. Random glucose needs a different cut-off (e.g. >= 200 mg/dL), so the label is not identical: treat as a separate, flagged source |
| Bangladesh DHS 2017-18 | Bangladesh | Target candidate | Fasting glucose, adults 18+ | DHS Program registration | Same DHS core features as NFHS-5. Sample size *verify* |
| Bangladesh STEPS 2018 | Bangladesh | Target candidate | Fasting glucose, adults 18-69 | WHO NCD Microdata Repository | Same instrument as other STEPS sources |
| African STEPS surveys (e.g. Uganda 2023) | Africa | Alternative target | Fasting glucose | WHO NCD Microdata Repository | Keeps the target country open: same pipeline, different target |
| Diabetes 130-US Hospitals | USA | **Unsuitable as source** | Every record is already a diabetic hospital encounter; outcome is readmission | UCI | Different task; drop from the diabetes-screening pipeline |
| BD1, BD2 (earlier small datasets) | Bangladesh | Benchmark only, if at all | Unclear | Mendeley / unknown | Small clinical convenience samples; BD1 already used for few-shot transfer by Babel et al. 2025 |

## 4. Common feature schema (draft)

Tier 1 (expected in all sources):

| Feature | Standard unit / coding | Note |
| --- | --- | --- |
| age | years | Restrict all datasets to a shared age range, e.g. 18-69 |
| sex | 0 = female, 1 = male | |
| bmi | kg/m^2, from measured height and weight | Not self-reported |
| sbp, dbp | mmHg, mean of 2nd and 3rd readings | Task A only (label for Task B). Check reading protocol per survey |
| hypertension_med | 0/1 | Task A only |
| current_smoker | 0/1 | Smoked tobacco; smokeless tobacco as a separate feature where available |
| urban | 0/1 | |
| education | 0 none, 1 primary, 2 secondary, 3 higher | Map national systems to these 4 levels |

Tier 2 (STEPS + NHANES, partly DHS):

| Feature | Note |
| --- | --- |
| waist_cm | NFHS-5 only for women 15-49 / men 15-54 |
| physical_activity_met_min | STEPS and NHANES both use GPAQ-style questions |
| fruit_veg_servings | STEPS; NHANES dietary data differs, *verify* |
| alcohol_current | |

Every row also keeps: `dataset_id`, `country_id`, `survey_year`, `survey_weight`,
`label_source` (fasting glucose / random glucose / self-report / medication) for each task.

## 5. Build steps

1. Register for DHS and request STEPS datasets (Bangladesh + 2-4 source countries).
   Download NHANES directly.
2. For each dataset, write a loader in `src/data/` that maps raw variables to the schema
   above and logs every transformation, special code and exclusion.
3. Fill one audit row per dataset in `docs/dataset_audit.md`, including the
   variable-level mapping table.
4. Compare distributions per feature across datasets (missingness, means, prevalence)
   and record compatibility decisions.
5. Pool only datasets that pass, keeping the identifiers above. Keep each source
   available on its own for single-source baselines.

## 6. Related work and novelty

Source: a Consensus literature search run on 13 Dec 2026 (AI-generated summary). Every
paper below must be read in full before it is cited in the thesis.

**Closest existing transfer work**

- **Babel et al. 2025, Medicina** (doi:10.3390/medicina62010007): few-shot transfer (MLP)
  across Bangladesh (n=5,288, the earlier BD1 dataset), Iraq (n=662) and Pima (n=768),
  using age, BMI, mean arterial pressure and **plasma glucose**, fine-tuning on 1-20% of
  target labels. **Consequence: BD1-based few-shot transfer is no longer novel**, so
  BD1 is dropped from the plan (benchmark at most).
- **White et al. 2024, Diabetes Obes Metab** (doi:10.1111/dom.15587): UK Biobank retinal
  image model validated in Kenya (n=301). Images, not tabular survey data; no adaptation.

**Target-only work on the same data families (useful baselines, not transfer)**

- WHO STEPS: Bisong et al. 2024 (57 LMICs, hypertension), Arage et al. 2026 (14 LLMICs,
  hypertension), Kezimbira et al. 2025 (Uganda STEPS 2023), Ng'ambi et al. 2026
  (12 African countries, CVD risk).
- DHS: Islam et al. 2022 (Bangladesh, Nepal, India pooled, hypertension), Kibria et al.
  2026 (BDHS 2022, diabetes and hypertension), Chandra et al. 2026 (BDHS 2022,
  hypertension; recall only 0.07).
- Boutilier et al. 2021 (India): locally trained models beat retrained US/UK risk scores.

**Gap this thesis targets.** In that search, no study transfers a tabular model trained
on high-income survey data (NHANES, UK Biobank) to a WHO STEPS or DHS target for diabetes
or hypertension, and none compares multi-source transfer against target-only and
single-source baselines under controlled target-label budgets. Scoping reviews (Sasu et
al. 2026; Birdi et al. 2024) call for work on model transferability in LMICs.

**How this thesis differs from Babel et al. 2025**

1. Population-representative surveys with harmonised instruments, not small clinical
   convenience samples.
2. Pre-screening without glucose as a predictor (they use plasma glucose as an input).
3. Multiple sources curated by an explicit compatibility audit, compared with each
   single source.
4. Ensemble and adaptive model/strategy selection, not one MLP.
5. Two outcomes (diabetes and hypertension).
6. Leakage-safe held-out target test set and repeated label-budget runs.

## 7. Rules for this public repository

DHS and STEPS terms do not allow redistributing the data. Only code, schemas,
variable mappings and aggregate statistics go into git. Raw and processed data stay in
`data/` (already ignored by `.gitignore`).

## 8. Open questions for the supervisor

- Is pre-screening (no lab values as predictors) the agreed task, with diabetes and
  hypertension as the two outcomes?
- Is Bangladesh the target, or should the target be chosen from the STEPS family?
- Are STEPS access conditions (publication sharing, co-authorship offer) acceptable for
  a master's thesis?
