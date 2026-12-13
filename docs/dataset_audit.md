# Dataset audit

One section per candidate dataset. A dataset is pooled into the curated source set only
if it passes the compatibility check. Role options: source, target adaptation,
target test, benchmark, unsuitable.

## Fields to record

| Field | Notes |
| --- | --- |
| Name / URL / DOI | |
| Country / institution | |
| Collection years | |
| Participants / records | Repeated participants? |
| Inclusion criteria | |
| Outcome definition | Self-reported, lab-confirmed, clinical record? |
| Class counts | |
| Predictors: definitions, units, methods | |
| Missingness | Incl. special codes and skip patterns |
| Duplicates | |
| Licence / access | Can it be redistributed? |
| Intended role | |

See `docs/curation_plan.md` for the proposed survey-based dataset set and common schema.

## Earlier candidates (historical, none selected)

| Dataset | Country | Records | Outcome | Licence | Role | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Diabetes 130-US Hospitals | USA | 101,766 | Readmission of diabetic encounters | UCI | Unsuitable for screening | Hospital encounters 1999-2008; HbA1c and max glucose serum heavily missing |
| Bangladesh diabetes dataset 1 (BD1) | Bangladesh | 5,288 reported raw | TBD | TBD | TBD | 5,179 after earlier processing; 109-row gap unexplained |
| Bangladesh Type-2 Diabetes Dataset 2 (BD2) | Bangladesh | 1,065 | TBD | TBD | TBD | DOI 10.17632/rn9m3zb7nt.1 |
| NHANES 2017-2018 (DIQ_J + demographic/exam/lab files) | USA | 8,897 in DIQ_J | DIQ010 self-reported diagnosis | Public domain | TBD | Cross-sectional; merge on SEQN; codebook-based handling of special codes |
