# Adaptive Hybrid Machine Learning for Robust Prediction under Limited Data Conditions

Master's thesis research, Software Engineering Lab, University of Aizu.
Student: Haris Md Sahed. Supervisor: Prof. Mohamed Hamada.

## Problem

Healthcare prediction models trained on large datasets often fail to generalize to a
target population where little labelled data exists. This project studies whether a
curated set of **compatible** source datasets, combined with transfer learning,
ensemble learning and adaptive model selection, can improve prediction in a
data-scarce target domain when only a small labelled target subset is available.

Diabetes is the initial case study, not a fixed restriction. The model is intended as
screening/decision support, not a replacement for clinical diagnosis.

## Status

| Item | Status |
| --- | --- |
| Research direction and working title | Set |
| Target domain/country | Bangladesh (DHS 2017-18 biomarker module, `src/data/bdhs.py`) |
| Source datasets | Open (candidates listed in `docs/dataset_audit.md`) |
| Task type (pre-screening vs existing-diagnosis classification) | Open |
| Common feature schema | Open |
| Transfer / ensemble / adaptive methods | Open |
| Experiments and results | NHANES ↔ KNHANES baselines (`docs/results_v0_baselines.md`); US/Korea → Bangladesh (`docs/results_v1_bangladesh.md`); recalibrate vs adapt vs train locally (`docs/results_v2_recalibration.md`); India as a source and TabPFN (`docs/results_v3_india_tabpfn.md`). Low-label results in v0-v3 are provisional: see the correction at the top of each file |

## Planned workflow

1. Define the task and intended use (outcome, prediction time, target population).
2. Identify candidate datasets and record them in the audit.
3. Audit compatibility: definitions, units, protocols, population, outcome, missingness.
4. Build a common feature schema; never match on column names alone.
5. Preprocess each dataset separately.
6. Create the curated source dataset from compatible datasets only, keeping
   `country_id`, `dataset_id` and source metadata.
7. Baselines: target-only, source-only, single-source transfer, multi-source transfer.
8. Adapt to the target with label budgets (candidates: 5, 10, 20, 50, 100%) drawn from
   the target adaptation partition only.
9. Evaluate on a held-out target test set never used for training, tuning or selection.
10. Analyse class-sensitive metrics (recall, F1, PR-AUC, sensitivity, specificity),
    domain effects and limitations.

## Repository layout

```text
data/raw/          original downloads (not committed)
data/interim/      intermediate files (not committed)
data/processed/    harmonized datasets (not committed)
notebooks/         exploration
src/data/          dataset loaders
src/preprocessing/ per-dataset cleaning
src/harmonization/ feature schema and mapping
src/models/        baseline models
src/transfer/      transfer / domain adaptation methods
src/evaluation/    splits, label budgets, metrics
configs/           experiment configs
results/           experiment outputs (not committed)
figures/           figures for the thesis
docs/              dataset audit, decisions, notes
```

## Quick start (Google Colab, no git needed)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hmdsahed/trasnfer-learning-healthcare/blob/main/notebooks/01_nhanes_setup.ipynb)

Click the badge, then **Runtime → Run all**. Then, in order:
[notebook 2](https://colab.research.google.com/github/hmdsahed/trasnfer-learning-healthcare/blob/main/notebooks/02_knhanes_setup.ipynb) (KNHANES) and
[notebook 3](https://colab.research.google.com/github/hmdsahed/trasnfer-learning-healthcare/blob/main/notebooks/03_baselines.ipynb) (transfer baselines), then
[notebook 4](https://colab.research.google.com/github/hmdsahed/trasnfer-learning-healthcare/blob/main/notebooks/04_bangladesh_transfer.ipynb) (Bangladesh target), then
[notebook 5](https://colab.research.google.com/github/hmdsahed/trasnfer-learning-healthcare/blob/main/notebooks/05_india_and_tabpfn.ipynb) (India source and TabPFN, needs a T4 GPU), then
[notebook 6](https://colab.research.google.com/github/hmdsahed/trasnfer-learning-healthcare/blob/main/notebooks/06_random_label_budgets.ipynb) (rerun with realistic label budgets; use these numbers, not the low-label ones from notebooks 3-5), then
[notebook 7](https://colab.research.google.com/github/hmdsahed/trasnfer-learning-healthcare/blob/main/notebooks/07_learned_updating_bangladesh.ipynb) (test of the proposed method, learned updating: `docs/method_learned_updating.md`; it did not pass), then
[notebook 8](https://colab.research.google.com/github/hmdsahed/trasnfer-learning-healthcare/blob/main/notebooks/08_published_tables_bangladesh.ipynb) (can published tables adapt a foreign model? `docs/results_v4_published_tables.md`), then
[notebook 9](https://colab.research.google.com/github/hmdsahed/trasnfer-learning-healthcare/blob/main/notebooks/09_report_only_bangladesh.ipynb) (can a report alone adapt foreign models? `docs/results_v5_report_only.md`). Notebook 1 downloads NHANES and builds the
harmonised table with the diabetes and hypertension labels.

## Setup (own computer)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Experiments

```bash
python -m src.experiments.run_baselines --source data/processed/nhanes_harmonized.csv \
    --target data/processed/knhanes_harmonized.csv --task dm --out results/us_to_kr_dm
```

Splits and label budgets: `src/evaluation/splits.py`. Strategies: `src/transfer/strategies.py`.

## Data

Raw data is not stored in this repository. Download steps for every source are in
`docs/data_download.md`.

- **NHANES** (automatic): `python -m src.data.download_nhanes`, then
  `python -m src.data.nhanes` to build `data/processed/nhanes_harmonized.csv`
- **KNHANES** (manual, free registration): put the files in `data/raw/knhanes/`, then
  `python -m src.data.knhanes --check` and `python -m src.data.knhanes`.
  In Colab: [notebook 2](https://colab.research.google.com/github/hmdsahed/trasnfer-learning-healthcare/blob/main/notebooks/02_knhanes_setup.ipynb).
- **DHS** and **WHO STEPS** (manual, registration needed): put the files in
  `data/raw/dhs/<country>_<year>/` and `data/raw/steps/<country>_<year>/`.

Licence, version and sample size of each dataset go in `docs/dataset_audit.md`.
