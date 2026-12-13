# Getting the data

All data stay in `data/raw/` and are never committed (see `.gitignore`). DHS and STEPS
terms of use forbid redistribution, and this repository is public.

## NHANES (automatic)

Public domain, no registration.

```bash
python -m src.data.download_nhanes --list   # see the files
python -m src.data.download_nhanes          # 2011-2012 to 2017-2018, about 40 files
```

Files go to `data/raw/nhanes/<cycle>/`, e.g. `data/raw/nhanes/2017-2018/DEMO_J.xpt`.
Read them with `pandas.read_sas(path, format="xport")`. Re-running skips files that
already exist; use `--force` to fetch again.

The 2019-2020 cycle was cut short by COVID-19 and 2021-2023 measured blood pressure
with a different (oscillometric) device, so neither is in the default list.

## DHS (manual: registration needed)

1. Register at https://dhsprogram.com/data/new-user-registration.cfm.
2. Request access to the countries you need, e.g. Bangladesh (2017-18 Standard DHS) and
   India (NFHS-5, 2019-21). In the project description, describe the thesis and
   mention biomarker data. Approval usually takes 1-2 working days.
3. Accept the biomarker terms of use, then download the **Stata (.dta)** versions of:
   - Household Member Recode (PR): age, sex, education, residence, biomarkers
   - Household Recode (HR)
   - for Bangladesh 2017-18, the adult biomarker file (`RECH7` inside the PR/biomarker
     download, verify the file name in the zip)
4. Unzip into:

```text
data/raw/dhs/bangladesh_2017/
data/raw/dhs/india_2019/
```

Keep the original file names, and add a `SOURCE.txt` with the download date and the
dataset version shown on the DHS page.

## WHO STEPS (manual: request per survey)

1. Open the WHO NCD Microdata Repository: https://extranet.who.int/ncdsmicrodata
2. Create an account, then on each survey's page use **Get Microdata** and fill in the
   request form (purpose: master's thesis, non-commercial).
3. Start with Bangladesh 2018 (catalog 770) and 2-4 other STEPS surveys you might use as
   sources or as an alternative target (e.g. Nepal, Sri Lanka, Uganda 2023).
4. Read each survey's access conditions. Some ask you to share planned publications with
   WHO or offer co-authorship. Raise these with Prof. Hamada.
5. Unzip into:

```text
data/raw/steps/bangladesh_2018/
data/raw/steps/<country>_<year>/
```

Again keep original file names and add a `SOURCE.txt` with the download date and access
conditions.

## After downloading

Record each dataset in `docs/dataset_audit.md` (licence, version, date downloaded,
sample size). Loaders in `src/data/` will read from the folders above.
