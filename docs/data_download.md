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

## KNHANES, South Korea (manual: free registration)

KNHANES microdata are free but need an account on the KNHANES website. The site is
mostly in Korean: open it in Chrome and use **right-click → Translate to English**.
Menu names below are translations and may differ slightly.

1. Go to https://knhanes.kdca.go.kr and choose **Sign up** (회원가입). Registration is
   free and needs an email address.
2. Log in and open **Raw data** (원시자료) → **Download raw data** (원시자료 다운로드).
3. Read and accept the **data use pledge** (no re-identification, no redistribution);
   give "master's thesis research" as the purpose.
4. For each year, download the **basic integrated file** (기본DB, file name
   `HNyy_ALL`, e.g. `HN19_ALL`) in **SAS** or **SPSS** format. A SAS zip such as
   `HN19_ALLSAS.zip` holds one file, `hn19_all.sas7bdat` (lowercase is fine). Also download that year's
   **user guide / codebook** (이용지침서): it lists every variable.
5. Years used so far: 2016-2024 (about 6,300-8,150 people per year, 43,497 adults
   aged 18-69 after exclusions). 2020-2021 had lower response because of COVID-19; the
   loader keeps `survey_year`, so years can be dropped later.
6. Unzip and put the files, unrenamed, in:

```text
data/raw/knhanes/HN16_ALL.sas7bdat
data/raw/knhanes/HN17_ALL.sas7bdat
...
```

   In Colab, put them in Google Drive at `MyDrive/thesis_data/raw/knhanes/` and run
   `notebooks/02_knhanes_setup.ipynb`.

7. Run `python -m src.data.knhanes --check` first. It lists every variable the loader
   expects, per year. Anything marked MISSING must be fixed in `src/data/knhanes.py`
   before building.

The pledge forbids redistribution, so KNHANES files and outputs never go into git.

## DHS (manual: registration needed)

1. Register at https://dhsprogram.com/data/new-user-registration.cfm.
2. Request access to the countries you need, e.g. Bangladesh (2017-18 Standard DHS) and
   India (NFHS-5, 2019-21). In the project description, describe the thesis and
   mention biomarker data. Approval usually takes 1-2 working days.
3. Accept the biomarker terms of use, then download the **Stata (.dta)** zips. For
   Bangladesh 2017-18 the loader needs only the **Household Member Recode (PR),
   `BDPR7RDT.ZIP`**: it holds the adult biomarker module (BP, fasting glucose, height,
   weight, diagnosis and medicine questions). The Individual (women's) Recode
   `BDIR7RDT.ZIP` is optional; its tobacco questions are empty ("na") in this survey.
4. Unzip each zip into its own folder, keeping the folder names:

```text
data/raw/dhs_bangladesh/BDPR7RDT/BDPR7RFL.DTA      (local)
MyDrive/thesis_data/raw/dhs_bangladesh/BDPR7RDT/    (Google Drive, used by notebook 4)
```

The loader (`python -m src.data.bdhs --raw-dir <folder>`) searches subfolders for
`BDPR7*FL.DTA`. Add a `SOURCE.txt` with the download date and dataset version.
The DHS terms forbid redistributing the micro-data: the files and the harmonised table
stay out of git and out of anything published; only aggregate results are shared.

**Bangladesh 2022** (`BDPR81FL.DTA`) has its own loader: `python -m src.data.bdhs2022 --pr <file>`.
These people are the untouched final test set: do not score any model on them before the method
and its pass rule are committed. Hypertension by group matches a published 2022 table to within one point.

### India NFHS-5 (DHS 2019-21), extra source

Download the Household Member Recode in Stata format, **`IAPR7EDT.ZIP`** (233 MB; the
`.DTA` inside is about 2 GB). Unzip it into `data/raw/dhs_india/` (Drive:
`thesis_data/raw/dhs_india/`). The loader (`python -m src.data.nfhs5`) searches
subfolders for `IAPR7*FL.DTA` and reads only the needed columns, in chunks.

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
