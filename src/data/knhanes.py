"""Build the harmonised KNHANES (South Korea) dataset.

KNHANES needs a free registration, so the files are downloaded by hand (see
docs/data_download.md). Put the yearly integrated files (e.g. ``HN19_ALL.sas7bdat``,
``HN19_ALL.sav`` or a CSV export) in ``data/raw/knhanes/`` and run:

    python -m src.data.knhanes
    python -m src.data.knhanes --raw-dir data/raw/knhanes --out data/processed
    python -m src.data.knhanes --check        # only report which variables were found

Output: ``data/processed/knhanes_harmonized.csv`` with exactly the same columns and
label rules as NHANES (src/harmonization/labels.py). KNHANES is a separate domain
(dataset_id = "knhanes", country_id = "KOR"); it is never pooled with NHANES here.

Variable names, labels and codes were checked against the real 2016-2024 files
(HN16_ALL-HN24_ALL, SAS): every variable below is present in all nine years with the
codes listed. Still run ``--check`` on new years, since KNHANES renames items now and
then.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.harmonization import labels
from src.harmonization.labels import AGE_MAX, AGE_MIN, OUTPUT_COLUMNS, summarize

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "data" / "raw" / "knhanes"
DEFAULT_OUT = ROOT / "data" / "processed"

FILE_PATTERN = re.compile(r"HN(\d{2})_ALL\.(sas7bdat|sav|csv)$", re.IGNORECASE)
MIN_FAST_HOURS = 8

# KNHANES variable -> meaning. Codes: 8 = not applicable (skip), 9 / 99 = don't know.
VARIABLES = {
    "ID": "participant id",
    "year": "survey year",
    "wt_itvex": "weight, health interview + examination",
    "kstrata": "stratum",
    "psu": "primary sampling unit",
    "sex": "1 male, 2 female",
    "age": "age in years",
    "edu": "1 elementary or less, 2 middle, 3 high, 4 college or more",
    "HE_ht": "height cm",
    "HE_wt": "weight kg",
    "HE_BMI": "BMI",
    "HE_wc": "waist cm",
    "HE_sbp": "systolic BP, mean of 2nd and 3rd readings",
    "HE_dbp": "diastolic BP, mean of 2nd and 3rd readings",
    "HE_glu": "fasting plasma glucose mg/dL",
    "HE_HbA1c": "HbA1c %",
    "HE_fst": "fasting time in hours",
    "DE1_dg": "doctor-diagnosed diabetes: 0 no, 1 yes",
    "DE1_31": "insulin: 0 no, 1 yes, 8 not applicable",
    "DE1_32": "oral diabetes medicine: 0 no, 1 yes, 8 not applicable",
    "DI1_dg": "doctor-diagnosed hypertension: 0 no, 1 yes",
    "DI1_2": "BP medicine: 1-4 taking (daily to <15 days/month), 5 not taking, 8 not applicable",
    "BS3_1": "current smoking: 1 daily, 2 sometimes, 3 former, 8 never smoked, 9 don't know",
    "BD1_11": "drinking frequency past year: 1 none, 2 <monthly, 3 monthly, 4 2-4/month, 5 2-3/week, 6 4+/week, 8 never drank, 9 don't know",
    "HE_prg": "pregnant now: 1 yes, 0 no, 8 not applicable (men)",
}

# GPAQ physical activity: (yes/no, days/week, hours/day, minutes/day, MET).
# Labels in the files: 71 일_고강도, 75 여가_고강도, 81 일_중강도, 85 여가_중강도, 91 장소이동.
# Codes: yes 1 / no 2, 8 / 88 not applicable, 9 / 99 don't know.
PA_DOMAINS = [
    ("BE3_71", "BE3_72", "BE3_73", "BE3_74", 8.0),  # vigorous work
    ("BE3_75", "BE3_76", "BE3_77", "BE3_78", 8.0),  # vigorous leisure
    ("BE3_81", "BE3_82", "BE3_83", "BE3_84", 4.0),  # moderate work
    ("BE3_85", "BE3_86", "BE3_87", "BE3_88", 4.0),  # moderate leisure
    ("BE3_91", "BE3_92", "BE3_93", "BE3_94", 4.0),  # walk / cycle for transport
]
PA_VARIABLES = [v for dom in PA_DOMAINS for v in dom[:4]]

# edu (education, recoded): 1 elementary or less, 2 middle, 3 high, 4 college or more
# -> 0 none, 1 primary, 2 secondary, 3 higher ("elementary or less" maps to primary,
# as in NHANES).
EDUCATION_MAP = {1: 1, 2: 2, 3: 2, 4: 3}


def find_files(raw_dir: Path) -> dict[int, Path]:
    files = {}
    for p in sorted(raw_dir.glob("*")):
        m = FILE_PATTERN.search(p.name)
        if m:
            files.setdefault(2000 + int(m.group(1)), p)
    return files


def read_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".sas7bdat":
        df = pd.read_sas(path, encoding="latin1")
    elif suffix == ".sav":
        df = pd.read_spss(path, convert_categoricals=False)  # needs pyreadstat
    else:
        df = pd.read_csv(path, low_memory=False)
    keep = [c for c in list(VARIABLES) + PA_VARIABLES if c in df.columns]
    return df[keep]


def check(files: dict[int, Path], reader=read_file) -> pd.DataFrame:
    """Table of which expected variables are present in each year's file."""
    rows = {}
    for year, path in files.items():
        cols = set(reader(path).columns)
        rows[year] = {v: ("yes" if v in cols else "MISSING") for v in list(VARIABLES) + PA_VARIABLES}
    return pd.DataFrame(rows)


def _coded(s: pd.Series, mapping: dict) -> pd.Series:
    return s.map(mapping).astype(float)


def _physical_activity(df: pd.DataFrame) -> pd.Series:
    if not all(v in df.columns for v in PA_VARIABLES):
        return pd.Series(np.nan, index=df.index)
    total = pd.Series(0.0, index=df.index)
    minutes = pd.Series(0.0, index=df.index)
    for yes, days, hrs, mins, met in PA_DOMAINS:
        d = df[days].where(df[days].between(1, 7))
        per_day = df[hrs].where(df[hrs].between(0, 24)) * 60 + df[mins].where(df[mins].between(0, 59))
        domain = pd.Series(np.nan, index=df.index)
        domain[df[yes] == 2] = 0.0
        active = df[yes] == 1
        domain[active] = (d * per_day * met)[active]
        total = total + domain
        minutes = minutes + domain / met
    return total.mask(minutes / 7 > 960)  # GPAQ rule: > 16 h/day is implausible


def harmonize(raw: pd.DataFrame, n_years: int) -> tuple[pd.DataFrame, dict]:
    raw = raw.copy()
    for v in list(VARIABLES) + PA_VARIABLES:
        if v not in raw.columns:
            raw[v] = np.nan
    log = {"rows": int(len(raw))}
    df = raw[raw["wt_itvex"].fillna(0) > 0]  # took part in interview and examination
    log["interview_and_exam"] = int(len(df))
    df = df[df["age"].between(AGE_MIN, AGE_MAX)]
    log[f"age_{AGE_MIN}_{AGE_MAX}"] = int(len(df))
    df = df[df["HE_prg"] != 1]
    log["not_pregnant"] = int(len(df))

    out = pd.DataFrame(index=df.index)
    out["dataset_id"] = "knhanes"
    out["country_id"] = "KOR"
    out["survey_year"] = df["year"].astype("Int64").astype(str)
    out["seqn"] = df["ID"].astype(str)
    out["survey_weight"] = df["wt_itvex"] / n_years
    out["psu"] = df["psu"]
    out["strata"] = df["kstrata"]

    out["age"] = df["age"]
    out["sex"] = _coded(df["sex"], {1: 1, 2: 0})
    out["bmi"] = df["HE_BMI"]
    out["education"] = _coded(df["edu"], EDUCATION_MAP)
    out["current_smoker"] = _coded(df["BS3_1"], {1: 1, 2: 1, 3: 0, 8: 0})
    out["sbp"] = df["HE_sbp"]
    out["dbp"] = df["HE_dbp"].mask(df["HE_dbp"] <= 0)

    bp_med = _coded(df["DI1_2"], {1: 1, 2: 1, 3: 1, 4: 1, 5: 0, 8: 0})
    bp_med[bp_med.isna() & (df["DI1_dg"] == 0)] = 0
    out["bp_med"] = bp_med

    dm_dx = _coded(df["DE1_dg"], {0: 0, 1: 1})
    out["diabetes_diagnosed"] = dm_dx
    dm_med = (df["DE1_31"] == 1) | (df["DE1_32"] == 1)

    out["waist_cm"] = df["HE_wc"]
    out["physical_activity_met_min"] = _physical_activity(df)
    out["alcohol_current"] = _coded(df["BD1_11"], {1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1, 8: 0})
    out["height_cm"] = df["HE_ht"]
    out["weight_kg"] = df["HE_wt"]

    fasted = df["HE_fst"] >= MIN_FAST_HOURS
    fpg = df["HE_glu"].where(fasted)
    out["fasting_glucose_mgdl"] = fpg
    out["fasting_weight"] = out["survey_weight"].where(fpg.notna())  # no separate fasting weight
    out["hba1c_pct"] = df["HE_HbA1c"]

    out["dm_label"], out["dm_label_source"] = labels.diabetes_label(fpg, dm_dx, dm_med)
    out["dm_label_a1c"] = labels.diabetes_label_a1c(fpg, df["HE_HbA1c"], dm_dx, dm_med)
    out["htn_label"], out["htn_label_source"] = labels.hypertension_label(
        out["sbp"], out["dbp"], bp_med)

    log["final_rows"] = int(len(out))
    log["dm_label_available"] = int(out["dm_label"].notna().sum())
    log["dm_label_a1c_available"] = int(out["dm_label_a1c"].notna().sum())
    log["htn_label_available"] = int(out["htn_label"].notna().sum())
    return out[OUTPUT_COLUMNS].reset_index(drop=True), log


def build(raw_dir: Path = DEFAULT_RAW, reader=read_file):
    files = find_files(raw_dir)
    if not files:
        raise FileNotFoundError(
            f"No KNHANES files (HNyy_ALL.sas7bdat/.sav/.csv) in {raw_dir}. See docs/data_download.md.")
    parts = []
    for year, path in files.items():
        part = reader(path)
        if "year" not in part.columns:
            part["year"] = year
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)
    return harmonize(raw, n_years=len(files))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true", help="only list which variables were found")
    args = parser.parse_args(argv)

    files = find_files(args.raw_dir)
    print("Files found:", ", ".join(f"{y}: {p.name}" for y, p in files.items()) or "none")
    if args.check:
        table = check(files)
        print(table.to_string())
        missing = (table == "MISSING").any(axis=1)
        print(f"\n{int(missing.sum())} variable(s) missing in at least one year.")
        return 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df, log = build(args.raw_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    csv = args.out / "knhanes_harmonized.csv"
    df.to_csv(csv, index=False)
    (args.out / "knhanes_harmonized_log.json").write_text(json.dumps(log, indent=2))
    print(f"Wrote {csv} ({len(df):,} rows, {df.shape[1]} columns)\n")
    print("Exclusion steps:")
    for k, v in log.items():
        print(f"  {k:<22} {v:>7,}")
    print("\nBy year:")
    print(summarize(df).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
