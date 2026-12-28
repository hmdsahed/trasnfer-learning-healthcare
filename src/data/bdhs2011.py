"""Build the harmonised Bangladesh DHS 2011 dataset (an older report for Bangladesh).

Needs the Household Member Recode in Stata format, ``BDPR61FL.DTA`` (inside
``BDPR61DT.zip``). Then:

    python -m src.data.bdhs2011 --pr path/to/BDPR61FL.DTA --out data/processed

Output: ``bdhs2011_harmonized.csv``, same columns and label rules as the other
datasets, dataset_id = "bdhs2011", country_id = "BGD".

DHS terms forbid redistributing the micro-data: input and output stay out of git.

Checked against the real file (variable labels and codes):
- Blood pressure and glucose were measured for household members aged 35+ in a third of
  the households, so this dataset covers ages 35-69 (2017-18 covers 18+).
- BP: three readings (sh246, sh255, sh264; 994-996 special codes). We use the mean of
  readings 2 and 3, as for the other datasets.
- Glucose: ``sh284b`` = plasma glucose in mg/dL. The survey has times of the last food
  (sh280), last drink (sh281) and the test (sh283t), but no fasting flag as in 2017-18.
  Fasted = 8 hours or more since both.
- BMI: ``shbm`` x 100 (9998 flagged), else the women's or men's module (ha40, hb40).
- Smoking, waist, physical activity and alcohol are not mapped, as for 2017-18.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.harmonization import labels
from src.harmonization.labels import AGE_MAX, OUTPUT_COLUMNS, summarize

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "processed"
AGE_FROM = 35
FASTING_HOURS = 8

COLUMNS = [
    "hhid", "hvidx", "hv005", "hv021", "hv022", "hv024", "hv025", "hv104", "hv105",
    "ha40", "hb40", "shbm", "sh232", "sh237", "sh241",
    "sh246s", "sh246d", "sh255s", "sh255d", "sh264s", "sh264d",
    "sh248", "sh249", "sh250", "sh257", "sh258", "sh259",
    "sh271", "sh273", "sh280", "sh281", "sh283t", "sh284b",
]


def _valid(s: pd.Series, upper: float) -> pd.Series:
    """Drop DHS special codes by keeping values below `upper`."""
    return s.where(s < upper)


def _mean_bp(df: pd.DataFrame, side: str) -> pd.Series:
    r1, r2, r3 = (_valid(df[f"{v}{side}"], 900) for v in ("sh246", "sh255", "sh264"))
    return pd.concat([r2, r3], axis=1).mean(axis=1).fillna(r1)


def _hours(hhmm: pd.Series) -> pd.Series:
    """Clock time stored as HHMM -> hours; impossible times become missing."""
    h, m = hhmm // 100, hhmm % 100
    return (h + m / 60).where((h < 24) & (m < 60))


def harmonize(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"household_members": int(len(raw))}
    df = raw[raw["sh241"].notna()]
    log["biomarker_sample_35plus"] = int(len(df))
    df = df[df["sh241"] == 1]
    log["consented"] = int(len(df))
    df = df[df["hv105"].between(AGE_FROM, AGE_MAX)]
    log[f"age_{AGE_FROM}_{AGE_MAX}"] = int(len(df))
    df = df[df["sh232"] != 1]
    log["not_pregnant"] = int(len(df))

    out = pd.DataFrame(index=df.index)
    out["dataset_id"] = "bdhs2011"
    out["country_id"] = "BGD"
    out["survey_year"] = "2011"
    out["seqn"] = df["hhid"].astype(str).str.strip() + "_" + df["hvidx"].astype(int).astype(str)
    out["survey_weight"] = df["hv005"] / 1e6
    out["psu"] = df["hv021"]
    out["strata"] = df["hv022"]

    out["age"] = df["hv105"]
    out["sex"] = df["hv104"].map({1: 1, 2: 0}).astype(float)
    bmi = _valid(df["shbm"], 9990)
    for module in ("ha40", "hb40"):
        bmi = bmi.fillna(_valid(df[module], 9990))
    out["bmi"] = bmi / 100
    out["education"] = df["sh237"].where(df["sh237"].between(0, 3))
    out["current_smoker"] = np.nan
    out["sbp"] = _mean_bp(df, "s")
    out["dbp"] = _mean_bp(df, "d")

    bp_med = pd.Series(np.nan, index=df.index)
    bp_med[(df["sh248"] == 0) | (df["sh249"] == 0) | (df["sh250"] == 0)] = 0
    bp_med[(df["sh249"] == 1) & (df["sh250"] == 1)] = 1
    out["bp_med"] = bp_med

    dm_dx = pd.Series(np.nan, index=df.index)
    dm_dx[(df["sh257"] == 0) | (df["sh258"] == 0)] = 0
    dm_dx[df["sh258"] == 1] = 1
    out["diabetes_diagnosed"] = dm_dx
    dm_med = (df["sh258"] == 1) & (df["sh259"] == 1)

    out["waist_cm"] = np.nan
    out["physical_activity_met_min"] = np.nan
    out["alcohol_current"] = np.nan
    out["height_cm"] = _valid(df["sh273"], 9990) / 10
    out["weight_kg"] = _valid(df["sh271"], 9990) / 10

    test = _hours(df["sh283t"])
    since = pd.concat([(test - _hours(df[c])) % 24 for c in ("sh280", "sh281")], axis=1)
    fasted = since.min(axis=1, skipna=False) >= FASTING_HOURS
    fpg = _valid(df["sh284b"], 900).where(fasted)
    out["fasting_glucose_mgdl"] = fpg
    out["fasting_weight"] = out["survey_weight"].where(fpg.notna())
    out["hba1c_pct"] = np.nan

    out["dm_label"], out["dm_label_source"] = labels.diabetes_label(fpg, dm_dx, dm_med)
    out["dm_label_a1c"] = labels.diabetes_label_a1c(fpg, out["hba1c_pct"], dm_dx, dm_med)
    out["htn_label"], out["htn_label_source"] = labels.hypertension_label(
        out["sbp"], out["dbp"], bp_med)

    log["final_rows"] = int(len(out))
    log["dm_label_available"] = int(out["dm_label"].notna().sum())
    log["htn_label_available"] = int(out["htn_label"].notna().sum())
    return out[OUTPUT_COLUMNS].reset_index(drop=True), log


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pr", type=Path, required=True, help="path to BDPR61FL.DTA")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args(argv)
    df, log = harmonize(pd.read_stata(a.pr, columns=COLUMNS, convert_categoricals=False))
    a.out.mkdir(parents=True, exist_ok=True)
    csv = a.out / "bdhs2011_harmonized.csv"
    df.to_csv(csv, index=False)
    (a.out / "bdhs2011_harmonized_log.json").write_text(json.dumps(log, indent=2))
    print(f"Wrote {csv} ({len(df):,} rows, {df.shape[1]} columns)\n")
    for k, v in log.items():
        print(f"  {k:<26} {v:>7,}")
    print("\n" + summarize(df).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
