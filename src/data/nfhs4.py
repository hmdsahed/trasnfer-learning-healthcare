"""Build the harmonised India NFHS-4 (DHS 2015-16) dataset, an older report for India.

Needs the Household Member Recode in Stata format, ``IAPR74FL.DTA`` (inside
``IAPR74DT.zip``). Then:

    python -m src.data.nfhs4 --pr path/to/IAPR74FL.DTA --out data/processed

Output: ``nfhs4_harmonized.csv``, same columns and label rules as the other datasets,
dataset_id = "nfhs4", country_id = "IND". Same people as nfhs4.py: adults with a measured
BMI (women 18-49, men 18-54). DHS terms forbid redistributing the micro-data: input and
output stay out of git.

Checked against the real file (variable labels and codes):
- BP: three readings (shb16, shb23, shb27). We use the mean of readings 2 and 3.
- "Told high BP" (shb18) asks about two or more occasions; medicine is shb19.
- The household file has no question on diagnosed diabetes, so that column is missing and
  the diabetes labels are left missing. Use this dataset for hypertension.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.harmonization import labels
from src.harmonization.labels import AGE_MAX, AGE_MIN, OUTPUT_COLUMNS, summarize

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "data" / "raw" / "dhs_india"
DEFAULT_OUT = ROOT / "data" / "processed"
FASTING_HOURS = 8

COLUMNS = [
    "hhid", "hvidx", "hv005", "hv021", "hv023", "hv025", "hv104", "hv105", "hv106",
    "ha40", "ha2", "ha3", "ha54", "hb40", "hb2", "hb3",
    "shb16s", "shb16d", "shb23s", "shb23d", "shb27s", "shb27d",
    "shb17", "shb18", "shb19", "shb51", "shb52", "shb70",
]


def find_pr(raw_dir: Path) -> Path | None:
    hits = sorted(p for p in raw_dir.rglob("*")
                  if p.is_file() and p.name.upper().startswith("IAPR74") and p.suffix.upper() == ".DTA")
    return hits[0] if hits else None


def read_pr(path: Path, chunksize: int = 300_000) -> pd.DataFrame:
    parts = []
    with pd.read_stata(path, columns=COLUMNS, convert_categoricals=False,
                       iterator=True, chunksize=chunksize) as reader:
        for chunk in reader:
            # keep only adults with BP or glucose data, to save memory
            keep = chunk["hv105"].between(AGE_MIN, AGE_MAX) & (
                chunk["shb16s"].notna() | chunk["shb70"].notna())
            parts.append(chunk[keep])
    return pd.concat(parts, ignore_index=True)


def _valid(s: pd.Series, upper: float) -> pd.Series:
    return s.where(s < upper)


def _mean_bp(df: pd.DataFrame, side: str) -> pd.Series:
    # 994-996 special codes; a reading of 0 is a recording error (a few hundred cases)
    r1, r2, r3 = (_valid(df[f"{v}{side}"], 900).where(lambda x: x > 0)
                  for v in ("shb16", "shb23", "shb27"))
    return pd.concat([r2, r3], axis=1).mean(axis=1).fillna(r1)


def harmonize(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"adults_with_bp_or_glucose": int(len(raw))}
    df = raw[raw["hv105"].between(AGE_MIN, AGE_MAX) & raw["hv104"].isin([1, 2])]
    bmi = _valid(df["ha40"], 9990).fillna(_valid(df["hb40"], 9990)) / 100
    df = df[bmi.notna()]
    bmi = bmi[bmi.notna()]
    log["with_measured_bmi"] = int(len(df))
    preg = df["ha54"] == 1
    df, bmi = df[~preg], bmi[~preg]
    log["not_pregnant"] = int(len(df))

    out = pd.DataFrame(index=df.index)
    out["dataset_id"] = "nfhs4"
    out["country_id"] = "IND"
    out["survey_year"] = "2015-2016"
    out["seqn"] = df["hhid"].astype(str).str.strip() + "_" + df["hvidx"].astype(int).astype(str)
    out["survey_weight"] = df["hv005"] / 1e6
    out["psu"] = df["hv021"]
    out["strata"] = df["hv023"]

    out["age"] = df["hv105"]
    out["sex"] = df["hv104"].map({1: 1, 2: 0}).astype(float)
    out["bmi"] = bmi
    out["education"] = df["hv106"].where(df["hv106"].between(0, 3))
    out["current_smoker"] = np.nan  # the survey mixes smoking and chewing tobacco
    out["sbp"] = _mean_bp(df, "s")
    out["dbp"] = _mean_bp(df, "d")

    bp_med = pd.Series(np.nan, index=df.index)
    bp_med[df["shb17"] == 0] = 0  # BP never checked
    bp_med[df["shb18"] == 0] = 0  # never told high BP
    bp_med[df["shb19"] == 0] = 0
    bp_med[df["shb19"] == 1] = 1
    out["bp_med"] = bp_med

    dm_dx = pd.Series(np.nan, index=df.index)  # not asked
    out["diabetes_diagnosed"] = dm_dx
    dm_med = pd.Series(False, index=df.index)  # not asked

    out["waist_cm"] = np.nan
    out["physical_activity_met_min"] = np.nan
    out["alcohol_current"] = np.nan
    out["height_cm"] = _valid(df["ha3"], 9990).fillna(_valid(df["hb3"], 9990)) / 10
    out["weight_kg"] = _valid(df["ha2"], 9990).fillna(_valid(df["hb2"], 9990)) / 10

    fasted = (df["shb51"] >= FASTING_HOURS) & (df["shb51"] < 99) & (df["shb52"] >= FASTING_HOURS)
    fpg = _valid(df["shb70"], 900).where(fasted)
    out["fasting_glucose_mgdl"] = fpg
    out["fasting_weight"] = out["survey_weight"].where(fpg.notna())
    out["hba1c_pct"] = np.nan

    out["dm_label"], out["dm_label_source"] = labels.diabetes_label(fpg, dm_dx, dm_med)
    out["dm_label_a1c"] = labels.diabetes_label_a1c(fpg, out["hba1c_pct"], dm_dx, dm_med)
    # Diagnosed diabetes was not asked, so nobody can be labelled "no diabetes" reliably.
    out["dm_label"] = out["dm_label_a1c"] = np.nan
    out["dm_label_source"] = None
    out["htn_label"], out["htn_label_source"] = labels.hypertension_label(
        out["sbp"], out["dbp"], bp_med)

    log["final_rows"] = int(len(out))
    log["fasted_8h"] = int(fasted.sum())
    log["dm_label_available"] = int(out["dm_label"].notna().sum())
    log["htn_label_available"] = int(out["htn_label"].notna().sum())
    return out[OUTPUT_COLUMNS].reset_index(drop=True), log


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    p.add_argument("--pr", type=Path, help="path to IAPR74FL.DTA (overrides --raw-dir)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args(argv)
    pr = a.pr or (find_pr(a.raw_dir) if a.raw_dir.exists() else None)
    if pr is None or not pr.exists():
        print(f"No IAPR74*FL.DTA found in {a.pr or a.raw_dir}. Unzip IAPR74DT.ZIP there "
              "(see docs/data_download.md, DHS section).", file=sys.stderr)
        return 1
    print(f"Reading {pr} (only the needed columns, in chunks; takes a few minutes)")
    df, log = harmonize(read_pr(pr))
    a.out.mkdir(parents=True, exist_ok=True)
    csv = a.out / "nfhs4_harmonized.csv"
    df.to_csv(csv, index=False)
    (a.out / "nfhs4_harmonized_log.json").write_text(json.dumps(log, indent=2))
    print(f"Wrote {csv} ({len(df):,} rows, {df.shape[1]} columns)\n")
    for k, v in log.items():
        print(f"  {k:<26} {v:>9,}")
    print("\n" + summarize(df).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
