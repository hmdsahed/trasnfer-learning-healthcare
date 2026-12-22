"""Build the harmonised India NFHS-5 (DHS 2019-21) dataset, an extra source domain.

Needs the Household Member Recode in Stata format, ``IAPR7EFL.DTA`` (about 2 GB,
inside ``IAPR7EDT.ZIP``). Unzip it into ``data/raw/dhs_india/`` (or Drive
``thesis_data/raw/dhs_india``); subfolders are searched. Then:

    python -m src.data.nfhs5
    python -m src.data.nfhs5 --raw-dir path/to/dhs_india --out data/processed

Only the needed columns are read, in chunks, so it runs in Colab's memory.
Output: ``data/processed/nfhs5_harmonized.csv``, same columns and label rules as the
other datasets, dataset_id = "nfhs5", country_id = "IND".

DHS terms forbid redistributing the micro-data: input and output stay out of git.

Checked against the real file:
- BP and glucose were measured for every household member aged 15+ (about 2 million
  people). BMI exists only for women aged 15-49 and for men aged 15-54 in the male
  subsample, so we keep adults 18-69 **with a measured BMI** (BMI is a core feature):
  women 18-49 and men 18-54, about 88% women. Ages 50/55-69 are not represented.
- Glucose (shb74, mg/dL; 995-998 special codes) is a *random* finger-prick test. Only
  1.4% had not eaten or drunk for 8+ hours (shb53, shb54). As everywhere else,
  ``dm_label`` is given only to those fasted people, so the India diabetes label rests
  on a small, self-selected group (about 10,000 with BMI). Hypertension is the clean
  comparison.
- sh25 "smokes or uses tobacco" includes chewing tobacco, so it is not mapped to
  ``current_smoker`` (which is cigarettes in NHANES/KNHANES; Bangladesh has none).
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
    "sh26", "ha40", "ha2", "ha3", "ha54", "hb40", "hb2", "hb3",
    "shb18s", "shb18d", "shb25s", "shb25d", "shb29s", "shb29d",
    "shb19", "shb20", "shb21", "shb53", "shb54", "shb55", "shb56", "shb57", "shb74",
]


def find_pr(raw_dir: Path) -> Path | None:
    hits = sorted(p for p in raw_dir.rglob("*")
                  if p.is_file() and p.name.upper().startswith("IAPR7") and p.suffix.upper() == ".DTA")
    return hits[0] if hits else None


def read_pr(path: Path, chunksize: int = 300_000) -> pd.DataFrame:
    parts = []
    with pd.read_stata(path, columns=COLUMNS, convert_categoricals=False,
                       iterator=True, chunksize=chunksize) as reader:
        for chunk in reader:
            # keep only adults with BP or glucose data, to save memory
            keep = chunk["hv105"].between(AGE_MIN, AGE_MAX) & (
                chunk["shb18s"].notna() | chunk["shb74"].notna())
            parts.append(chunk[keep])
    return pd.concat(parts, ignore_index=True)


def _valid(s: pd.Series, upper: float) -> pd.Series:
    return s.where(s < upper)


def _mean_bp(df: pd.DataFrame, side: str) -> pd.Series:
    # 994-996 special codes; a reading of 0 is a recording error (a few hundred cases)
    r1, r2, r3 = (_valid(df[f"{v}{side}"], 900).where(lambda x: x > 0)
                  for v in ("shb18", "shb25", "shb29"))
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
    out["dataset_id"] = "nfhs5"
    out["country_id"] = "IND"
    out["survey_year"] = "2019-2021"
    out["seqn"] = df["hhid"].astype(str).str.strip() + "_" + df["hvidx"].astype(int).astype(str)
    out["survey_weight"] = df["hv005"] / 1e6
    out["psu"] = df["hv021"]
    out["strata"] = df["hv023"]

    out["age"] = df["hv105"]
    out["sex"] = df["hv104"].map({1: 1, 2: 0}).astype(float)
    out["bmi"] = bmi
    out["education"] = df["hv106"].where(df["hv106"].between(0, 3))
    out["current_smoker"] = np.nan  # sh25 mixes smoking and chewing tobacco
    out["sbp"] = _mean_bp(df, "s")
    out["dbp"] = _mean_bp(df, "d")

    bp_med = pd.Series(np.nan, index=df.index)
    bp_med[df["shb19"] == 0] = 0  # BP never checked
    bp_med[df["shb20"] == 0] = 0  # never told high BP
    bp_med[df["shb21"] == 0] = 0
    bp_med[df["shb21"] == 1] = 1
    out["bp_med"] = bp_med

    dm_dx = pd.Series(np.nan, index=df.index)
    dm_dx[df["shb55"] == 0] = 0  # glucose never checked
    dm_dx[df["shb56"] == 0] = 0
    dm_dx[df["shb56"] == 1] = 1
    out["diabetes_diagnosed"] = dm_dx
    dm_med = df["shb57"] == 1

    out["waist_cm"] = np.nan
    out["physical_activity_met_min"] = np.nan
    out["alcohol_current"] = df["sh26"].where(df["sh26"].isin([0, 1]))  # "drinks alcohol"
    out["height_cm"] = _valid(df["ha3"], 9990).fillna(_valid(df["hb3"], 9990)) / 10
    out["weight_kg"] = _valid(df["ha2"], 9990).fillna(_valid(df["hb2"], 9990)) / 10

    fasted = (df["shb53"] >= FASTING_HOURS) & (df["shb53"] < 99) & (df["shb54"] >= FASTING_HOURS)
    fpg = _valid(df["shb74"], 900).where(fasted)
    out["fasting_glucose_mgdl"] = fpg
    out["fasting_weight"] = out["survey_weight"].where(fpg.notna())
    out["hba1c_pct"] = np.nan

    out["dm_label"], out["dm_label_source"] = labels.diabetes_label(fpg, dm_dx, dm_med)
    out["dm_label_a1c"] = labels.diabetes_label_a1c(fpg, out["hba1c_pct"], dm_dx, dm_med)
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
    p.add_argument("--pr", type=Path, help="path to IAPR7EFL.DTA (overrides --raw-dir)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args(argv)
    pr = a.pr or (find_pr(a.raw_dir) if a.raw_dir.exists() else None)
    if pr is None or not pr.exists():
        print(f"No IAPR7*FL.DTA found in {a.pr or a.raw_dir}. Unzip IAPR7EDT.ZIP there "
              "(see docs/data_download.md, DHS section).", file=sys.stderr)
        return 1
    print(f"Reading {pr} (only the needed columns, in chunks; takes a few minutes)")
    df, log = harmonize(read_pr(pr))
    a.out.mkdir(parents=True, exist_ok=True)
    csv = a.out / "nfhs5_harmonized.csv"
    df.to_csv(csv, index=False)
    (a.out / "nfhs5_harmonized_log.json").write_text(json.dumps(log, indent=2))
    print(f"Wrote {csv} ({len(df):,} rows, {df.shape[1]} columns)\n")
    for k, v in log.items():
        print(f"  {k:<26} {v:>9,}")
    print("\n" + summarize(df).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
