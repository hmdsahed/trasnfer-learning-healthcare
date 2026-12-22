"""Build the harmonised Bangladesh DHS 2017-18 dataset (the low-resource target).

Needs the DHS Household Member Recode (PR) in Stata format, which contains the adult
biomarker module (blood pressure, fasting glucose, height, weight). Unzip the DHS
download into ``data/raw/dhs_bangladesh/`` (or Drive ``thesis_data/raw/dhs_bangladesh``),
keeping the folders from the zip, e.g. ``dhs_bangladesh/BDPR7RDT/BDPR7RFL.DTA``; the
loader searches subfolders. See docs/data_download.md, then run:

    python -m src.data.bdhs
    python -m src.data.bdhs --raw-dir path/to/dhs_bangladesh --out data/processed
    python -m src.data.bdhs --pr path/to/BDPR7RFL.DTA      # or point at the file itself

Output: ``data/processed/bdhs2017_harmonized.csv``, same columns and the same label
rules as NHANES and KNHANES (src/harmonization/labels.py), dataset_id = "bdhs2017",
country_id = "BGD".

DHS terms forbid redistributing the micro-data: the input and the output stay out of
git and out of anything published. Only aggregate results may be shared.

Checked against the real file (variable labels and codes):
- Biomarker sample: every household member aged 18+ in the households selected for the
  biomarker module (``shelig`` = 1, about a quarter of households; 14,706 adults).
- BP: three readings (sb315, sb323, sb332); 994 refused, 995 technical, 996 other.
  We use the mean of readings 2 and 3, as for NHANES and KNHANES.
- Glucose: ``sb335b`` = plasma-equivalent glucose in mmol/L x 10 (994-996 special
  codes). Valid as fasting only if ``sb334h`` = 1 (last ate 8 hours or more ago).
- Height/weight: x 10 (9994-9996 special codes). BMI ``sbbm`` x 100 (9998 flagged).
- Smoking, waist, physical activity and alcohol were NOT collected for this module
  (the women's file has the tobacco questions marked "na" and there is no men's
  smoking data in the PR file), so those columns are missing.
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
DEFAULT_RAW = ROOT / "data" / "raw" / "dhs_bangladesh"
DEFAULT_OUT = ROOT / "data" / "processed"
MMOL_TO_MGDL = 18.016

COLUMNS = [
    "hhid", "hvidx", "hv001", "hv002", "hv005", "hv021", "hv022", "hv025",
    "hv104", "hv105", "shelig",
    "sb304b", "sb3prg", "sb304c", "sb304d", "sbbm", "sb306", "sb310",
    "sb315a", "sb315b", "sb323a", "sb323b", "sb332a", "sb332b",
    "sb316", "sb317b", "sb318a",
    "sb324", "sb325", "sb326b", "sb327a",
    "sb334h", "sb335b",
]


def find_pr(raw_dir: Path) -> Path | None:
    """Find the Bangladesh 2017-18 PR Stata file (BDPR7xFL.DTA) anywhere under raw_dir."""
    hits = sorted(p for p in raw_dir.rglob("*")
                  if p.is_file() and p.name.upper().startswith("BDPR7") and p.suffix.upper() == ".DTA")
    return hits[0] if hits else None


def read_pr(path: Path) -> pd.DataFrame:
    return pd.read_stata(path, columns=COLUMNS, convert_categoricals=False)


def _valid(s: pd.Series, upper: float) -> pd.Series:
    """Drop DHS special codes (994-996, 9994-9998...) by keeping values below `upper`."""
    return s.where(s < upper)


def _mean_bp(df: pd.DataFrame, side: str) -> pd.Series:
    r1, r2, r3 = (_valid(df[f"{v}{side}"], 900) for v in ("sb315", "sb323", "sb332"))
    later = pd.concat([r2, r3], axis=1).mean(axis=1)
    return later.fillna(r1)


def harmonize(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"household_members": int(len(raw))}
    df = raw[(raw["shelig"] == 1) & raw["sb310"].notna()]
    log["biomarker_sample_18plus"] = int(len(df))
    df = df[df["sb310"] == 1]  # consent for BP measurement granted
    log["consented"] = int(len(df))
    df = df[df["hv105"].between(AGE_MIN, AGE_MAX)]
    log[f"age_{AGE_MIN}_{AGE_MAX}"] = int(len(df))
    df = df[(df["sb304b"] != 1) & (df["sb3prg"] != 1)]
    log["not_pregnant"] = int(len(df))

    out = pd.DataFrame(index=df.index)
    out["dataset_id"] = "bdhs2017"
    out["country_id"] = "BGD"
    out["survey_year"] = "2017-2018"
    out["seqn"] = df["hhid"].astype(str).str.strip() + "_" + df["hvidx"].astype(int).astype(str)
    out["survey_weight"] = df["hv005"] / 1e6  # household weight; DHS has no separate biomarker weight here
    out["psu"] = df["hv021"]
    out["strata"] = df["hv022"]

    out["age"] = df["hv105"]
    out["sex"] = df["hv104"].map({1: 1, 2: 0}).astype(float)
    out["bmi"] = _valid(df["sbbm"], 9990) / 100
    out["education"] = df["sb306"].where(df["sb306"].between(0, 3))  # 0 none ... 3 college+
    out["current_smoker"] = np.nan  # not collected in this module
    out["sbp"] = _mean_bp(df, "a")
    out["dbp"] = _mean_bp(df, "b")

    bp_med = pd.Series(np.nan, index=df.index)
    bp_med[df["sb316"] == 0] = 0  # BP never checked -> never told, no medicine
    bp_med[df["sb317b"] == 0] = 0  # never told high BP
    bp_med[df["sb318a"] == 0] = 0
    bp_med[df["sb318a"] == 1] = 1
    out["bp_med"] = bp_med

    dm_dx = pd.Series(np.nan, index=df.index)
    dm_dx[df["sb324"] == 0] = 0  # never heard of diabetes -> never told
    dm_dx[df["sb325"] == 0] = 0  # glucose never measured -> never told
    dm_dx[df["sb326b"] == 0] = 0
    dm_dx[df["sb326b"] == 1] = 1
    out["diabetes_diagnosed"] = dm_dx
    dm_med = df["sb327a"] == 1

    out["waist_cm"] = np.nan
    out["physical_activity_met_min"] = np.nan
    out["alcohol_current"] = np.nan
    out["height_cm"] = _valid(df["sb304d"], 9990) / 10
    out["weight_kg"] = _valid(df["sb304c"], 9990) / 10

    fasted = df["sb334h"] == 1
    fpg = (_valid(df["sb335b"], 900) / 10 * MMOL_TO_MGDL).where(fasted)
    out["fasting_glucose_mgdl"] = fpg.round(1)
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
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW,
                   help="folder holding the unzipped DHS files (subfolders are searched)")
    p.add_argument("--pr", type=Path, help="path to BDPR7RFL.DTA (overrides --raw-dir)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args(argv)
    pr = a.pr or (find_pr(a.raw_dir) if a.raw_dir.exists() else None)
    if pr is None or not pr.exists():
        print(f"No BDPR7*FL.DTA found in {a.pr or a.raw_dir}. Unzip BDPR7RDT.ZIP there "
              "(see docs/data_download.md, DHS section).", file=sys.stderr)
        return 1
    print(f"Reading {pr}")
    df, log = harmonize(read_pr(pr))
    a.out.mkdir(parents=True, exist_ok=True)
    csv = a.out / "bdhs2017_harmonized.csv"
    df.to_csv(csv, index=False)
    (a.out / "bdhs2017_harmonized_log.json").write_text(json.dumps(log, indent=2))
    print(f"Wrote {csv} ({len(df):,} rows, {df.shape[1]} columns)\n")
    print("Exclusion steps:")
    for k, v in log.items():
        print(f"  {k:<26} {v:>7,}")
    print("\n" + summarize(df).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
