"""Build the harmonised Bangladesh DHS 2022 dataset (kept as the untouched final test set).

Needs the DHS Household Member Recode in Stata format, ``BDPR81FL.DTA``:

    python -m src.data.bdhs2022 --pr path/to/BDPR81FL.DTA

Output: ``data/processed/bdhs2022_harmonized.csv``, same columns, exclusions and label rules as
the 2017-18 file (src/data/bdhs.py). DHS terms forbid redistributing the micro-data: the input
and the output stay out of git. Only aggregate results may be shared.

**Do not score a model on this file before the method and its pass rule are committed.**

Differences from 2017-18, checked against the real file (labels and codes):
- Women and men have separate columns: ``wbp``/``sb2``/``ha`` and ``mbp``/``sb3``/``hb``.
- Glucose is ``sb267g``/``sb367g``: mmol/L, 1.11 times higher than the mg/dL columns
  ``sb267``/``sb367``. That factor turns whole-blood into plasma glucose, so the mmol/L columns
  are the plasma values, whatever the labels say. With them and the paper's own rule the diabetes
  rate is close to the published 16.3% (PMC12487037). There are up to three appointments; the answer on the last meal comes from the last one that has an answer.
- BP: three readings. We use the mean of readings 2 and 3, as in every other survey here.
- Smoking and waist were not collected for the same adults, so those columns are missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.bdhs import DEFAULT_OUT, MMOL_TO_MGDL, _valid
from src.harmonization import labels
from src.harmonization.labels import AGE_MAX, AGE_MIN, OUTPUT_COLUMNS, summarize

HOUSEHOLD = ["hhid", "hvidx", "hv005", "hv021", "hv022", "hv104", "hv105", "hv106", "shbpbg", "ha54"]
# our name -> (women's column, men's column)
BY_SEX = {
    "consent": ("wbp2", "mbp2"), "height": ("ha3", "hb3"), "weight": ("ha2", "hb2"),
    "bmi": ("ha40", "hb40"),
    "sbp1": ("wbp9", "mbp9"), "sbp2": ("wbp13", "mbp13"), "sbp3": ("wbp22", "mbp22"),
    "dbp1": ("wbp10", "mbp10"), "dbp2": ("wbp14", "mbp14"), "dbp3": ("wbp23", "mbp23"),
    "bp_told": ("wbp16", "mbp16"), "bp_medicine": ("wbp19", "mbp19"),
    "dm_heard": ("sb232", "sb332"), "dm_told": ("sb236", "sb336"), "dm_medicine": ("sb240", "sb340"),
    "ate1": ("sb263a", "sb363a"), "ate2": ("sb263b", "sb363b"), "ate3": ("sb263c", "sb363c"),
    "glucose": ("sb267g", "sb367g"),
}
COLUMNS = HOUSEHOLD + [c for pair in BY_SEX.values() for c in pair]


def read_pr(path: Path) -> pd.DataFrame:
    return pd.read_stata(path, columns=COLUMNS, convert_categoricals=False)


def _one_column_per_question(raw):
    out = raw[HOUSEHOLD].copy()
    for name, (woman, man) in BY_SEX.items():
        out[name] = raw[woman].where(raw["hv104"] == 2, raw[man])
    return out


def _mean_bp(df, kind):
    r1, r2, r3 = (_valid(df[f"{kind}{i}"], 900) for i in (1, 2, 3))
    return pd.concat([r2, r3], axis=1).mean(axis=1).fillna(r1)


def _yes_no(told, *never):
    """1 yes, 0 no, missing for "don't know" and refused; people never told count as no."""
    out = told.where(told.isin([0, 1])).astype(float)
    for condition in never:
        out = out.mask(out.isna() & condition, 0.0)
    return out


def harmonize(raw: pd.DataFrame, age_max: float = AGE_MAX) -> tuple[pd.DataFrame, dict]:
    log = {"household_members": int(len(raw))}
    df = _one_column_per_question(raw)
    df = df[(df["shbpbg"] == 1) & (df["hv105"] >= 18) & df["consent"].notna()]
    log["biomarker_sample_18plus"] = int(len(df))
    df = df[df["consent"] == 1]
    log["consented"] = int(len(df))
    df = df[df["hv105"].between(AGE_MIN, age_max)]
    log[f"age_{AGE_MIN}_{age_max}"] = int(len(df))
    df = df[df["ha54"] != 1]
    log["not_pregnant"] = int(len(df))

    out = pd.DataFrame(index=df.index)
    out["dataset_id"] = "bdhs2022"
    out["country_id"] = "BGD"
    out["survey_year"] = "2022"
    out["seqn"] = df["hhid"].astype(str).str.strip() + "_" + df["hvidx"].astype(int).astype(str)
    out["survey_weight"] = df["hv005"] / 1e6
    out["psu"] = df["hv021"]
    out["strata"] = df["hv022"]
    out["age"] = df["hv105"]
    out["sex"] = df["hv104"].map({1: 1, 2: 0}).astype(float)
    out["bmi"] = _valid(df["bmi"], 9990) / 100
    out["education"] = df["hv106"].where(df["hv106"].between(0, 3))
    out["sbp"], out["dbp"] = _mean_bp(df, "sbp"), _mean_bp(df, "dbp")
    bp_med = _yes_no(df["bp_medicine"], df["bp_told"] == 0)
    dm_dx = _yes_no(df["dm_told"], df["dm_heard"] == 0)
    out["bp_med"], out["diabetes_diagnosed"] = bp_med, dm_dx
    for missing in ("current_smoker", "waist_cm", "physical_activity_met_min", "alcohol_current",
                    "hba1c_pct"):
        out[missing] = np.nan
    out["height_cm"] = _valid(df["height"], 9990) / 10
    out["weight_kg"] = _valid(df["weight"], 9990) / 10

    fasted = df["ate3"].fillna(df["ate2"]).fillna(df["ate1"]) == 1
    fpg = (_valid(df["glucose"], 900) * MMOL_TO_MGDL).where(fasted)
    out["fasting_glucose_mgdl"] = fpg.round(1)
    out["fasting_weight"] = out["survey_weight"].where(fpg.notna())
    dm_med = df["dm_medicine"] == 1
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
    p.add_argument("--pr", type=Path, required=True, help="path to BDPR81FL.DTA")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args(argv)
    if not a.pr.exists():
        print(f"{a.pr} not found", file=sys.stderr)
        return 1
    df, log = harmonize(read_pr(a.pr))
    a.out.mkdir(parents=True, exist_ok=True)
    csv = a.out / "bdhs2022_harmonized.csv"
    df.to_csv(csv, index=False)
    (a.out / "bdhs2022_harmonized_log.json").write_text(json.dumps(log, indent=2))
    print(f"Wrote {csv} ({len(df):,} rows)")
    for k, v in log.items():
        print(f"  {k:<26} {v:>7,}")
    print("\n" + summarize(df).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
