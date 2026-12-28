"""Build the harmonised Nepal DHS datasets, 2016 and 2022.

Needs the Household Member Recodes in Stata format, ``NPPR7HFL.DTA`` (2016) and
``NPPR82FL.DTA`` (2022). Then:

    python -m src.data.ndhs --year 2016 --pr path/to/NPPR7HFL.DTA --out data/processed
    python -m src.data.ndhs --year 2022 --pr path/to/NPPR82FL.DTA --out data/processed

Output: ``ndhs2016_harmonized.csv`` and ``ndhs2022_harmonized.csv``, same columns and
label rules as the other datasets, country_id = "NPL".

DHS terms forbid redistributing the micro-data: input and output stay out of git.

Checked against the real files (variable labels and codes):
- Blood pressure was measured for women and men aged 15+ in a subsample of households, in
  separate variables for women and men. We keep adults 18-69.
- Three readings (994-996 special codes). We use the mean of readings 2 and 3.
- 2016 asks "told 2 or more times"; 2022 asks "ever diagnosed". In 2022 the medicine
  question was asked only of people who had been diagnosed.
- Glucose and diagnosed diabetes were not collected, so diabetes labels are missing.
- Cigarettes were asked only up to age 49 in the household file, so smoking is not mapped.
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
DEFAULT_OUT = ROOT / "data" / "processed"

# per sex (hv104): three (systolic, diastolic) readings, ever checked, told, medicine, BMI module
VARIABLES = {
    2016: {
        2: ([("shb219s", "shb219d"), ("shb226s", "shb226d"), ("shb230s", "shb230d")],
            "shb220", "shb221", "shb222", "ha"),
        1: ([("shb319s", "shb319d"), ("shb326s", "shb326d"), ("shb330s", "shb330d")],
            "shb320", "shb321", "shb322", "hb"),
    },
    2022: {
        2: ([("wbp9", "wbp10"), ("wbp13", "wbp14"), ("wbp22", "wbp23")],
            "wbp15", "wbp16", "wbp19", "ha"),
        1: ([("mbp9", "mbp10"), ("mbp13", "mbp14"), ("mbp22", "mbp23")],
            "mbp15", "mbp16", "mbp19", "hb"),
    },
}
COMMON = ["hhid", "hvidx", "hv005", "hv021", "hv022", "hv104", "hv105", "hv106", "ha54"]


def columns(year: int) -> list[str]:
    out = list(COMMON)
    for readings, checked, told, medicine, module in VARIABLES[year].values():
        out += [v for pair in readings for v in pair] + [checked, told, medicine]
        out += [f"{module}2", f"{module}3", f"{module}40"]
    return out


def _valid(s: pd.Series, upper: float) -> pd.Series:
    """Drop DHS special codes by keeping values below `upper`."""
    return s.where(s < upper)


def harmonize(raw: pd.DataFrame, year: int) -> tuple[pd.DataFrame, dict]:
    log = {"household_members": int(len(raw))}
    parts = []
    for sex, (readings, checked, told, medicine, module) in VARIABLES[year].items():
        df = raw[(raw["hv104"] == sex) & raw[readings[0][0]].notna()]
        part = df[COMMON].copy()
        for side, name in enumerate(("sbp", "dbp")):
            r1, r2, r3 = (_valid(df[pair[side]], 900) for pair in readings)
            part[name] = pd.concat([r2, r3], axis=1).mean(axis=1).fillna(r1)
        bp_med = pd.Series(np.nan, index=df.index)
        bp_med[(df[checked] == 0) | (df[told] == 0) | (df[medicine] == 0)] = 0
        bp_med[df[medicine] == 1] = 1
        part["bp_med"] = bp_med
        part["bmi"] = _valid(df[f"{module}40"], 9990) / 100
        part["weight_kg"] = _valid(df[f"{module}2"], 9990) / 10
        part["height_cm"] = _valid(df[f"{module}3"], 9990) / 10
        parts.append(part)
    df = pd.concat(parts)
    log["blood_pressure_sample"] = int(len(df))
    df = df[df["hv105"].between(AGE_MIN, AGE_MAX)]
    log[f"age_{AGE_MIN}_{AGE_MAX}"] = int(len(df))
    df = df[df["ha54"] != 1]
    log["not_pregnant"] = int(len(df))

    out = pd.DataFrame(np.nan, index=df.index, columns=OUTPUT_COLUMNS)
    out["dataset_id"] = f"ndhs{year}"
    out["country_id"] = "NPL"
    out["survey_year"] = str(year)
    out["seqn"] = df["hhid"].astype(str).str.strip() + "_" + df["hvidx"].astype(int).astype(str)
    out["survey_weight"] = df["hv005"] / 1e6
    out["psu"] = df["hv021"]
    out["strata"] = df["hv022"]
    out["age"] = df["hv105"]
    out["sex"] = (df["hv104"] == 1).astype(float)
    out["education"] = df["hv106"].where(df["hv106"].between(0, 3))
    for name in ("bmi", "weight_kg", "height_cm", "sbp", "dbp", "bp_med"):
        out[name] = df[name]
    out["htn_label"], out["htn_label_source"] = labels.hypertension_label(
        out["sbp"], out["dbp"], out["bp_med"])

    log["final_rows"] = int(len(out))
    log["htn_label_available"] = int(out["htn_label"].notna().sum())
    return out.reset_index(drop=True), log


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--year", type=int, required=True, choices=sorted(VARIABLES))
    p.add_argument("--pr", type=Path, required=True, help="path to the household member file")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args(argv)
    raw = pd.read_stata(a.pr, columns=columns(a.year), convert_categoricals=False)
    df, log = harmonize(raw, a.year)
    a.out.mkdir(parents=True, exist_ok=True)
    csv = a.out / f"ndhs{a.year}_harmonized.csv"
    df.to_csv(csv, index=False)
    (a.out / f"ndhs{a.year}_harmonized_log.json").write_text(json.dumps(log, indent=2))
    print(f"Wrote {csv} ({len(df):,} rows, {df.shape[1]} columns)\n")
    for k, v in log.items():
        print(f"  {k:<26} {v:>7,}")
    print("\n" + summarize(df).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
