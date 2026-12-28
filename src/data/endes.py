"""Build the harmonised Peru ENDES dataset (yearly national health survey, INEI, open data).

Needs, for each year, the SPSS files of three modules, in any subfolder of ``<raw>/<year>/``:
CSALUD01 (health questionnaire), RECH0 and RECH1 (household), RECH5 (women's height and weight).

    python -m src.data.endes --raw-dir path/to/endes --out data/processed

Output: ``data/processed/endes_harmonized.csv``, same columns and label rules as the other
surveys, dataset_id = "endes", country_id = "PER". Notes on the source:

- One person aged 15+ per household answers the health questionnaire. Blood pressure is read
  twice (QS903, QS905); we use the mean of both, or the only one.
- Weight and height are not repeated in CSALUD01 for women measured with the household
  (QS902 = 4), so they are taken from RECH5 (HA2, HA3, one implied decimal).
- Education is the four-level household variable HV106.
- On blood pressure medicine: told of high blood pressure (QS102 = 1) and bought the medicine
  (QS104 = 1).
- There is no glucose test, so there is no diabetes label.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.harmonization import labels
from src.harmonization.labels import AGE_MAX, AGE_MIN, OUTPUT_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "data" / "raw" / "endes"
DEFAULT_OUT = ROOT / "data" / "processed"
YES_NO = {1: 1, 2: 0}
FILES = {
    "CSALUD01": ["HHID", "QSNUMERO", "QSSEXO", "QS23", "QS102", "QS104", "QS109", "QS200",
                 "QS201", "QS900", "QS901", "QS903S", "QS903D", "QS905S", "QS905D", "QS907"],
    "RECH0": ["HHID", "HV005", "HV021", "HV022"],
    "RECH1": ["HHID", "HVIDX", "HV104", "HV105", "HV106"],
    "RECH5": ["HHID", "HA0", "HA2", "HA3", "HA54"],
}


def read_file(folder: Path, name: str) -> pd.DataFrame:
    import pyreadstat

    hits = [p for p in sorted(folder.rglob("*"))
            if p.suffix.lower() == ".sav" and p.stem.upper().split("_")[0] == name]
    if not hits:
        raise FileNotFoundError(f"{name}.sav not found under {folder}")
    try:
        df, _ = pyreadstat.read_sav(hits[0])
    except pyreadstat.ReadstatError:  # some years declare the wrong encoding
        df, _ = pyreadstat.read_sav(hits[0], encoding="latin1")
    df.columns = df.columns.str.upper()
    df = df[[c for c in FILES[name] if c in df]].copy()
    df["HHID"] = df["HHID"].astype(str).str.strip()
    return df


def _between(s: pd.Series, low: float, high: float) -> pd.Series:
    return s.where(s.between(low, high))


def harmonize(health, household, members, women, year: int) -> tuple[pd.DataFrame, dict]:
    log = {"households": int(len(health)), "answered": int(health["QS23"].notna().sum())}
    df = health.merge(household, on="HHID", how="left", validate="many_to_one")
    df = df.merge(members, left_on=["HHID", "QSNUMERO"], right_on=["HHID", "HVIDX"], how="left",
                  validate="one_to_one")
    df = df.merge(women, left_on=["HHID", "QSNUMERO"], right_on=["HHID", "HA0"], how="left",
                  validate="one_to_one")
    df = df[df["QS23"].notna()]
    log["same_sex_in_household_file"] = float((df["HV104"] == df["QSSEXO"]).mean().round(4))
    df = df[df["QS23"].between(AGE_MIN, AGE_MAX)]
    log[f"age_{AGE_MIN}_{AGE_MAX}"] = int(len(df))
    df = df[df["HA54"] != 1]
    log["not_pregnant"] = int(len(df))

    out = pd.DataFrame(index=df.index)
    out["dataset_id"], out["country_id"], out["survey_year"] = "endes", "PER", str(year)
    out["seqn"] = f"{year}_" + df["HHID"] + "_" + df["QSNUMERO"].astype(int).astype(str)
    out["survey_weight"] = df["HV005"] / 1e6
    out["fasting_weight"] = np.nan
    out["psu"], out["strata"] = df["HV021"], df["HV022"]
    out["age"] = df["QS23"]
    out["sex"] = df["QSSEXO"].map({1: 1, 2: 0}).astype(float)
    out["education"] = df["HV106"].where(df["HV106"].between(0, 3))
    weight = _between(df["QS900"], 20, 250).fillna(_between(df["HA2"] / 10, 20, 250))
    height = _between(df["QS901"], 100, 220).fillna(_between(df["HA3"] / 10, 100, 220))
    out["weight_kg"], out["height_cm"] = weight, height
    out["bmi"] = _between(weight / (height / 100) ** 2, 10, 80).round(2)
    out["waist_cm"] = _between(df["QS907"], 40, 200) if "QS907" in df else np.nan
    smoker = df["QS201"].map(YES_NO)
    out["current_smoker"] = smoker.mask(df["QS200"] == 2, 0)
    for name, column in (("sbp", "S"), ("dbp", "D")):
        low, high = (60, 280) if name == "sbp" else (30, 200)
        readings = [_between(df[f"QS90{k}{column}"], low, high) for k in (3, 5)]
        out[name] = pd.concat(readings, axis=1).mean(axis=1)
    told = df["QS102"].map(YES_NO)
    out["bp_med"] = df["QS104"].map(YES_NO).where(told == 1).mask(told == 0, 0)
    out["diabetes_diagnosed"] = df["QS109"].map(YES_NO)
    out["htn_label"], out["htn_label_source"] = labels.hypertension_label(
        out["sbp"], out["dbp"], out["bp_med"])
    log["htn_label_available"] = int(out["htn_label"].notna().sum())
    return out.reindex(columns=OUTPUT_COLUMNS).reset_index(drop=True), log


def build(raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    years = sorted(p for p in raw_dir.iterdir() if p.is_dir() and p.name.isdigit())
    parts, log = [], {}
    for folder in years:
        part, log[folder.name] = harmonize(*(read_file(folder, f) for f in FILES),
                                           year=int(folder.name))
        parts.append(part)
    if not parts:
        raise FileNotFoundError(f"No year folders in {raw_dir}")
    return pd.concat(parts, ignore_index=True), log


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args(argv)
    df, log = build(a.raw_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "endes_harmonized.csv", index=False)
    (a.out / "endes_harmonized_log.json").write_text(json.dumps(log, indent=2))
    print(f"Wrote {len(df):,} rows")
    print(pd.DataFrame(log).T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
