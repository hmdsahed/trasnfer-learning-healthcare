"""Build the harmonised NHANES dataset (shared feature schema + labels).

Reads the XPT files fetched by ``src.data.download_nhanes`` and writes one row per
examined adult (18-69, not pregnant) to ``data/processed/nhanes_harmonized.csv``.

Usage (from the repository root):
    python -m src.data.nhanes
    python -m src.data.nhanes --raw-dir data/raw/nhanes --out data/processed

Feature definitions follow docs/feature_dictionary.md. Variable codes were checked
against the 2017-2018 NHANES codebooks (and ALQ for 2011-2016, which differs).

Labels (pre-screening; lab values build labels only, never features):
    dm_label  = main diabetes label, comparable with STEPS and DHS (fasting glucose).
                Defined ONLY for the fasting subsample (WTSAF2YR > 0), for positives
                and negatives alike: 1 if fasting glucose >= 126 mg/dL or self-reported
                diagnosis (DIQ010) or diabetes medication (DIQ050 / DIQ070), else 0.
                Everyone outside the fasting subsample gets missing. (Labelling
                diagnosed people outside the subsample but not undiagnosed ones would
                over-represent positives.)
    dm_label_a1c = sensitivity label for (almost) everyone examined: 1 if HbA1c >= 6.5%
                or fasting glucose >= 126 or diagnosed or on medication; 0 if HbA1c
                was measured and none of these apply. Not available in STEPS/DHS.
    htn_label = 1 if mean SBP >= 140 or mean DBP >= 90 or taking prescribed BP
                medicine (BPQ050A); 0 if measured below both thresholds and not on
                medicine; otherwise missing.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.download_nhanes import CYCLES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "data" / "raw" / "nhanes"
DEFAULT_OUT = ROOT / "data" / "processed"

AGE_MIN, AGE_MAX = 18, 69
FPG_DIABETES = 126.0  # mg/dL
HBA1C_DIABETES = 6.5  # %
SBP_HTN, DBP_HTN = 140.0, 90.0

# Columns needed from each component (missing ones become NaN with a warning).
COLUMNS = {
    "DEMO": ["SEQN", "RIDSTATR", "RIAGENDR", "RIDAGEYR", "DMDEDUC2", "RIDEXPRG",
             "WTMEC2YR", "SDMVPSU", "SDMVSTRA"],
    "BMX": ["SEQN", "BMXWT", "BMXHT", "BMXBMI", "BMXWAIST"],
    "BPX": ["SEQN"] + [f"BPXSY{i}" for i in range(1, 5)] + [f"BPXDI{i}" for i in range(1, 5)],
    "BPQ": ["SEQN", "BPQ020", "BPQ040A", "BPQ050A"],
    "DIQ": ["SEQN", "DIQ010", "DIQ050", "DIQ070"],
    "GLU": ["SEQN", "LBXGLU", "WTSAF2YR"],
    "GHB": ["SEQN", "LBXGH"],
    "SMQ": ["SEQN", "SMQ020", "SMQ040"],
    "PAQ": ["SEQN", "PAQ605", "PAQ610", "PAD615", "PAQ620", "PAQ625", "PAD630",
            "PAQ635", "PAQ640", "PAD645", "PAQ650", "PAQ655", "PAD660",
            "PAQ665", "PAQ670", "PAD675"],
    "ALQ": ["SEQN", "ALQ101", "ALQ110", "ALQ120Q", "ALQ120U", "ALQ111", "ALQ121"],
}

# DMDEDUC2 -> 0 none, 1 primary, 2 secondary, 3 higher.
# NHANES has no separate "no schooling" code, so "< 9th grade" maps to primary.
EDUCATION_MAP = {1: 1, 2: 2, 3: 2, 4: 3, 5: 3}

# Physical activity domains: (yes/no, days per week, minutes per day, MET value), GPAQ scoring.
PA_DOMAINS = [
    ("PAQ605", "PAQ610", "PAD615", 8.0),  # vigorous work
    ("PAQ620", "PAQ625", "PAD630", 4.0),  # moderate work
    ("PAQ635", "PAQ640", "PAD645", 4.0),  # walk / bicycle for transport
    ("PAQ650", "PAQ655", "PAD660", 8.0),  # vigorous recreation
    ("PAQ665", "PAQ670", "PAD675", 4.0),  # moderate recreation
]

OUTPUT_COLUMNS = [
    # metadata
    "dataset_id", "country_id", "survey_year", "seqn", "survey_weight", "fasting_weight",
    "psu", "strata",
    # core features
    "age", "sex", "bmi", "education", "current_smoker", "sbp", "dbp", "bp_med",
    "diabetes_diagnosed",
    # extended features
    "waist_cm", "physical_activity_met_min", "alcohol_current",
    # helpers for feature engineering
    "height_cm", "weight_kg",
    # labels (never use as features for their own task)
    "dm_label", "dm_label_source", "dm_label_a1c", "htn_label", "htn_label_source",
    # lab values kept for checks / sensitivity analyses only, not predictors
    "fasting_glucose_mgdl", "hba1c_pct",
]


def read_xpt(path: Path) -> pd.DataFrame:
    """Read an NHANES XPT file. Tiny floats (~5e-79) that pandas returns for 0 are fixed."""
    df = pd.read_sas(path, format="xport", encoding="utf-8")
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-10, 0.0)
    return df


def load_component(raw_dir: Path, cycle: str, comp: str, reader=read_xpt) -> pd.DataFrame:
    suffix = CYCLES[cycle][1]
    path = raw_dir / cycle / f"{comp}_{suffix}.xpt"
    cols = COLUMNS[comp]
    if not path.exists():
        warnings.warn(f"{path} not found; its variables will be missing")
        return pd.DataFrame(columns=["SEQN"])
    df = reader(path)
    present = [c for c in cols if c in df.columns]
    return df[present]


def merge_cycle(raw_dir: Path, cycle: str, reader=read_xpt) -> pd.DataFrame:
    df = load_component(raw_dir, cycle, "DEMO", reader)
    if df.empty:
        raise FileNotFoundError(f"DEMO file missing for {cycle}; run src.data.download_nhanes first")
    for comp in COLUMNS:
        if comp == "DEMO":
            continue
        df = df.merge(load_component(raw_dir, cycle, comp, reader), on="SEQN", how="left")
    for comp, cols in COLUMNS.items():
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
    df["survey_year"] = cycle
    return df


def _mean_reading(df: pd.DataFrame, prefix: str, zero_is_missing: bool) -> pd.Series:
    """Mean of readings 2-4 where available, else reading 1 (NHANES protocol)."""
    r = df[[f"{prefix}{i}" for i in range(1, 5)]].astype(float)
    if zero_is_missing:
        r = r.mask(r <= 0)
    later = r.iloc[:, 1:].mean(axis=1)
    return later.fillna(r.iloc[:, 0])


def _physical_activity(df: pd.DataFrame) -> pd.Series:
    total = pd.Series(0.0, index=df.index)
    minutes = pd.Series(0.0, index=df.index)  # minutes per week
    for yes, days, mins, met in PA_DOMAINS:
        d = df[days].where(df[days].between(1, 7))
        m = df[mins].where(df[mins].between(1, 1440))
        domain = pd.Series(np.nan, index=df.index)
        domain[df[yes] == 2] = 0.0
        active = df[yes] == 1
        domain[active] = (d * m * met)[active]
        total = total + domain  # any unknown domain makes the total unknown
        minutes = minutes + (domain / met)
    # GPAQ cleaning rule: more than 16 hours of activity per day is implausible.
    return total.mask(minutes / 7 > 960)


def _alcohol_current(df: pd.DataFrame) -> pd.Series:
    """Drank alcohol at least once a month in the past 12 months.

    2017-2018: ALQ111 / ALQ121. 2011-2016: ALQ101 / ALQ110 / ALQ120Q+ALQ120U.
    Note: STEPS uses "past 30 days"; this is the closest NHANES equivalent.
    """
    out = pd.Series(np.nan, index=df.index)
    # 2017-2018 instrument
    new = df["ALQ111"].notna() | df["ALQ121"].notna()
    out[new & (df["ALQ111"] == 2)] = 0
    out[new & df["ALQ121"].isin([0, 8, 9, 10])] = 0
    out[new & df["ALQ121"].between(1, 7)] = 1
    # 2011-2016 instrument
    old = ~new & (df["ALQ101"].notna() | df["ALQ110"].notna() | df["ALQ120Q"].notna())
    out[old & (df["ALQ110"] == 2)] = 0  # fewer than 12 drinks in lifetime
    per_unit = df["ALQ120U"].map({1: 52.0, 2: 12.0, 3: 1.0})
    q = df["ALQ120Q"].where(df["ALQ120Q"].between(0, 366))
    per_year = q * per_unit
    per_year[q == 0] = 0.0
    known = old & per_year.notna()
    out[known] = (per_year[known] >= 12).astype(float)
    return out


def harmonize(raw: pd.DataFrame, n_cycles: int) -> tuple[pd.DataFrame, dict]:
    """Apply exclusions and map NHANES variables to the shared schema."""
    log = {"merged_rows": int(len(raw))}
    df = raw[raw["RIDSTATR"] == 2].copy()
    log["examined_in_MEC"] = int(len(df))
    df = df[df["RIDAGEYR"].between(AGE_MIN, AGE_MAX)]
    log[f"age_{AGE_MIN}_{AGE_MAX}"] = int(len(df))
    df = df[df["RIDEXPRG"] != 1]
    log["not_pregnant"] = int(len(df))

    out = pd.DataFrame(index=df.index)
    out["dataset_id"] = "nhanes"
    out["country_id"] = "USA"
    out["survey_year"] = df["survey_year"]
    out["seqn"] = df["SEQN"].astype("int64")
    out["survey_weight"] = df["WTMEC2YR"] / n_cycles
    out["psu"] = df["SDMVPSU"]
    out["strata"] = df["SDMVSTRA"]

    out["age"] = df["RIDAGEYR"]
    out["sex"] = df["RIAGENDR"].map({1: 1, 2: 0})
    out["bmi"] = df["BMXBMI"]
    out["education"] = df["DMDEDUC2"].map(EDUCATION_MAP)  # asked of 20+ only

    smoker = pd.Series(np.nan, index=df.index)
    smoker[df["SMQ020"] == 2] = 0
    smoker[df["SMQ040"] == 3] = 0
    smoker[df["SMQ040"].isin([1, 2])] = 1
    out["current_smoker"] = smoker

    out["sbp"] = _mean_reading(df, "BPXSY", zero_is_missing=False)
    out["dbp"] = _mean_reading(df, "BPXDI", zero_is_missing=True)

    bp_med = pd.Series(np.nan, index=df.index)
    bp_med[df["BPQ020"] == 2] = 0
    bp_med[df["BPQ040A"] == 2] = 0
    bp_med[df["BPQ050A"] == 2] = 0
    bp_med[df["BPQ050A"] == 1] = 1
    out["bp_med"] = bp_med

    dm_dx = df["DIQ010"].map({1: 1.0, 2: 0.0, 3: 0.0})  # borderline = not diagnosed
    out["diabetes_diagnosed"] = dm_dx

    out["waist_cm"] = df["BMXWAIST"]
    out["physical_activity_met_min"] = _physical_activity(df)
    out["alcohol_current"] = _alcohol_current(df)
    out["height_cm"] = df["BMXHT"]
    out["weight_kg"] = df["BMXWT"]

    # Fasting glucose is valid only with a positive fasting weight (8-24 h fast).
    fasting_ok = df["WTSAF2YR"] > 0
    fpg = df["LBXGLU"].where(fasting_ok)
    out["fasting_glucose_mgdl"] = fpg
    out["fasting_weight"] = df["WTSAF2YR"].where(fasting_ok) / n_cycles
    out["hba1c_pct"] = df["LBXGH"]

    # Diabetes labels. Positives and negatives must come from the same measured
    # group, otherwise diagnosed people are over-represented (selection bias).
    dm_med = (df["DIQ050"] == 1) | (df["DIQ070"] == 1)
    diagnosed = (dm_dx == 1) | dm_med
    unclear_dx = ~diagnosed & dm_dx.isna()  # refused / don't know: status unclear

    def _label(measured: pd.Series, high: pd.Series, lab_name: str):
        lab = pd.Series(np.nan, index=df.index)
        lab[measured] = 0.0
        lab[measured & (high | diagnosed)] = 1.0
        lab[measured & unclear_dx & ~high] = np.nan
        src = pd.Series(pd.NA, index=df.index, dtype="object")
        src[lab.notna()] = lab_name
        src[lab.notna() & dm_med & ~high] = "medication"
        src[lab.notna() & (dm_dx == 1) & ~high] = "self_report"
        return lab, src

    out["dm_label"], out["dm_label_source"] = _label(
        fpg.notna(), fpg >= FPG_DIABETES, "fasting_glucose")
    a1c = df["LBXGH"]
    a1c_measured = a1c.notna() | fpg.notna()
    a1c_high = (a1c >= HBA1C_DIABETES) | (fpg >= FPG_DIABETES)
    out["dm_label_a1c"], _ = _label(a1c_measured, a1c_high, "lab")

    # Hypertension label
    sbp, dbp = out["sbp"], out["dbp"]
    high = (sbp >= SBP_HTN) | (dbp >= DBP_HTN)
    normal = sbp.notna() & (sbp < SBP_HTN) & ~(dbp >= DBP_HTN)
    htn = pd.Series(np.nan, index=df.index)
    htn[normal & (bp_med == 0)] = 0
    htn[high | (bp_med == 1)] = 1
    hsrc = pd.Series(pd.NA, index=df.index, dtype="object")
    hsrc[htn.notna()] = "measured_bp"
    hsrc[(bp_med == 1) & ~high] = "medication"
    out["htn_label"] = htn
    out["htn_label_source"] = hsrc

    log["final_rows"] = int(len(out))
    log["dm_label_available"] = int(out["dm_label"].notna().sum())
    log["dm_label_a1c_available"] = int(out["dm_label_a1c"].notna().sum())
    log["htn_label_available"] = int(out["htn_label"].notna().sum())
    return out[OUTPUT_COLUMNS].reset_index(drop=True), log


def build(raw_dir: Path = DEFAULT_RAW, cycles: list[str] | None = None, reader=read_xpt):
    cycles = cycles or list(CYCLES)
    raw = pd.concat([merge_cycle(raw_dir, c, reader) for c in cycles], ignore_index=True)
    return harmonize(raw, n_cycles=len(cycles))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("survey_year")
    return pd.DataFrame({
        "rows": g.size(),
        "dm_labelled": g["dm_label"].count(),
        "dm_prevalence": g["dm_label"].mean().round(3),
        "dm_a1c_labelled": g["dm_label_a1c"].count(),
        "dm_a1c_prevalence": g["dm_label_a1c"].mean().round(3),
        "htn_labelled": g["htn_label"].count(),
        "htn_prevalence": g["htn_label"].mean().round(3),
    })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cycles", nargs="+", default=list(CYCLES), choices=list(CYCLES))
    args = parser.parse_args(argv)

    df, log = build(args.raw_dir, args.cycles)
    args.out.mkdir(parents=True, exist_ok=True)
    csv = args.out / "nhanes_harmonized.csv"
    df.to_csv(csv, index=False)
    (args.out / "nhanes_harmonized_log.json").write_text(json.dumps(log, indent=2))

    print(f"Wrote {csv} ({len(df):,} rows, {df.shape[1]} columns)\n")
    print("Exclusion steps:")
    for k, v in log.items():
        print(f"  {k:<22} {v:>7,}")
    print("\nBy cycle:")
    print(summarize(df).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
