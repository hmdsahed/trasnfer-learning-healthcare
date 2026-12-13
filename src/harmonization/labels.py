"""Label rules shared by every dataset, so every domain uses exactly the same definitions.

All inputs are pandas Series on the same index, already in the harmonised coding:
    fpg          fasting plasma glucose in mg/dL, NaN unless a valid fast (>= 8 h)
    a1c          HbA1c in %, NaN if not measured
    dm_dx        diagnosed diabetes: 1 yes, 0 no, NaN unknown/refused
    dm_med       on insulin or oral diabetes medicine: bool
    sbp, dbp     mean measured blood pressure in mmHg
    bp_med       on prescribed blood pressure medicine: 1, 0 or NaN
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FPG_DIABETES = 126.0  # mg/dL
HBA1C_DIABETES = 6.5  # %
SBP_HTN, DBP_HTN = 140.0, 90.0


def _diabetes(measured, high, dm_dx, dm_med, lab_name):
    diagnosed = (dm_dx == 1) | dm_med
    unclear = ~diagnosed & dm_dx.isna()
    lab = pd.Series(np.nan, index=dm_dx.index)
    lab[measured] = 0.0
    lab[measured & (high | diagnosed)] = 1.0
    lab[measured & unclear & ~high] = np.nan
    src = pd.Series(pd.NA, index=dm_dx.index, dtype="object")
    src[lab.notna()] = lab_name
    src[lab.notna() & dm_med & ~high] = "medication"
    src[lab.notna() & (dm_dx == 1) & ~high] = "self_report"
    return lab, src


def diabetes_label(fpg, dm_dx, dm_med):
    """Main label: only people with a valid fasting glucose get a label (both classes).

    Labelling diagnosed people without a glucose test, but not undiagnosed ones, would
    over-represent positives.
    """
    return _diabetes(fpg.notna(), fpg >= FPG_DIABETES, dm_dx, dm_med, "fasting_glucose")


def diabetes_label_a1c(fpg, a1c, dm_dx, dm_med):
    """Sensitivity label: anyone with HbA1c or fasting glucose measured."""
    measured = a1c.notna() | fpg.notna()
    high = (a1c >= HBA1C_DIABETES) | (fpg >= FPG_DIABETES)
    lab, _ = _diabetes(measured, high, dm_dx, dm_med, "lab")
    return lab


def hypertension_label(sbp, dbp, bp_med):
    """1 if SBP >= 140 or DBP >= 90 or on BP medicine; 0 if measured normal and not on medicine."""
    high = (sbp >= SBP_HTN) | (dbp >= DBP_HTN)
    normal = sbp.notna() & (sbp < SBP_HTN) & ~(dbp >= DBP_HTN)
    htn = pd.Series(np.nan, index=sbp.index)
    htn[normal & (bp_med == 0)] = 0
    htn[high | (bp_med == 1)] = 1
    src = pd.Series(pd.NA, index=sbp.index, dtype="object")
    src[htn.notna()] = "measured_bp"
    src[(bp_med == 1) & ~high] = "medication"
    return htn, src


# Column order every harmonised dataset must have.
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

AGE_MIN, AGE_MAX = 18, 69


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Rows, label counts and prevalence per dataset and survey year."""
    g = df.groupby(["dataset_id", "survey_year"]) if "dataset_id" in df else df.groupby("survey_year")
    return pd.DataFrame({
        "rows": g.size(),
        "dm_labelled": g["dm_label"].count(),
        "dm_prevalence": g["dm_label"].mean().round(3),
        "dm_a1c_labelled": g["dm_label_a1c"].count(),
        "dm_a1c_prevalence": g["dm_label_a1c"].mean().round(3),
        "htn_labelled": g["htn_label"].count(),
        "htn_prevalence": g["htn_label"].mean().round(3),
    })
