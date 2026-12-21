"""Feature sets per task (core tier, docs/feature_dictionary.md).

Label-defining variables are never inputs for their own task: blood pressure and BP
medicine are excluded for hypertension; glucose and HbA1c are never inputs at all.
"""

CORE_COMMON = ["age", "sex", "bmi", "education", "current_smoker"]

FEATURES = {
    "dm": CORE_COMMON + ["sbp", "dbp", "bp_med"],
    "htn": CORE_COMMON + ["diabetes_diagnosed"],
}

EXTENDED = ["waist_cm", "physical_activity_met_min", "alcohol_current"]

LABELS = {"dm": "dm_label", "htn": "htn_label"}

FORBIDDEN = {
    "dm": {"dm_label", "dm_label_a1c", "fasting_glucose_mgdl", "hba1c_pct"},
    "htn": {"htn_label", "sbp", "dbp", "bp_med", "fasting_glucose_mgdl", "hba1c_pct"},
}


def feature_list(task: str, extended: bool = False) -> list[str]:
    cols = FEATURES[task] + (EXTENDED if extended else [])
    leak = set(cols) & FORBIDDEN[task]
    if leak:
        raise ValueError(f"label-defining variables used as features for {task}: {leak}")
    return cols
