"""Tests for the NHANES harmonisation, using small synthetic tables (no real data)."""

import numpy as np
import pandas as pd
import pytest

from src.data import nhanes

NAN = np.nan


def person(seqn, **kw):
    base = {
        "SEQN": seqn, "RIDSTATR": 2, "RIAGENDR": 1, "RIDAGEYR": 45, "DMDEDUC2": 3,
        "RIDEXPRG": NAN, "WTMEC2YR": 1000.0, "SDMVPSU": 1, "SDMVSTRA": 140,
        "BMXWT": 80.0, "BMXHT": 175.0, "BMXBMI": 26.1, "BMXWAIST": 95.0,
        "BPXSY1": 130, "BPXSY2": 120, "BPXSY3": 122, "BPXSY4": NAN,
        "BPXDI1": 80, "BPXDI2": 76, "BPXDI3": 78, "BPXDI4": NAN,
        "BPQ020": 2, "BPQ040A": NAN, "BPQ050A": NAN,
        "DIQ010": 2, "DIQ050": NAN, "DIQ070": NAN,
        "LBXGLU": 95.0, "WTSAF2YR": 2000.0, "LBXGH": 5.4,
        "SMQ020": 2, "SMQ040": NAN,
        "PAQ605": 2, "PAQ610": NAN, "PAD615": NAN, "PAQ620": 2, "PAQ625": NAN, "PAD630": NAN,
        "PAQ635": 1, "PAQ640": 5, "PAD645": 30, "PAQ650": 2, "PAQ655": NAN, "PAD660": NAN,
        "PAQ665": 2, "PAQ670": NAN, "PAD675": NAN,
        "ALQ111": 1, "ALQ121": 5, "ALQ101": NAN, "ALQ110": NAN, "ALQ120Q": NAN, "ALQ120U": NAN,
    }
    base.update(kw)
    return base


def run(rows):
    raw = pd.DataFrame(rows)
    raw["survey_year"] = "2017-2018"
    df, log = nhanes.harmonize(raw, n_cycles=1)
    return df.set_index("seqn"), log


def test_exclusions():
    df, log = run([
        person(1),
        person(2, RIDSTATR=1),          # interview only
        person(3, RIDAGEYR=17),         # too young
        person(4, RIDAGEYR=70),         # too old
        person(5, RIAGENDR=2, RIDEXPRG=1),  # pregnant
    ])
    assert list(df.index) == [1]
    assert log["final_rows"] == 1


def test_core_features():
    df, _ = run([person(1), person(2, RIAGENDR=2, DMDEDUC2=5, SMQ020=1, SMQ040=2)])
    assert df.loc[1, "sex"] == 1 and df.loc[2, "sex"] == 0
    assert df.loc[1, "education"] == 2 and df.loc[2, "education"] == 3
    assert df.loc[1, "current_smoker"] == 0 and df.loc[2, "current_smoker"] == 1
    assert df.loc[1, "sbp"] == pytest.approx(121.0)  # mean of readings 2 and 3
    assert df.loc[1, "dbp"] == pytest.approx(77.0)


def test_zero_diastolic_is_missing():
    df, _ = run([person(1, BPXDI2=0, BPXDI3=0)])
    assert df.loc[1, "dbp"] == 80  # falls back to reading 1


def test_diabetes_label():
    df, _ = run([
        person(1),                                      # normal glucose -> 0
        person(2, LBXGLU=130.0),                        # high glucose -> 1
        person(3, DIQ010=1, LBXGLU=NAN, WTSAF2YR=NAN),  # diagnosed, not fasting -> missing
        person(4, LBXGLU=NAN, WTSAF2YR=NAN),            # not fasting, not diagnosed -> missing
        person(5, LBXGLU=90.0, WTSAF2YR=0.0),           # did not meet fasting rule -> missing
        person(6, DIQ010=3, DIQ070=1),                  # borderline on pills -> 1
        person(7, DIQ010=1),                            # diagnosed, normal fasting glucose -> 1
        person(8, DIQ010=9),                            # don't know, normal glucose -> missing
    ])
    assert df.loc[1, "dm_label"] == 0
    assert df.loc[2, "dm_label"] == 1 and df.loc[2, "dm_label_source"] == "fasting_glucose"
    assert np.isnan(df.loc[3, "dm_label"]) and pd.isna(df.loc[3, "dm_label_source"])
    assert np.isnan(df.loc[4, "dm_label"])
    assert np.isnan(df.loc[5, "dm_label"]) and np.isnan(df.loc[5, "fasting_glucose_mgdl"])
    assert df.loc[6, "dm_label"] == 1 and df.loc[6, "dm_label_source"] == "medication"
    assert df.loc[7, "dm_label"] == 1 and df.loc[7, "dm_label_source"] == "self_report"
    assert np.isnan(df.loc[8, "dm_label"])


def test_no_positives_outside_measured_group():
    """Regression test: diagnosed people outside the fasting subsample must not be labelled."""
    rows = [person(i, LBXGLU=NAN, WTSAF2YR=NAN, DIQ010=1 if i % 2 else 2) for i in range(1, 11)]
    rows += [person(i) for i in range(11, 21)]
    df, _ = run(rows)
    assert df["dm_label"].notna().sum() == 10
    assert df["dm_label"].mean() == 0


def test_diabetes_label_a1c():
    df, _ = run([
        person(1, LBXGLU=NAN, WTSAF2YR=NAN, LBXGH=5.4),           # not fasting, A1c normal -> 0
        person(2, LBXGLU=NAN, WTSAF2YR=NAN, LBXGH=7.0),           # A1c high -> 1
        person(3, DIQ010=1, LBXGLU=NAN, WTSAF2YR=NAN, LBXGH=6.0), # diagnosed, A1c measured -> 1
        person(4, LBXGLU=NAN, WTSAF2YR=NAN, LBXGH=NAN),           # no lab at all -> missing
        person(5, LBXGLU=140.0, LBXGH=6.0),                       # high fasting glucose -> 1
    ])
    assert list(df["dm_label_a1c"].fillna(-1)) == [0, 1, 1, -1, 1]


def test_hypertension_label():
    df, _ = run([
        person(1),                                                # normal, no meds -> 0
        person(2, BPXSY2=150, BPXSY3=146),                        # high SBP -> 1
        person(3, BPQ020=1, BPQ040A=1, BPQ050A=1),                # on meds -> 1
        person(4, BPQ020=1, BPQ040A=NAN, BPQ050A=NAN),            # med status unknown -> missing
        person(5, **{f"BPXSY{i}": NAN for i in range(1, 5)}),     # no BP -> missing
    ])
    assert df.loc[1, "htn_label"] == 0
    assert df.loc[2, "htn_label"] == 1
    assert df.loc[3, "htn_label"] == 1 and df.loc[3, "htn_label_source"] == "medication"
    assert np.isnan(df.loc[4, "htn_label"])
    assert np.isnan(df.loc[5, "htn_label"])


def test_physical_activity_and_alcohol():
    df, _ = run([
        person(7, PAQ605=1, PAQ610=7, PAD615=840, PAQ620=1, PAQ625=7, PAD630=840),  # 28 h/day -> missing
        person(1),                                   # 5 days * 30 min * 4 MET = 600
        person(2, PAQ640=99),                        # don't know -> missing
        person(3, ALQ111=NAN, ALQ121=NAN, ALQ101=1, ALQ120Q=2, ALQ120U=1),  # 104/yr -> 1
        person(4, ALQ111=NAN, ALQ121=NAN, ALQ101=1, ALQ120Q=6, ALQ120U=3),  # 6/yr -> 0
        person(5, ALQ111=NAN, ALQ121=NAN, ALQ101=2, ALQ110=2),             # lifetime < 12 -> 0
        person(6, ALQ121=9),                         # 3-6 times a year -> 0
    ])
    assert df.loc[1, "physical_activity_met_min"] == 600
    assert np.isnan(df.loc[2, "physical_activity_met_min"])
    assert df.loc[1, "alcohol_current"] == 1
    assert df.loc[3, "alcohol_current"] == 1
    assert df.loc[4, "alcohol_current"] == 0
    assert df.loc[5, "alcohol_current"] == 0
    assert df.loc[6, "alcohol_current"] == 0
    assert np.isnan(df.loc[7, "physical_activity_met_min"])


def test_build_from_files(tmp_path):
    """End to end through merge_cycle with a fake reader instead of XPT files."""
    rows = pd.DataFrame([person(1), person(2, LBXGLU=200.0)])
    cycle_dir = tmp_path / "2017-2018"
    cycle_dir.mkdir()
    for comp in nhanes.COLUMNS:
        (cycle_dir / f"{comp}_J.xpt").touch()

    def reader(path):
        comp = path.name.split("_")[0]
        return rows[[c for c in nhanes.COLUMNS[comp] if c in rows.columns]]

    df, log = nhanes.build(tmp_path, ["2017-2018"], reader=reader)
    assert len(df) == 2
    assert list(df["dm_label"]) == [0, 1]
    assert list(df.columns) == nhanes.OUTPUT_COLUMNS
