"""Tests for the India NFHS-5 harmonisation, on synthetic rows (no real data)."""

import numpy as np
import pandas as pd
import pytest

from src.data import nfhs5
from src.harmonization.labels import OUTPUT_COLUMNS

NAN = np.nan


def person(idx, **kw):
    base = {
        "hhid": "  10 5", "hvidx": idx, "hv005": 2000000, "hv021": 7, "hv023": 12, "hv025": 1,
        "hv104": 2, "hv105": 35, "hv106": 2, "sh26": 0,
        "ha40": 2250, "ha2": 560, "ha3": 1580, "ha54": 0, "hb40": NAN, "hb2": NAN, "hb3": NAN,
        "shb18s": 124, "shb18d": 82, "shb25s": 120, "shb25d": 80, "shb29s": 118, "shb29d": 78,
        "shb19": 1, "shb20": 0, "shb21": NAN,
        "shb53": 10, "shb54": 10, "shb55": 1, "shb56": 0, "shb57": NAN, "shb74": 95,
    }
    base.update(kw)
    return base


def run(rows):
    df, log = nfhs5.harmonize(pd.DataFrame(rows))
    return df.set_index("seqn"), log


def test_selection_and_schema():
    df, log = run([
        person(1),
        person(2, ha40=NAN),                       # no BMI measured (e.g. woman aged 50+)
        person(3, hv104=1, ha40=NAN, hb40=2400),   # man in the male subsample
        person(4, ha54=1),                         # pregnant
        person(5, hv105=16),                       # too young
        person(6, ha40=9998),                      # flagged BMI
    ])
    assert sorted(df.index) == ["10 5_1", "10 5_3"]
    assert sorted(df.reset_index().columns) == sorted(OUTPUT_COLUMNS)
    assert df.loc["10 5_3", "bmi"] == 24 and df.loc["10 5_3", "sex"] == 1
    assert (df.loc["10 5_1", "dataset_id"], df.loc["10 5_1", "country_id"]) == ("nfhs5", "IND")
    assert log["with_measured_bmi"] == 3


def test_bp_and_glucose():
    df, _ = run([
        person(1),
        person(2, shb25s=994, shb29s=994, shb25d=0, shb29d=994),  # falls back to reading 1
        person(3, shb53=2),                                      # ate 2 hours ago: not fasting
        person(4, shb54=3),                                      # drank 3 hours ago: not fasting
        person(5, shb74=140),                                    # fasting glucose >= 126
        person(6, shb74=998),                                    # not tested
    ])
    assert df.loc["10 5_1", "sbp"] == 119 and df.loc["10 5_1", "dbp"] == 79
    assert df.loc["10 5_2", "sbp"] == 124 and df.loc["10 5_2", "dbp"] == 82
    dm = df["dm_label"]
    assert dm["10 5_1"] == 0 and dm["10 5_5"] == 1
    assert np.isnan(dm["10 5_3"]) and np.isnan(dm["10 5_4"]) and np.isnan(dm["10 5_6"])
    assert np.isnan(df.loc["10 5_3", "fasting_glucose_mgdl"])


def test_treatment_and_diagnosis():
    df, _ = run([
        person(1),
        person(2, shb20=1, shb21=1),          # on BP medicine
        person(3, shb19=0, shb20=NAN),        # BP never checked -> no medicine
        person(4, shb56=1, shb57=1, shb53=1), # diagnosed and treated, not fasting
        person(5, shb55=0, shb56=NAN),        # glucose never checked -> not diagnosed
        person(6, shb25s=150, shb29s=146),    # high measured BP
    ])
    assert df.loc["10 5_2", "bp_med"] == 1 and df.loc["10 5_2", "htn_label"] == 1
    assert df.loc["10 5_3", "bp_med"] == 0 and df.loc["10 5_3", "htn_label"] == 0
    assert df.loc["10 5_6", "htn_label"] == 1
    assert df.loc["10 5_4", "diabetes_diagnosed"] == 1
    assert np.isnan(df.loc["10 5_4", "dm_label"])  # labels only for the fasted, as everywhere
    assert df.loc["10 5_5", "diabetes_diagnosed"] == 0
    assert np.isnan(df.loc["10 5_1", "current_smoker"])


def test_find_pr_searches_subfolders(tmp_path):
    (tmp_path / "IAPR7EDT").mkdir()
    target = tmp_path / "IAPR7EDT" / "IAPR7EFL.DTA"
    target.write_bytes(b"x")
    assert nfhs5.find_pr(tmp_path) == target
