"""Tests for the Bangladesh DHS 2017-18 harmonisation, on synthetic rows (no real data)."""

import numpy as np
import pandas as pd
import pytest

from src.data import bdhs
from src.harmonization.labels import OUTPUT_COLUMNS
from src.models.features import LABELS

NAN = np.nan


def person(idx, **kw):
    base = {
        "hhid": "   1  1", "hvidx": idx, "hv001": 1, "hv002": 1, "hv005": 1234567,
        "hv021": 1, "hv022": 3, "hv025": 2, "hv104": 2, "hv105": 40, "shelig": 1,
        "sb304b": 0, "sb3prg": 0, "sb304c": 550, "sb304d": 1520, "sbbm": 2381,
        "sb306": 1, "sb310": 1,
        "sb315a": 120, "sb315b": 80, "sb323a": 118, "sb323b": 78, "sb332a": 116, "sb332b": 76,
        "sb316": 1, "sb317b": 0, "sb318a": NAN,
        "sb324": 1, "sb325": 1, "sb326b": 0, "sb327a": NAN,
        "sb334h": 1, "sb335b": 52,
    }
    base.update(kw)
    return base


def run(rows):
    df, log = bdhs.harmonize(pd.DataFrame(rows))
    return df.set_index("seqn"), log


def test_selection_and_schema():
    df, log = run([
        person(1),
        person(2, shelig=0, sb310=NAN),   # household not in biomarker subsample
        person(3, sb310=NAN),             # under 18: not in the module
        person(4, sb310=3),               # refused
        person(5, hv105=75),              # over 69
        person(6, sb304b=1),              # pregnant
    ])
    assert list(df.index) == ["1  1_1"]
    assert sorted(df.reset_index().columns) == sorted(OUTPUT_COLUMNS)
    r = df.loc["1  1_1"]
    assert (r["dataset_id"], r["country_id"]) == ("bdhs2017", "BGD")
    assert r["survey_weight"] == pytest.approx(1.234567)
    assert log["biomarker_sample_18plus"] == 4 and log["final_rows"] == 1


def test_measurements_and_special_codes():
    df, _ = run([
        person(1),
        person(2, sb323a=994, sb323b=994, sb332a=994, sb332b=994, sbbm=9998, sb304d=9994),
        person(3, hv104=1, sb306=3),
    ])
    a, b, c = df.loc["1  1_1"], df.loc["1  1_2"], df.loc["1  1_3"]
    assert a["sbp"] == 117 and a["dbp"] == 77         # mean of readings 2 and 3
    assert b["sbp"] == 120 and b["dbp"] == 80         # falls back to reading 1
    assert a["bmi"] == pytest.approx(23.81) and np.isnan(b["bmi"])
    assert a["height_cm"] == 152 and np.isnan(b["height_cm"])
    assert a["fasting_glucose_mgdl"] == pytest.approx(5.2 * 18.016, abs=0.05)
    assert a["sex"] == 0 and c["sex"] == 1 and c["education"] == 3
    assert np.isnan(a["current_smoker"])


def test_labels_follow_shared_rules():
    df, _ = run([
        person(1),                                          # normal everything
        person(2, sb335b=75),                               # 7.5 mmol/L = 135 mg/dL
        person(3, sb326b=1, sb327a=1),                      # diagnosed and treated
        person(4, sb334h=2),                                # not fasting -> no dm label
        person(5, sb335b=994),                              # glucose not measured
        person(6, sb323a=150, sb332a=146),                  # high measured BP
        person(7, sb317b=1, sb318a=1),                      # on BP medicine
        person(8, sb316=0, sb317b=NAN),                     # BP never checked -> no medicine
        person(9, sb325=0, sb326b=NAN),                     # glucose never tested -> not diagnosed
    ])
    dm = df["dm_label"]
    assert dm["1  1_1"] == 0 and dm["1  1_2"] == 1 and dm["1  1_3"] == 1
    assert np.isnan(dm["1  1_4"]) and np.isnan(dm["1  1_5"])
    assert df.loc["1  1_1", "fasting_weight"] > 0 and np.isnan(df.loc["1  1_4", "fasting_weight"])
    htn = df["htn_label"]
    assert htn["1  1_1"] == 0 and htn["1  1_6"] == 1 and htn["1  1_7"] == 1
    assert df.loc["1  1_8", "bp_med"] == 0 and htn["1  1_8"] == 0
    assert df.loc["1  1_9", "diabetes_diagnosed"] == 0 and dm["1  1_9"] == 0


def test_runner_drops_features_missing_in_target():
    from src.experiments.run_baselines import run as run_exp

    rng = np.random.default_rng(0)
    rows = [person(i, hv105=int(rng.integers(20, 69)), sb323a=int(rng.integers(100, 170)),
                   sb332a=int(rng.integers(100, 170)), sbbm=int(rng.integers(1800, 3200)),
                   sb335b=int(rng.choice([50, 52, 80]))) for i in range(1, 241)]
    target, _ = bdhs.harmonize(pd.DataFrame(rows))
    source = target.copy()
    source["current_smoker"] = rng.integers(0, 2, len(source)).astype(float)
    runs = run_exp(source, target, "dm", budgets=[50], seeds=[0], models=["logreg"],
                   strategies=["source_only", "pooled"], verbose=False)
    assert len(runs) == 2 and runs["roc_auc"].notna().all()
    assert target[LABELS["dm"]].notna().sum() > 200


def test_find_pr_searches_subfolders(tmp_path):
    (tmp_path / "BDIR7RDT").mkdir()
    (tmp_path / "BDIR7RDT" / "BDIR7RFL.DTA").write_bytes(b"x")
    (tmp_path / "BDPR7RDT").mkdir()
    target = tmp_path / "BDPR7RDT" / "BDPR7RFL.DTA"
    target.write_bytes(b"x")
    assert bdhs.find_pr(tmp_path) == target
    assert bdhs.find_pr(tmp_path / "BDIR7RDT") is None
