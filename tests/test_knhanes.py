"""Tests for the KNHANES harmonisation, using synthetic CSV files (no real data)."""

import numpy as np
import pandas as pd

from src.data import knhanes
from src.harmonization.labels import OUTPUT_COLUMNS

NAN = np.nan


def person(pid, **kw):
    base = {
        "ID": f"A{pid:06d}", "year": 2019, "wt_itvex": 3000.0, "kstrata": 5, "psu": 10,
        "sex": 2, "age": 50, "edu": 3, "HE_ht": 160.0, "HE_wt": 60.0, "HE_BMI": 23.4,
        "HE_wc": 80.0, "HE_sbp": 118.0, "HE_dbp": 76.0, "HE_glu": 95.0, "HE_HbA1c": 5.5,
        "HE_fst": 12.0, "DE1_dg": 0, "DE1_31": 8, "DE1_32": 8, "DI1_dg": 0, "DI1_2": 8,
        "BS3_1": 8, "BD1_11": 4, "HE_prg": 0,
        # 3 days x 40 min walking/cycling only
        "BE3_71": 2, "BE3_72": NAN, "BE3_73": NAN, "BE3_74": NAN,
        "BE3_75": 2, "BE3_76": NAN, "BE3_77": NAN, "BE3_78": NAN,
        "BE3_81": 2, "BE3_82": NAN, "BE3_83": NAN, "BE3_84": NAN,
        "BE3_85": 2, "BE3_86": NAN, "BE3_87": NAN, "BE3_88": NAN,
        "BE3_91": 1, "BE3_92": 3, "BE3_93": 0, "BE3_94": 40,
    }
    base.update(kw)
    return base


def run(rows):
    df, log = knhanes.harmonize(pd.DataFrame(rows), n_years=1)
    return df.set_index("seqn"), log


def test_exclusions_and_schema():
    df, log = run([
        person(1),
        person(2, wt_itvex=0.0),   # not examined
        person(3, age=15),
        person(4, HE_prg=1),       # pregnant
    ])
    assert list(df.index) == ["A000001"]
    assert sorted(df.reset_index().columns) == sorted(OUTPUT_COLUMNS)
    assert df.loc["A000001", "dataset_id"] == "knhanes"
    assert df.loc["A000001", "country_id"] == "KOR"
    assert df.loc["A000001", "survey_year"] == "2019"


def test_features():
    df, _ = run([person(1), person(2, sex=1, edu=4, BS3_1=1, BD1_11=2, DI1_dg=1, DI1_2=1)])
    a, b = df.loc["A000001"], df.loc["A000002"]
    assert a["sex"] == 0 and b["sex"] == 1
    assert a["education"] == 2 and b["education"] == 3
    assert a["current_smoker"] == 0 and b["current_smoker"] == 1
    assert a["alcohol_current"] == 1 and b["alcohol_current"] == 0
    assert a["bp_med"] == 0 and b["bp_med"] == 1
    assert a["physical_activity_met_min"] == 3 * 40 * 4


def test_same_label_rules_as_nhanes():
    df, _ = run([
        person(1),                                  # normal -> 0
        person(2, HE_glu=140.0),                    # high fasting glucose -> 1
        person(3, HE_fst=4.0, HE_glu=140.0),        # not fasted -> no dm_label
        person(4, HE_fst=4.0, DE1_dg=1),            # diagnosed but not fasted -> no dm_label
        person(5, DE1_dg=1, DE1_32=1),              # diagnosed, on pills, normal glucose -> 1
        person(6, HE_sbp=150.0),                    # high BP -> htn 1
        person(7, DI1_dg=1, DI1_2=1),               # on BP medicine -> htn 1
        person(8, DI1_dg=1, DI1_2=NAN),             # medicine unknown -> htn missing
    ])
    dm = df["dm_label"]
    assert dm["A000001"] == 0 and dm["A000002"] == 1
    assert np.isnan(dm["A000003"]) and np.isnan(dm["A000004"])
    assert dm["A000005"] == 1 and df.loc["A000005", "dm_label_source"] == "self_report"
    assert df.loc["A000003", "dm_label_a1c"] == 0  # HbA1c still measured
    htn = df["htn_label"]
    assert htn["A000001"] == 0 and htn["A000006"] == 1 and htn["A000007"] == 1
    assert np.isnan(htn["A000008"])


def test_activity_domains_use_correct_met():
    df, _ = run([
        person(1, BE3_91=2, BE3_75=1, BE3_76=2, BE3_77=1, BE3_78=0),   # vigorous leisure 2 x 60 min
        person(2, BE3_91=2, BE3_81=1, BE3_82=2, BE3_83=1, BE3_84=0),   # moderate work 2 x 60 min
        person(3, BE3_91=9, BE3_92=9, BE3_93=99, BE3_94=99),          # don't know -> missing
    ])
    assert df.loc["A000001", "physical_activity_met_min"] == 2 * 60 * 8
    assert df.loc["A000002", "physical_activity_met_min"] == 2 * 60 * 4
    assert np.isnan(df.loc["A000003", "physical_activity_met_min"])


def test_missing_activity_variables_give_nan():
    rows = [person(1)]
    raw = pd.DataFrame(rows).drop(columns=["BE3_91"])
    df, _ = knhanes.harmonize(raw, n_years=1)
    assert df["physical_activity_met_min"].isna().all()


def test_build_and_check_from_csv(tmp_path):
    pd.DataFrame([person(1), person(2, HE_glu=130.0)]).drop(columns="year").to_csv(
        tmp_path / "HN19_ALL.csv", index=False)
    pd.DataFrame([person(3, year=2020)]).to_csv(tmp_path / "hn20_all.csv", index=False)
    (tmp_path / "notes.txt").write_text("ignored")

    files = knhanes.find_files(tmp_path)
    assert sorted(files) == [2019, 2020]
    table = knhanes.check(files)
    assert table.loc["year", 2019] == "MISSING"  # year comes from the file name instead
    assert (table.drop(index="year") == "yes").all().all()

    df, log = knhanes.build(tmp_path)
    assert len(df) == 3
    assert set(df["survey_year"]) == {"2019", "2020"}
    assert df["survey_weight"].iloc[0] == 1500.0  # divided by 2 years
    assert list(df["dm_label"]) == [0, 1, 0]
