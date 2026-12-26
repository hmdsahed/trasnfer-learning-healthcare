"""Tests for the Bangladesh DHS 2022 harmonisation, on synthetic rows (no real data)."""

import numpy as np
import pandas as pd
import pytest

from src.data import bdhs2022
from src.harmonization.labels import OUTPUT_COLUMNS

ANSWERS = {"consent": 1, "height": 1520, "weight": 550, "bmi": 2381, "sbp1": 130, "sbp2": 118,
           "sbp3": 116, "dbp1": 90, "dbp2": 78, "dbp3": 76, "bp_told": 0, "bp_medicine": np.nan,
           "dm_heard": 1, "dm_told": 0, "dm_medicine": np.nan, "ate1": 1, "ate2": np.nan,
           "ate3": np.nan, "glucose": 5.5}


def person(idx, sex=2, age=40, selected=1, pregnant=0, **answers):
    row = dict.fromkeys(bdhs2022.COLUMNS, np.nan)
    row |= {"hhid": "  1  1", "hvidx": idx, "hv005": 1500000, "hv021": 1, "hv022": 3, "hv104": sex,
            "hv105": age, "hv106": 1, "shbpbg": selected, "ha54": pregnant if sex == 2 else np.nan}
    for name, value in (ANSWERS | answers).items():
        row[bdhs2022.BY_SEX[name][sex == 1]] = value
    return row


def run(*rows):
    df, log = bdhs2022.harmonize(pd.DataFrame(list(rows)))
    return df.assign(i=df.seqn.str.split("_").str[1].astype(int)).set_index("i"), log


def test_selection_and_schema():
    df, log = run(person(1), person(2, sex=1), person(3, selected=0), person(4, consent=2),
                  person(5, age=75), person(6, age=17), person(7, pregnant=1))
    assert list(df.index) == [1, 2]
    assert sorted(df.columns) == sorted(OUTPUT_COLUMNS)
    assert log["final_rows"] == 2 and log["consented"] == 4
    assert df.survey_weight.iloc[0] == pytest.approx(1.5)


def test_men_and_women_are_read_from_their_own_columns():
    df, _ = run(person(1, sbp2=120, sbp3=122), person(2, sex=1, sbp2=150, sbp3=152, glucose=7.2))
    assert df.sbp.tolist() == [121, 151] and df.sex.tolist() == [0, 1]
    assert df.htn_label.tolist() == [0, 1] and df.dm_label.tolist() == [0, 1]
    assert df.bmi.iloc[0] == pytest.approx(23.81)


def test_special_codes_fasting_and_medicine():
    df, _ = run(person(1, sbp2=994, sbp3=np.nan, dbp2=994, dbp3=np.nan),
                person(2, glucose=994), person(3, glucose=7.8, ate1=2),
                person(4, glucose=7.8, ate1=2, ate2=1), person(5, bp_told=1, bp_medicine=1),
                person(6, dm_told=1, dm_medicine=1), person(7, dm_told=9), person(8, bmi=9998))
    assert df.sbp[1] == 130  # falls back to reading 1
    assert df.loc[[2, 3], "fasting_glucose_mgdl"].isna().all()
    assert df.loc[4, "dm_label"] == 1  # fasted at the second appointment
    assert df.loc[5, "htn_label"] == 1 and df.loc[6, "dm_label"] == 1
    assert np.isnan(df.loc[7, "diabetes_diagnosed"]) and np.isnan(df.loc[8, "bmi"])
