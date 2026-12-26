"""Tests for adapting a source model with published tables (synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from src.experiments.run_tables import run
from src.transfer.table_update import FULL, OVERALL, TWO_NUMBERS, fit_tables, make_table, table_groups
from tests.test_experiments import synthetic


def expit(z):
    return 1 / (1 + np.exp(-z))


def people(n, seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.integers(18, 70, n), "sex": rng.integers(0, 2, n),
                      "bmi": rng.normal(24, 4, n), "education": rng.integers(0, 4, n)})
    z = -2 + 0.05 * (X.age - 44) + 0.1 * (X.bmi - 24)
    return X, z.to_numpy()


def sample(truth, n, seed):
    X, z = people(n, seed)
    return X, z, (np.random.default_rng(seed + 99).random(n) < expit(truth(X, z))).astype(int)


def error(p, X, z, truth):
    return np.abs(p - expit(truth(X, z))).mean()


def test_everyone_is_in_one_group_of_each_kind_and_missing_values_in_none():
    X, _ = people(500, 0)
    X.loc[0, ["bmi", "education"]] = np.nan
    g = table_groups(X)
    for kind in ("sex", "age", "bmi", "education"):
        s = g.filter(regex=f"^{kind}").sum(axis=1)
        assert (s.iloc[1:] == 1).all()
        assert s.iloc[0] == (1 if kind in ("sex", "age") else 0)


def test_overall_prevalence_is_matched():
    X, z, y = sample(lambda X, z: z + 1, 20000, 1)
    U, zu = people(20000, 2)
    p = fit_tables(zu, U, make_table(X, y), OVERALL)(zu, U)
    assert p.mean() == pytest.approx(y.mean(), abs=0.005)


def test_tables_recover_a_wrong_slope_that_overall_prevalence_cannot():
    truth = lambda X, z: -1.5 + 0.5 * (z + 2)  # noqa: E731
    X, z, y = sample(truth, 20000, 3)
    U, zu = people(20000, 4)
    table = make_table(X, y)
    err = {d: error(fit_tables(zu, U, table, d)(zu, U), U, zu, truth) for d in (OVERALL, TWO_NUMBERS, FULL)}
    assert err[TWO_NUMBERS] < 0.3 * err[OVERALL]
    assert err[FULL] < 0.5 * err[OVERALL]


def test_full_tables_fix_a_subgroup_difference():
    truth = lambda X, z: z + 0.8 * (X.sex == 0)  # noqa: E731
    X, z, y = sample(truth, 20000, 5)
    U, zu = people(20000, 6)
    table = make_table(X, y)
    err = {d: error(fit_tables(zu, U, table, d)(zu, U), U, zu, truth) for d in (OVERALL, FULL)}
    assert err[FULL] < 0.5 * err[OVERALL]


def test_a_tiny_report_hardly_moves_the_model():
    X, z, y = sample(lambda X, z: z, 10, 7)
    U, zu = people(5000, 8)
    table = make_table(X, y)
    table["n"] = table["n"] * 1e-4
    p = fit_tables(zu, U, table, FULL)(zu, U)
    assert np.abs(p - expit(zu)).max() < 0.05


def test_run_covers_every_method_and_test_people_stay_out_of_the_report():
    src = synthetic(3000, seed=0, dataset="nhanes")
    tgt = synthetic(1500, shift=-4, seed=1, dataset="bdhs2017")
    res = run(src, tgt, "htn", seeds=range(2))
    assert res.groupby("seed").size().eq(12).all()
    assert res.brier_scaled.notna().all()
    assert (res.n_report + res.n_clinic <= 0.7 * 1500 + 1).all()
