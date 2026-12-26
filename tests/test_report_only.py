"""Tests for adapting foreign models with only a published report (synthetic data)."""

import numpy as np
import pytest

from src.experiments.run_report_only import check, run
from src.transfer import report_only as ro
from tests.test_experiments import synthetic


@pytest.fixture(scope="module")
def target():
    return synthetic(4000, shift=-4, seed=5, dataset="t").dropna(subset=["dm_label"])


@pytest.fixture(scope="module")
def report(target):
    return ro.make_report(target, target.dm_label)


def test_synthetic_people_follow_the_reported_shares_and_the_correlation(report):
    R = np.eye(4)
    R[0, 2] = R[2, 0] = 0.5
    people = ro.synthetic_population(report, R, n=20000)
    shares = ro.report_groups(people).mean()
    expected = report["share"].copy()
    bmi = expected.index.str.startswith("bmi")
    expected[bmi] /= expected[bmi].sum()  # some target people have no BMI
    assert np.abs(shares - expected).max() < 0.015
    assert people["age"].corr(people["bmi"], method="spearman") > 0.35


def test_an_education_level_missing_from_the_source_still_appears(report):
    source = synthetic(2000).query("education > 0")
    people = ro.synthetic_population(report, ro.input_correlation(source))
    assert (people.education == 0).mean() == pytest.approx(report.share["education0"], abs=0.03)


def test_tables_only_recovers_a_risk_that_follows_the_tables(target, report):
    people = ro.synthetic_population(report, np.eye(4))
    p = ro.expit(ro.tables_only(people, report)(target))
    fitted = ro.report_groups(target).mul(p, axis=0).sum() / report.n
    assert np.abs(fitted - report.rate).max() < 0.04


def test_corrections_leave_a_source_model_that_already_fits_almost_unchanged(report):
    people = ro.synthetic_population(report, np.eye(4))
    truth = lambda X: (-4 + 0.05 * X["age"] + 0.05 * (X["bmi"] - 25)).to_numpy()  # noqa: E731
    g = ro.report_groups(people)[report.index]
    same = report.assign(rate=g.mul(ro.expit(truth(people)), axis=0).sum() / g.sum())
    assert np.abs(ro.fit_correction(truth, people, same)(people) - truth(people)).max() < 0.02
    shifted = lambda X: truth(X) + 1  # noqa: E731
    moved = ro.overall_only(shifted, people, same)(people) - truth(people)
    assert np.abs(moved).max() < 0.02


def test_run_uses_no_test_person_and_the_check_needs_both_rivals(target):
    res = run({"a": synthetic(2000, dataset="a"), "b": synthetic(2000, seed=3, dataset="b")},
              target, "dm", seeds=range(2))
    assert set(res.source) == {"a", "b", "all"}
    assert set(res.report) == {500, "full"}
    assert np.isfinite(res.brier_scaled).all()
    assert (res.query("report == 'full'").n_report < 0.36 * len(target)).all()
    one = res[(res.source == "all") & (res.report == 500)].copy()
    one["brier_scaled"] = one.method.map({"report_only": 0.10, "overall_only": 0.05}).fillna(0.097)
    assert not check(one).passes.iloc[0]
    one.loc[one.method.str.startswith("tables"), "brier_scaled"] = 0.09
    assert check(one).passes.iloc[0]
