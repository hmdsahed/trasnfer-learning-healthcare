"""Tests for the rivals that use group summaries, and for the printed 2022 reports."""

import numpy as np
import pytest

from src.experiments.run_other_survey import PRINTED, printed_report, run
from src.transfer import report_only as ro
from src.transfer.summary_rivals import entropy_balance, sage
from tests.test_experiments import synthetic

NAMES = ro.CORE


@pytest.fixture(scope="module")
def shifted():
    """Same people and slopes, higher risk in the target."""
    rng = np.random.default_rng(0)
    source, target = (synthetic(20000, seed=s).dropna(subset=["bmi"]) for s in (1, 2))
    z = lambda d: (-4 + 0.05 * d.age + 0.08 * (d.bmi - 25)).to_numpy()  # noqa: E731
    y_s = (rng.random(len(source)) < ro.expit(z(source))).astype(int)
    y_t = (rng.random(len(target)) < ro.expit(z(target) + 0.3)).astype(int)
    return source, y_s, target, ro.expit(z(target) + 0.3), ro.make_report(target, y_t)


def error(f, target, truth):
    return np.abs(ro.expit(f(target)) - truth).mean()


def test_both_rivals_correct_a_small_shift(shifted):
    source, y, target, truth, report = shifted
    steps = sage(source, y, NAMES, report)
    before = error(sage(source, y, NAMES, report)[0.1], target, truth)
    assert error(steps["auto"], target, truth) < 0.5 * before
    assert error(entropy_balance(source, y, NAMES, report), target, truth) < 0.5 * before


def test_printed_reports_are_complete_and_agree_with_the_published_totals():
    for task, people, rate in (("htn", 13760, 0.207), ("dm", 13835, 0.163)):
        report, bands = printed_report(task)
        assert report.n["all"] == people
        assert report.rate["all"] == pytest.approx(rate, abs=0.001)
        assert len(PRINTED[task][1]["age"]) == len(bands.age) + 1
        for kind in ("age", "sex", "education", "bmi"):
            share = report.share[report.index.str.startswith(kind)].sum()
            assert share == pytest.approx(1, abs=0.01)
            people_ = ro.synthetic_population(report, np.eye(4), bands=bands)
        got = ro.report_groups(people_, bands).mean()
        assert np.abs(got - report.share).max() < 0.03


def test_other_survey_run_compares_every_method():
    target = synthetic(1500, shift=-4, seed=5, dataset="t").assign(psu=lambda d: d.seqn % 50)
    res = run({"a": synthetic(2000, dataset="a")}, target, draws=20)
    assert set(res.task) == {"htn", "dm"}
    assert {"report_only", "tables_average", "sage_auto", "entropy_balance"} <= set(res.method)
    assert np.isfinite(res.brier_scaled).all()
