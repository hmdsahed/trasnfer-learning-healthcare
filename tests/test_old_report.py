"""Tests for combining an old report, foreign models and a few tested people (synthetic data)."""

import numpy as np

from src.experiments.run_old_report import PEOPLE, check, run, village_split
from src.transfer.old_report import correct_level, fit_old_report
from src.transfer.report_only import expit
from tests.test_experiments import synthetic


def scores(n, seed):
    rng = np.random.default_rng(seed)
    foreign, tables = rng.normal(-1.5, 1, n), rng.normal(-1.5, 1, n)
    return {"report_only": (foreign + tables) / 2, "as_is": foreign, "tables_average": tables}


def outcomes(z, seed):
    return (np.random.default_rng(seed + 50).random(len(z)) < expit(z)).astype(int)


def test_no_information_changes_nothing_much_and_a_wrong_level_is_repaired():
    seen, new = scores(3000, 0), scores(2000, 1)
    right = fit_old_report(seen, outcomes(seen["report_only"], 0))(new)
    assert np.abs(right - new["report_only"]).mean() < 0.12
    truth = new["report_only"] + 0.6
    fixed = fit_old_report(seen, outcomes(seen["report_only"] + 0.6, 0))(new)
    assert np.abs(fixed - truth).mean() < 0.2


def test_it_moves_towards_the_foreign_models_when_the_report_is_wrong():
    seen, new = scores(3000, 2), scores(2000, 3)
    y = outcomes(seen["as_is"], 2)
    ours = fit_old_report(seen, y)(new)
    simple = correct_level(seen["report_only"], y)(new["report_only"])
    truth = new["as_is"]
    assert np.abs(ours - truth).mean() < 0.6 * np.abs(simple - truth).mean()


def test_villages_are_never_shared_and_the_run_covers_every_setting():
    d = synthetic(2500, shift=-4, seed=5, dataset="t").assign(psu=lambda x: x.seqn % 60)
    test, others = village_split(d, 0)
    assert not set(d.psu.iloc[test]) & set(d.psu.iloc[others])
    assert len(test) + len(others) == len(d)
    res = run({"a": synthetic(2000, dataset="a")}, d, seeds=range(2))
    c = check(res)
    assert len(c) == 2 * len(PEOPLE)
    assert np.isfinite(c.drop(columns="passes").to_numpy(float)).all()
