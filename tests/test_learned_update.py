"""Tests for learned updating (synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import fit_intercept_slope, logit
from src.experiments.run_baselines import run, source_regions
from src.transfer.learned_update import (LearnedUpdate, Prior, fit_update, fixed_prior, learn_prior)
from tests.test_experiments import synthetic


class Identity:
    """A 'source model' whose predicted risk is the only feature."""

    def predict_proba(self, X):
        p = np.asarray(X, dtype=float)
        return np.column_stack([1 - p, p])


def expit(z):
    return 1 / (1 + np.exp(-z))


def regions(k, n, sd_a, sd_b, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(k), n)
    z = rng.normal(-1.5, 1, k * n)
    a, b = -1.5 + rng.normal(0, sd_a, k), 1 + rng.normal(0, sd_b, k)
    y = (rng.random(k * n) < expit(a[g] + b[g] * (z + 1.5))).astype(int)
    return expit(z), y, g


def test_prior_recovers_how_much_regions_differ_despite_small_regions():
    p, y, g = regions(k=400, n=60, sd_a=0.4, sd_b=0.2)
    pr = learn_prior(p, y, g)
    assert pr.n_regions == 400
    assert np.sqrt(pr.cov[0, 0]) == pytest.approx(0.4, abs=0.08)
    assert np.sqrt(pr.cov[1, 1]) == pytest.approx(0.2, abs=0.09)
    assert pr.mean[1] == pytest.approx(1, abs=0.08)


def test_prior_is_tight_when_regions_do_not_differ():
    p, y, g = regions(k=400, n=60, sd_a=0, sd_b=0)
    assert np.sqrt(np.diag(learn_prior(p, y, g).cov)).max() < 0.15


def test_prior_needs_several_regions():
    p, y, g = regions(k=3, n=50, sd_a=0.2, sd_b=0.1)
    with pytest.raises(ValueError):
        learn_prior(p, y, g)


def test_update_goes_from_source_model_to_plain_recalibration():
    rng = np.random.default_rng(1)
    z = rng.normal(-1.5, 1, 200_000)
    y = (rng.random(len(z)) < expit(-0.9 + 0.7 * (z + 1.5))).astype(int)
    p = expit(z)
    prior = fixed_prior(0.25, -1.5)
    few, _ = fit_update(p[:5], y[:5], prior)
    assert np.abs(few - prior.mean).max() < 0.2
    many, _ = fit_update(p, y, prior)
    a, b = fit_intercept_slope(y, logit(p) + 1.5)
    np.testing.assert_allclose(many, [a, b], atol=0.01)


def test_scale_widens_for_a_distant_target_and_stays_small_for_a_near_one():
    prior = Prior(np.array([-1.5, 1.0]), np.diag([0.2 ** 2, 0.1 ** 2]), -1.5)
    rng = np.random.default_rng(2)
    z = rng.normal(-1.5, 1, 1000)

    def mean_scale(shift):
        y = (rng.random(len(z)) < expit(z + shift)).astype(int)
        m = LearnedUpdate(Identity(), prior).fit(expit(z), y)
        return m.weights @ np.array(m.scales)

    assert mean_scale(1.0) > 2 * mean_scale(0.0)


@pytest.mark.parametrize("y", [np.zeros(20, int), np.ones(20, int)])
def test_one_class_budget_gives_finite_risks(y):
    p = np.linspace(0.05, 0.5, 20)
    q = LearnedUpdate(Identity(), fixed_prior(0.25, -1.5)).fit(p, y).predict_proba(p)[:, 1]
    assert np.all((q > 0) & (q < 1))


def with_strata(df, year="2019"):
    return df.assign(strata=np.arange(len(df)) % 20, survey_year=year)


@pytest.mark.parametrize("model", ["logreg", "xgb"])
def test_runner_with_learned_update(model):
    src = with_strata(synthetic(2000, seed=1, dataset="src"))
    tgt = synthetic(1000, shift=-4, seed=2, dataset="tgt")
    runs = run(src, tgt, "dm", budgets=[50], seeds=range(2), models=[model], verbose=False,
               strategies=["source_only", "shrink_0.25", "learned_prior", "learned_update"])
    assert len(runs) == 2 * 4 and runs.brier_scaled.notna().all()


def test_regions_are_unique_per_dataset_and_round():
    a, b = with_strata(synthetic(40, dataset="a"), "2016"), with_strata(synthetic(40, dataset="a"), "2017")
    assert len(np.unique(source_regions(pd.concat([a, b])))) == 40
    with pytest.raises(ValueError):
        source_regions(a.assign(strata=np.nan))
