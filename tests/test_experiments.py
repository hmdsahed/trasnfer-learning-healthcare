"""Tests for splits, label budgets, strategies and the baseline runner (synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import evaluate, youden_threshold
from src.evaluation.splits import budget_size, label_budgets, target_split
from src.experiments.run_baselines import run, summarize
from src.models.features import FEATURES, FORBIDDEN, feature_list
from src.transfer.strategies import STRATEGIES, fit_strategy


def synthetic(n, shift=0.0, seed=0, dataset="a"):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "dataset_id": dataset,
        "seqn": np.arange(n),
        "age": rng.uniform(18, 69, n),
        "sex": rng.integers(0, 2, n),
        "bmi": rng.normal(25 + shift, 4, n),
        "education": rng.integers(0, 4, n).astype(float),
        "current_smoker": rng.integers(0, 2, n).astype(float),
        "sbp": rng.normal(120, 15, n),
        "dbp": rng.normal(75, 10, n),
        "bp_med": rng.integers(0, 2, n).astype(float),
        "diabetes_diagnosed": rng.integers(0, 2, n).astype(float),
    })
    logit = -4 + 0.05 * df.age + 0.08 * (df.bmi - 25) + 0.02 * (df.sbp - 120)
    df["dm_label"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    df["htn_label"] = (rng.random(n) < 1 / (1 + np.exp(-(logit + 1)))).astype(float)
    df.loc[df.sample(frac=0.1, random_state=seed).index, "dm_label"] = np.nan  # unlabelled rows
    df.loc[df.sample(frac=0.05, random_state=seed + 1).index, "bmi"] = np.nan  # missing feature
    return df


def test_target_split_is_disjoint_and_stratified():
    df = synthetic(2000)
    s = target_split(df, "dm_label", 0.3, seed=1)
    assert set(s.adapt.seqn).isdisjoint(s.test.seqn)
    assert len(s.adapt) + len(s.test) == df.dm_label.notna().sum()
    assert abs(s.adapt.dm_label.mean() - s.test.dm_label.mean()) < 0.02


def test_budgets_are_nested_stratified_and_inside_adaptation():
    df = synthetic(3000)
    s = target_split(df, "dm_label", 0.3, seed=0)
    b = label_budgets(s.adapt, "dm_label", [0.05, 0.2, 1.0, 100], seed=0)
    assert set(b[0.05].seqn) <= set(b[0.2].seqn) <= set(b[1.0].seqn)
    assert set(b[1.0].seqn) == set(s.adapt.seqn)
    assert set(b[1.0].seqn).isdisjoint(s.test.seqn)
    assert abs(len(b[100]) - 100) <= 2
    prev = s.adapt.dm_label.mean()
    assert abs(b[0.2].dm_label.mean() - prev) < 0.01
    assert b[100].dm_label.sum() >= 2


def test_budget_size():
    assert budget_size(0.1, 1000) == 100
    assert budget_size(250, 1000) == 250
    assert budget_size(5000, 1000) == 1000


def test_no_label_leakage_in_features():
    for task in FEATURES:
        assert not set(feature_list(task, extended=True)) & FORBIDDEN[task]
    assert "sbp" not in feature_list("htn")


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategies_fit_and_predict(strategy):
    src, tgt = synthetic(1500, seed=1), synthetic(300, shift=-4, seed=2)
    feats = feature_list("dm")
    src, tgt = src[src.dm_label.notna()], tgt[tgt.dm_label.notna()]
    m = fit_strategy(strategy, "xgb", src[feats], src.dm_label, tgt[feats], tgt.dm_label)
    p = m.predict_proba(tgt[feats])[:, 1]
    assert p.shape == (len(tgt),) and np.all((p >= 0) & (p <= 1))
    if strategy != "xgb_warm_start":
        m = fit_strategy(strategy, "logreg", src[feats], src.dm_label, tgt[feats], tgt.dm_label)
        assert m.predict_proba(tgt[feats]).shape[1] == 2


def test_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    r = evaluate(y, p, 0.3)
    assert r["sensitivity"] == 1.0 and r["specificity"] == 0.5
    assert 0 <= youden_threshold(y, p) <= 1


def test_runner_end_to_end():
    src, tgt = synthetic(1500, seed=1, dataset="src"), synthetic(1200, shift=-4, seed=2, dataset="tgt")
    runs = run(src, tgt, "dm", budgets=[0.1, 1.0], seeds=range(2), models=("logreg", "xgb"),
               verbose=False)
    # per seed: logreg (target_only, pooled) x 2 budgets + source_only;
    #           xgb (target_only, pooled, warm) x 2 budgets + source_only
    assert len(runs) == 2 * (2 * 2 + 1 + 3 * 2 + 1)
    assert runs.roc_auc.between(0, 1).all()
    assert (runs.loc[runs.strategy == "source_only", "n_target_train"] == 0).all()
    # same test set for every strategy within a seed
    assert runs.groupby("seed").n_test.nunique().eq(1).all()
    s = summarize(runs)
    assert {"roc_auc_mean", "roc_auc_std"} <= set(s.columns)
