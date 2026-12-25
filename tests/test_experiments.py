"""Tests for splits, label budgets, strategies and the baseline runner (synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import calibration, evaluate, fit_intercept, logit, youden_threshold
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


@pytest.mark.parametrize("sampling", ["random", "stratified"])
def test_budgets_are_nested_and_inside_adaptation(sampling):
    df = synthetic(3000)
    s = target_split(df, "dm_label", 0.3, seed=0)
    b = label_budgets(s.adapt, "dm_label", [0.05, 0.2, 1.0, 100], seed=0, sampling=sampling)
    assert set(b[0.05].seqn) <= set(b[0.2].seqn) <= set(b[1.0].seqn)
    assert set(b[1.0].seqn) == set(s.adapt.seqn)
    assert set(b[1.0].seqn).isdisjoint(s.test.seqn)
    assert abs(len(b[100]) - 100) <= (0 if sampling == "random" else 2)


def test_random_budgets_do_not_reveal_the_target_prevalence():
    s = target_split(synthetic(3000), "dm_label", 0.3, seed=0)
    prev, n = s.adapt.dm_label.mean(), 50

    def cases(sampling):
        return np.array([label_budgets(s.adapt, "dm_label", [n], seed=i, sampling=sampling)[n]
                         .dm_label.sum() for i in range(300)])

    assert cases("stratified").std() == 0  # the leak: the same case count in every draw
    rand = cases("random")
    assert rand.mean() == pytest.approx(n * prev, rel=0.1)
    assert rand.std() == pytest.approx(np.sqrt(n * prev * (1 - prev)), rel=0.2)


def test_unknown_sampling_is_rejected():
    s = target_split(synthetic(500), "dm_label", 0.3, seed=0)
    with pytest.raises(ValueError):
        label_budgets(s.adapt, "dm_label", [50], sampling="balanced")


@pytest.mark.parametrize("model", ["logreg", "xgb"])
@pytest.mark.parametrize("only_class", [0, 1])
def test_strategies_survive_a_budget_with_one_class(model, only_class):
    src, tgt = synthetic(1500, seed=1), synthetic(600, shift=-4, seed=2)
    feats = feature_list("dm")
    src, tgt = src[src.dm_label.notna()], tgt[tgt.dm_label.notna()]
    few = tgt[tgt.dm_label == only_class].iloc[:20]
    p_src = fit_strategy("source_only", model, src[feats], src.dm_label, few[feats],
                         few.dm_label).predict_proba(tgt[feats])[:, 1]
    for strat in STRATEGIES:
        if strat == "xgb_warm_start" and model != "xgb":
            continue
        p = fit_strategy(strat, model, src[feats], src.dm_label, few[feats],
                         few.dm_label).predict_proba(tgt[feats])[:, 1]
        assert np.all((p > 0) & (p < 1))
        assert np.isfinite(list(evaluate(tgt.dm_label, p, 0.5).values())[:4]).all()
        if strat == "target_only":
            assert np.ptp(p) == 0 and abs(p[0] - only_class) < 0.05
        elif strat != "pooled":
            np.testing.assert_allclose(p, p_src)


def test_stratified_budgets_keep_the_prevalence():
    s = target_split(synthetic(3000), "dm_label", 0.3, seed=0)
    b = label_budgets(s.adapt, "dm_label", [0.2, 100], seed=0, sampling="stratified")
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
    # per seed: logreg (target_only, pooled, 2 recal) x 2 budgets + source_only;
    #           xgb (target_only, pooled, warm, 2 recal) x 2 budgets + source_only
    assert len(runs) == 2 * (4 * 2 + 1 + 5 * 2 + 1)
    assert runs.roc_auc.between(0, 1).all()
    assert (runs.loc[runs.strategy == "source_only", "n_target_train"] == 0).all()
    # same test set for every strategy within a seed
    assert runs.groupby("seed").n_test.nunique().eq(1).all()
    s = summarize(runs)
    assert {"roc_auc_mean", "roc_auc_std"} <= set(s.columns)


def test_calibration_of_a_calibrated_model():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.6, 20000)
    y = (rng.random(len(p)) < p).astype(int)
    c = calibration(y, p)
    assert abs(c["cal_intercept"]) < 0.05 and abs(c["cal_slope"] - 1) < 0.05
    assert abs(c["oe_ratio"] - 1) < 0.03 and c["brier_scaled"] > 0
    too_high = calibration(y, np.clip(p * 2, 0, 0.99))
    assert too_high["cal_intercept"] < 0 and too_high["oe_ratio"] < 1


def test_fit_intercept_matches_prevalence_without_offset():
    y = np.array([1] * 30 + [0] * 70)
    a = fit_intercept(y, np.zeros(len(y)))
    assert 1 / (1 + np.exp(-a)) == pytest.approx(0.3, abs=1e-6)


def test_recalibration_keeps_ranking_and_fixes_prevalence():
    src, tgt = synthetic(3000, seed=1), synthetic(3000, shift=-4, seed=2)
    feats = feature_list("dm")
    src, tgt = src[src.dm_label.notna()], tgt[tgt.dm_label.notna()]
    tgt = tgt.assign(dm_label=np.where(np.random.default_rng(3).random(len(tgt)) < 0.5, 1.0, tgt.dm_label))
    fit, test = tgt.iloc[:500], tgt.iloc[500:]
    base = fit_strategy("source_only", "logreg", src[feats], src.dm_label, fit[feats], fit.dm_label)
    p0 = base.predict_proba(test[feats])[:, 1]
    for strat in ("recal_intercept", "recal_logistic"):
        m = fit_strategy(strat, "logreg", src[feats], src.dm_label, fit[feats], fit.dm_label)
        p1 = m.predict_proba(test[feats])[:, 1]
        r0, r1 = evaluate(test.dm_label, p0, 0.5), evaluate(test.dm_label, p1, 0.5)
        assert r1["roc_auc"] == pytest.approx(r0["roc_auc"])
        assert abs(r1["oe_ratio"] - 1) < abs(r0["oe_ratio"] - 1)


def test_tabpfn_plumbing_with_a_stand_in(monkeypatch):
    """TabPFN itself needs downloaded weights; check the plumbing with a stand-in model."""
    import src.models.baselines as baselines
    import src.transfer.strategies as strategies
    from sklearn.linear_model import LogisticRegression

    seen = []

    class FakeTabPFN(LogisticRegression):
        def fit(self, X, y):
            seen.append(len(y))
            return super().fit(X.fillna(0), y)

        def predict_proba(self, X):
            return super().predict_proba(X.fillna(0))

    monkeypatch.setattr(baselines, "make_tabpfn", lambda seed=0: FakeTabPFN(max_iter=500))
    monkeypatch.setattr(strategies, "TABPFN_MAX_ROWS", 600)
    src, tgt = synthetic(3000, seed=1, dataset="src"), synthetic(1200, shift=-4, seed=2, dataset="tgt")
    runs = run(src, tgt, "dm", budgets=[100], seeds=[0], models=["tabpfn"],
               strategies=["target_only", "source_only", "pooled", "recal_logistic"], verbose=False)
    assert set(runs.strategy) == {"target_only", "source_only", "pooled", "recal_logistic"}
    assert runs.roc_auc.between(0, 1).all()
    assert max(seen) <= 600  # the source is subsampled to the row limit


def test_cap_per_dataset_keeps_prevalence_and_small_sources():
    from src.experiments.run_baselines import cap_per_dataset
    big, small = synthetic(4000, seed=1, dataset="big"), synthetic(500, seed=2, dataset="small")
    both = pd.concat([big, small])
    both = both[both.dm_label.notna()]
    capped = cap_per_dataset(both, "dm_label", 1000)
    n = capped.dataset_id.value_counts()
    assert abs(n["big"] - 1000) <= 2 and n["small"] == (small.dm_label.notna()).sum()
    b = both[both.dataset_id == "big"].dm_label.mean()
    assert capped[capped.dataset_id == "big"].dm_label.mean() == pytest.approx(b, abs=0.01)
