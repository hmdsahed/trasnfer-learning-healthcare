"""Baseline transfer strategies.

Each strategy takes source data (Xs, ys) and the labelled target budget (Xt, yt) and
returns a fitted model with ``predict_proba``. None of them sees the target test set.

- target_only     : train on the target budget only.
- source_only     : train on the source only (no target labels).
- pooled          : train on source + target budget, each domain given equal total weight.
- xgb_warm_start  : train XGBoost on the source, then keep boosting on the target budget
                    (a simple fine-tuning baseline). XGBoost only.
- recal_intercept : keep the source model, re-estimate only its intercept on the target
                    budget (calibration-in-the-large). Ranking, and so AUC, is unchanged.
- recal_logistic  : keep the source model, re-estimate intercept and slope of its logit
                    on the target budget (logistic recalibration). AUC is unchanged too.

- shrink_<sd>     : recalibrate intercept and slope, held back towards the unchanged source
                    model with a hand-set strength (prior sd 0.25, 0.5 or 1).
- learned_update  : the proposed method: held back by how much regions inside the source
                    countries differ (src/transfer/learned_update.py). Needs ``regions``.
- learned_prior   : ablation of learned_update without the step that lets the target
                    labels widen the prior.

A small random budget can contain only one class (usually no cases). Nothing can be
learned about risk from it, so target_only then predicts one constant risk, and
recalibration and warm start return the source model unchanged. pooled needs no rule.

Recalibration answers "should a country just recalibrate a foreign model?", the
competitor that transfer and local training must beat (Costa 2026; Akinwumi).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.evaluation.metrics import fit_intercept, fit_intercept_slope, logit
from src.transfer.learned_update import LearnedUpdate, fixed_prior, learn_prior
from src.models.baselines import TABPFN_MAX_ROWS, make_model

STRATEGIES = ["target_only", "source_only", "pooled", "xgb_warm_start",
              "recal_intercept", "recal_logistic"]
RECAL = {"recal_intercept", "recal_logistic"}
SHRINK = {"shrink_0.25": 0.25, "shrink_0.5": 0.5, "shrink_1": 1.0}
LEARNED = ["learned_prior", "learned_update"]
ALL_STRATEGIES = STRATEGIES + list(SHRINK) + LEARNED
WARM_ROUNDS = 100
WARM_LR = 0.03


def _cap_source(model_name, Xs, ys, room, seed):
    """TabPFN only: stratified random subsample of the source so the training context
    (source + target labels) stays within TabPFN's row limit."""
    ys = np.asarray(ys)
    if model_name != "tabpfn" or len(ys) <= room:
        return Xs, ys
    rng = np.random.default_rng(seed)
    idx = np.concatenate([
        rng.choice(np.flatnonzero(ys == c), round(room * np.mean(ys == c)), replace=False)
        for c in np.unique(ys)])
    idx.sort()
    return Xs.iloc[idx], ys[idx]


def _fit(model, X, y, w=None):
    if w is None:
        return model.fit(X, y)
    if hasattr(model, "steps"):  # sklearn pipeline
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})
    return model.fit(X, y, sample_weight=w)


class Recalibrated:
    """A fitted source model whose logit is mapped to a + b * logit(p_source)."""

    def __init__(self, base, a: float, b: float = 1.0):
        self.base, self.a, self.b = base, a, b

    def predict_proba(self, X):
        z = self.a + self.b * logit(self.base.predict_proba(X)[:, 1])
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])


class ConstantRisk:
    """Same risk for everyone: (cases + 0.5) / (n + 1), so never exactly 0 or 1."""

    def __init__(self, y):
        self.p = (float(np.sum(y)) + 0.5) / (len(y) + 1)

    def predict_proba(self, X):
        return np.tile([1 - self.p, self.p], (len(X), 1))


_SOURCE_CACHE: dict = {}
_PRIOR_CACHE: dict = {}


def source_model(model_name: str, Xs: pd.DataFrame, ys, seed: int):
    """Source model, fitted once per (model, seed, source table) and reused across budgets."""
    key = (model_name, seed, id(Xs), len(Xs))
    if key not in _SOURCE_CACHE:
        if len(_SOURCE_CACHE) > 16:
            _SOURCE_CACHE.clear()
        Xc, yc = _cap_source(model_name, Xs, ys, TABPFN_MAX_ROWS, seed)
        _SOURCE_CACHE[key] = (Xs, _fit(make_model(model_name, seed), Xc, yc))
    return _SOURCE_CACHE[key][1]


def source_centre(base, model_name: str, Xs: pd.DataFrame, seed: int) -> float:
    key = ("centre", model_name, seed, id(Xs), len(Xs))
    if key not in _SOURCE_CACHE:
        _SOURCE_CACHE[key] = (Xs, float(logit(base.predict_proba(Xs)[:, 1]).mean()))
    return _SOURCE_CACHE[key][1]


def source_prior(model_name: str, Xs: pd.DataFrame, ys, regions, folds: int = 5):
    """Prior learned from the source regions on out-of-fold predictions, fitted once per
    (model, source table) and reused across seeds and budgets."""
    key = ("prior", model_name, id(Xs), len(Xs), id(regions))
    if key not in _PRIOR_CACHE:
        ys = np.asarray(ys)
        oof = np.zeros(len(ys))
        for tr, va in StratifiedKFold(folds, shuffle=True, random_state=0).split(Xs, ys):
            Xc, yc = _cap_source(model_name, Xs.iloc[tr], ys[tr], TABPFN_MAX_ROWS, 0)
            oof[va] = _fit(make_model(model_name, 0), Xc, yc).predict_proba(Xs.iloc[va])[:, 1]
        _PRIOR_CACHE[key] = (Xs, regions, learn_prior(oof, ys, regions))
    return _PRIOR_CACHE[key][2]


def fit_strategy(strategy: str, model_name: str, Xs: pd.DataFrame, ys, Xt: pd.DataFrame, yt,
                 seed: int = 0, regions=None):
    if strategy in SHRINK or strategy in LEARNED:  # the prior also covers one-class budgets
        base = source_model(model_name, Xs, ys, seed)
        if strategy in SHRINK:
            prior = fixed_prior(SHRINK[strategy], source_centre(base, model_name, Xs, seed))
            return LearnedUpdate(base, prior, scales=(1.0,)).fit(Xt, yt)
        if regions is None:
            raise ValueError(f"{strategy} needs the source regions")
        prior = source_prior(model_name, Xs, ys, regions)
        kw = {"scales": (1.0,)} if strategy == "learned_prior" else {}
        return LearnedUpdate(base, prior, **kw).fit(Xt, yt)
    one_class = uses_target(strategy) and len(np.unique(yt)) < 2
    if strategy == "target_only":
        if one_class:
            return ConstantRisk(yt)
        return _fit(make_model(model_name, seed), Xt, yt)
    if strategy == "source_only":
        Xs, ys = _cap_source(model_name, Xs, ys, TABPFN_MAX_ROWS, seed)
        return _fit(make_model(model_name, seed), Xs, ys)
    if strategy == "pooled" and model_name == "tabpfn":
        # TabPFN learns in context: give it a source subsample plus all target labels,
        # unweighted (the source share is fixed by the row limit, not by weights).
        Xs, ys = _cap_source(model_name, Xs, ys, TABPFN_MAX_ROWS - len(Xt), seed)
        X = pd.concat([Xs, Xt], ignore_index=True)
        return make_model(model_name, seed).fit(X, np.concatenate([ys, np.asarray(yt)]))
    if strategy == "pooled":
        X = pd.concat([Xs, Xt], ignore_index=True)
        y = np.concatenate([np.asarray(ys), np.asarray(yt)])
        w = np.concatenate([np.full(len(Xs), 1 / len(Xs)), np.full(len(Xt), 1 / len(Xt))])
        return _fit(make_model(model_name, seed), X, y, w * len(X) / 2)
    if strategy == "xgb_warm_start":
        if model_name != "xgb":
            raise ValueError("xgb_warm_start needs model 'xgb'")
        base = source_model("xgb", Xs, ys, seed)
        if one_class:
            return base
        tuned = make_model("xgb", seed)
        tuned.set_params(n_estimators=WARM_ROUNDS, learning_rate=WARM_LR)
        return tuned.fit(Xt, yt, xgb_model=base.get_booster())
    if strategy in RECAL:
        base = source_model(model_name, Xs, ys, seed)
        if one_class:
            return base
        lp = logit(base.predict_proba(Xt)[:, 1])
        if strategy == "recal_intercept":
            return Recalibrated(base, fit_intercept(yt, lp))
        return Recalibrated(base, *fit_intercept_slope(yt, lp))
    raise ValueError(f"unknown strategy {strategy}")


def uses_target(strategy: str) -> bool:
    return strategy != "source_only"
