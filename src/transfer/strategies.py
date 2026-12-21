"""Baseline transfer strategies.

Each strategy takes source data (Xs, ys) and the labelled target budget (Xt, yt) and
returns a fitted model with ``predict_proba``. None of them sees the target test set.

- target_only     : train on the target budget only.
- source_only     : train on the source only (no target labels).
- pooled          : train on source + target budget, each domain given equal total weight.
- xgb_warm_start  : train XGBoost on the source, then keep boosting on the target budget
                    (a simple fine-tuning baseline). XGBoost only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.baselines import make_model

STRATEGIES = ["target_only", "source_only", "pooled", "xgb_warm_start"]
WARM_ROUNDS = 100
WARM_LR = 0.03


def _fit(model, X, y, w=None):
    if w is None:
        return model.fit(X, y)
    if hasattr(model, "steps"):  # sklearn pipeline
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})
    return model.fit(X, y, sample_weight=w)


def fit_strategy(strategy: str, model_name: str, Xs: pd.DataFrame, ys, Xt: pd.DataFrame, yt,
                 seed: int = 0):
    if strategy == "target_only":
        return _fit(make_model(model_name, seed), Xt, yt)
    if strategy == "source_only":
        return _fit(make_model(model_name, seed), Xs, ys)
    if strategy == "pooled":
        X = pd.concat([Xs, Xt], ignore_index=True)
        y = np.concatenate([np.asarray(ys), np.asarray(yt)])
        w = np.concatenate([np.full(len(Xs), 1 / len(Xs)), np.full(len(Xt), 1 / len(Xt))])
        return _fit(make_model(model_name, seed), X, y, w * len(X) / 2)
    if strategy == "xgb_warm_start":
        if model_name != "xgb":
            raise ValueError("xgb_warm_start needs model 'xgb'")
        base = _fit(make_model("xgb", seed), Xs, ys)
        tuned = make_model("xgb", seed)
        tuned.set_params(n_estimators=WARM_ROUNDS, learning_rate=WARM_LR)
        return tuned.fit(Xt, yt, xgb_model=base.get_booster())
    raise ValueError(f"unknown strategy {strategy}")


def uses_target(strategy: str) -> bool:
    return strategy != "source_only"
