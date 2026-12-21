"""Base models. Kept small and fixed (no tuning yet) so strategies are compared fairly."""

from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

XGB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, tree_method="hist",
                  eval_metric="logloss", n_jobs=4)


def make_model(name: str, seed: int = 0):
    if name == "logreg":
        # Imputer and scaler are fitted inside the pipeline, i.e. on training data only.
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000))
    if name == "xgb":
        return XGBClassifier(random_state=seed, **XGB_PARAMS)  # handles missing values itself
    raise ValueError(f"unknown model {name}")
