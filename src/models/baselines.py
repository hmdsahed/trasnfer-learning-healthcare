"""Base models. Kept small and fixed (no tuning yet) so strategies are compared fairly.

``tabpfn`` is TabPFN, a pretrained transformer for small tables (Prior Labs). It runs
locally (no hosted API, so no person-level data leaves the machine) and is optional:
``pip install tabpfn``. The default is the TabPFN v2 checkpoint, which downloads from
Hugging Face without a licence prompt. Set ``TABPFN_VERSION=v2.5`` (or later) to use a
gated checkpoint after accepting its licence. v2 handles at most 10,000 training rows,
so strategies subsample the source for it (``TABPFN_MAX_ROWS``). A GPU is strongly
recommended (Colab: Runtime > Change runtime type > T4 GPU).
"""

from __future__ import annotations

import os

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

TABPFN_MAX_ROWS = 10_000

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
    if name == "tabpfn":
        return make_tabpfn(seed)
    raise ValueError(f"unknown model {name}")


def make_tabpfn(seed: int = 0):
    try:
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("TabPFN is not installed: pip install tabpfn") from e
    version = ModelVersion(os.environ.get("TABPFN_VERSION", "v2"))
    return TabPFNClassifier.create_default_for_version(
        version, random_state=seed, ignore_pretraining_limits=True)
