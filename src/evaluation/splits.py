"""Leakage-safe target splits and nested label budgets.

Rules (docs/curation_plan.md):
1. The target domain is split ONCE per seed into an adaptation partition and a held-out
   test partition, before anything else. The test partition is never used for training,
   tuning, thresholds or feature choices.
2. Label budgets (e.g. 5%, 10% ... or 100, 500 people) are drawn ONLY from the
   adaptation partition, stratified by the label, and are nested: the 10% set contains
   the 5% set, so results across budgets differ only by the added labels.
3. One row = one participant in these surveys (cross-sectional), so splitting by row is
   splitting by participant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class TargetSplit:
    adapt: pd.DataFrame
    test: pd.DataFrame


def target_split(df: pd.DataFrame, label: str, test_size: float = 0.3, seed: int = 0) -> TargetSplit:
    """Stratified adaptation/test split of the labelled target rows."""
    labelled = df[df[label].notna()]
    adapt, test = train_test_split(
        labelled, test_size=test_size, stratify=labelled[label], random_state=seed)
    return TargetSplit(adapt=adapt, test=test)


def budget_size(budget: float, n: int) -> int:
    """A budget <= 1 is a fraction of the adaptation partition; > 1 is a number of people."""
    k = int(round(budget * n)) if budget <= 1 else int(budget)
    return min(max(k, 0), n)


def label_budgets(adapt: pd.DataFrame, label: str, budgets: list[float], seed: int = 0,
                  min_per_class: int = 2) -> dict[float, pd.DataFrame]:
    """Nested, stratified subsets of the adaptation partition, one per budget."""
    rng = np.random.default_rng(seed)
    y = adapt[label].to_numpy()
    classes = np.unique(y)
    # One random order per class; every budget takes a prefix of each, so budgets nest.
    order = {c: rng.permutation(np.flatnonzero(y == c)) for c in classes}
    share = {c: len(order[c]) / len(y) for c in classes}
    out = {}
    for b in budgets:
        k = budget_size(b, len(y))
        take = []
        for c in classes:
            kc = int(round(k * share[c]))
            kc = min(max(kc, min_per_class), len(order[c]))
            take.append(order[c][:kc])
        idx = np.sort(np.concatenate(take))
        out[b] = adapt.iloc[idx]
    return out
