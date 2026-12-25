"""Run the transfer baselines from one or more source domains to one target domain.

Example (from the repository root):
    python -m src.experiments.run_baselines \\
        --source data/processed/nhanes_harmonized.csv \\
        --target data/processed/knhanes_harmonized.csv \\
        --task dm --out results/nhanes_to_knhanes_dm

Several sources are stacked into one: ``--source nhanes.csv knhanes.csv``. Features with
no values in the target (smoking in the Bangladesh DHS) are dropped automatically.

For every seed the target is split once into adaptation (70%) and held-out test (30%).
Label budgets are nested random subsets of the adaptation part, so the number of cases in
a small budget varies from seed to seed (``n_target_cases``); use many seeds for them. The decision threshold is
chosen by Youden's J on out-of-fold predictions from the training data only (target
budget when the strategy uses one, otherwise the source), never on the test set.

Writes ``runs.csv`` (one row per seed x budget x model x strategy) and ``summary.csv``
(mean and standard deviation over seeds).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.evaluation.metrics import evaluate, youden_threshold
from src.evaluation.splits import SAMPLING, label_budgets, target_split
from src.models.features import LABELS, feature_list
from src.transfer.strategies import ALL_STRATEGIES, LEARNED, STRATEGIES, fit_strategy, uses_target

DEFAULT_BUDGETS = [0.05, 0.10, 0.20, 0.50, 1.0]
METRICS = ["roc_auc", "pr_auc", "brier", "brier_scaled", "cal_intercept", "cal_slope",
           "oe_ratio", "sensitivity", "specificity", "precision", "f1"]


def oof_threshold(strategy, model_name, Xs, ys, Xt, yt, seed, folds=3, regions=None) -> float:
    """Youden threshold from out-of-fold predictions on the strategy's own training data."""
    if uses_target(strategy):
        X, y = Xt, np.asarray(yt)
    else:
        X, y = Xs, np.asarray(ys)
    n_splits = min(folds, int(np.bincount(y.astype(int)).min()))
    if n_splits < 2:
        return 0.5
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        if uses_target(strategy):
            m = fit_strategy(strategy, model_name, Xs, ys, X.iloc[tr], y[tr], seed, regions)
        else:
            m = fit_strategy(strategy, model_name, X.iloc[tr], y[tr], Xt, yt, seed)
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return youden_threshold(y, oof)


def source_regions(src: pd.DataFrame) -> np.ndarray:
    """Region of every source row: survey stratum within dataset and survey round.

    Strata are the finest geography all tables share: district x urban/rural in India,
    region-based strata in Korea and Bangladesh, masked strata in the US. Their codes are
    only unique within a survey round.
    """
    if src["strata"].isna().any():
        raise ValueError("learned updating needs a stratum for every source row")
    return (src["dataset_id"].astype(str) + "|" + src["survey_year"].astype(str) + "|"
            + src["strata"].astype(str)).to_numpy()


def cap_per_dataset(src: pd.DataFrame, label: str, max_rows, seed: int = 0) -> pd.DataFrame:
    """Stratified random subsample of at most ``max_rows`` labelled rows per dataset_id.

    Keeps a very large source (India: about 700,000 adults) from swamping the others and
    keeps run times sensible. The same subsample is used for every seed.
    """
    if not max_rows or "dataset_id" not in src:
        return src
    parts = []
    for _, d in src.groupby("dataset_id", sort=False):
        if len(d) > max_rows:
            frac = max_rows / len(d)
            d = d.groupby(label, group_keys=False).sample(frac=frac, random_state=seed)
        parts.append(d)
    return pd.concat(parts)


def run(source: pd.DataFrame, target: pd.DataFrame, task: str, budgets=DEFAULT_BUDGETS,
        seeds=range(5), models=("logreg", "xgb"), strategies=STRATEGIES, extended=False,
        test_size=0.3, verbose=True, drop=(), max_source_rows=None,
        sampling="random") -> pd.DataFrame:
    label = LABELS[task]
    feats = [f for f in feature_list(task, extended) if f not in set(drop)]
    empty = [f for f in feats if target[f].isna().all()]
    if empty:  # e.g. smoking was not collected in the Bangladesh DHS biomarker module
        print(f"Dropping features with no values in the target: {empty}")
        feats = [f for f in feats if f not in empty]
    src = cap_per_dataset(source[source[label].notna()], label, max_source_rows)
    Xs, ys = src[feats], src[label].astype(int).to_numpy()
    regions = source_regions(src) if set(strategies) & set(LEARNED) else None
    rows = []
    for seed in seeds:
        split = target_split(target, label, test_size, seed)
        Xtest, ytest = split.test[feats], split.test[label].astype(int).to_numpy()
        subsets = label_budgets(split.adapt, label, list(budgets), seed, sampling)
        for model_name in models:
            for strategy in strategies:
                if strategy == "xgb_warm_start" and model_name != "xgb":
                    continue
                for b in (budgets if uses_target(strategy) else [0.0]):
                    t0 = time.time()
                    sub = subsets[b] if uses_target(strategy) else split.adapt.iloc[:0]
                    Xt, yt = sub[feats], sub[label].astype(int).to_numpy()
                    model = fit_strategy(strategy, model_name, Xs, ys, Xt, yt, seed, regions)
                    thr = oof_threshold(strategy, model_name, Xs, ys, Xt, yt, seed, regions=regions)
                    res = evaluate(ytest, model.predict_proba(Xtest)[:, 1], thr)
                    rows.append({"task": task, "seed": seed, "model": model_name,
                                 "strategy": strategy, "budget": b, "n_target_train": len(yt),
                                 "n_target_cases": int(yt.sum()), "budget_sampling": sampling,
                                 "n_source": len(ys), **res})
                    if verbose:
                        print(f"seed {seed} {model_name:<6} {strategy:<15} budget {b:<6} "
                              f"n_t={len(yt):>6}  AUC {res['roc_auc']:.3f}  PR-AUC {res['pr_auc']:.3f}  "
                              f"sens {res['sensitivity']:.2f}  ({time.time() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["task", "model", "strategy", "budget"])
    out = g[METRICS].agg(["mean", "std"]).round(3)
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.insert(0, "n_target_train", g["n_target_train"].mean().round().astype(int))
    return out.reset_index()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, nargs="+", required=True,
                   help="one or more harmonised source tables (several are stacked into one source)")
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--task", choices=list(LABELS), required=True)
    p.add_argument("--budgets", type=float, nargs="+", default=DEFAULT_BUDGETS,
                   help="fractions (<= 1) or numbers of people (> 1) of the adaptation partition")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--models", nargs="+", default=["logreg", "xgb"])
    p.add_argument("--extended", action="store_true", help="add the extended feature tier")
    p.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=ALL_STRATEGIES)
    p.add_argument("--max-source-rows", type=int, default=None,
                   help="cap each source dataset at this many labelled rows (stratified sample)")
    p.add_argument("--budget-sampling", choices=SAMPLING, default="random",
                   help="how label budgets are drawn; 'stratified' only reproduces results v0-v3")
    p.add_argument("--drop", nargs="*", default=[], help="features to leave out")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    source = pd.concat([pd.read_csv(s, low_memory=False) for s in a.source], ignore_index=True)
    target = pd.read_csv(a.target, low_memory=False)
    runs = run(source, target, a.task, a.budgets, range(a.seeds), a.models, a.strategies,
               extended=a.extended, drop=a.drop, max_source_rows=a.max_source_rows,
               sampling=a.budget_sampling)
    a.out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(a.out / "runs.csv", index=False)
    summ = summarize(runs)
    summ.to_csv(a.out / "summary.csv", index=False)
    cols = ["model", "strategy", "budget", "n_target_train", "roc_auc_mean", "roc_auc_std",
            "pr_auc_mean", "sensitivity_mean", "specificity_mean", "brier_mean"]
    print("\n" + summ[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
