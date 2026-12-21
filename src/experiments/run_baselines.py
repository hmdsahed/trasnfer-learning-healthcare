"""Run the first transfer baselines from one source domain to one target domain.

Example (from the repository root):
    python -m src.experiments.run_baselines \\
        --source data/processed/nhanes_harmonized.csv \\
        --target data/processed/knhanes_harmonized.csv \\
        --task dm --out results/nhanes_to_knhanes_dm

For every seed the target is split once into adaptation (70%) and held-out test (30%).
Label budgets are nested subsets of the adaptation part. The decision threshold is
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
from src.evaluation.splits import label_budgets, target_split
from src.models.features import LABELS, feature_list
from src.transfer.strategies import STRATEGIES, fit_strategy, uses_target

DEFAULT_BUDGETS = [0.05, 0.10, 0.20, 0.50, 1.0]
METRICS = ["roc_auc", "pr_auc", "brier", "sensitivity", "specificity", "precision", "f1"]


def oof_threshold(strategy, model_name, Xs, ys, Xt, yt, seed, folds=3) -> float:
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
            m = fit_strategy(strategy, model_name, Xs, ys, X.iloc[tr], y[tr], seed)
        else:
            m = fit_strategy(strategy, model_name, X.iloc[tr], y[tr], Xt, yt, seed)
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return youden_threshold(y, oof)


def run(source: pd.DataFrame, target: pd.DataFrame, task: str, budgets=DEFAULT_BUDGETS,
        seeds=range(5), models=("logreg", "xgb"), strategies=STRATEGIES, extended=False,
        test_size=0.3, verbose=True) -> pd.DataFrame:
    label = LABELS[task]
    feats = feature_list(task, extended)
    src = source[source[label].notna()]
    Xs, ys = src[feats], src[label].astype(int).to_numpy()
    rows = []
    for seed in seeds:
        split = target_split(target, label, test_size, seed)
        Xtest, ytest = split.test[feats], split.test[label].astype(int).to_numpy()
        subsets = label_budgets(split.adapt, label, list(budgets), seed)
        for model_name in models:
            for strategy in strategies:
                if strategy == "xgb_warm_start" and model_name != "xgb":
                    continue
                for b in (budgets if uses_target(strategy) else [0.0]):
                    t0 = time.time()
                    sub = subsets[b] if uses_target(strategy) else split.adapt.iloc[:0]
                    Xt, yt = sub[feats], sub[label].astype(int).to_numpy()
                    model = fit_strategy(strategy, model_name, Xs, ys, Xt, yt, seed)
                    thr = oof_threshold(strategy, model_name, Xs, ys, Xt, yt, seed)
                    res = evaluate(ytest, model.predict_proba(Xtest)[:, 1], thr)
                    rows.append({"task": task, "seed": seed, "model": model_name,
                                 "strategy": strategy, "budget": b, "n_target_train": len(yt),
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
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--task", choices=list(LABELS), required=True)
    p.add_argument("--budgets", type=float, nargs="+", default=DEFAULT_BUDGETS,
                   help="fractions (<= 1) or numbers of people (> 1) of the adaptation partition")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--models", nargs="+", default=["logreg", "xgb"])
    p.add_argument("--extended", action="store_true", help="add the extended feature tier")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    source = pd.read_csv(a.source, low_memory=False)
    target = pd.read_csv(a.target, low_memory=False)
    runs = run(source, target, a.task, a.budgets, range(a.seeds), a.models, extended=a.extended)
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
