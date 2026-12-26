"""Is a country's published prevalence table worth more than a few local labels?

One row per split and method. Every split of the target survey makes three separate groups:
- test people (30%);
- "report" people: their outcomes are only seen as a prevalence table;
- "clinic" people: their inputs are known. The label budgets are drawn from them.

    python -m src.experiments.run_tables --source nhanes_harmonized.csv \
        --target bdhs2017_harmonized.csv --task htn --seeds 50 --out results/us_htn.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate, logit
from src.evaluation.splits import label_budgets, target_split
from src.experiments.run_baselines import cap_per_dataset
from src.models.features import LABELS, feature_list
from src.transfer.learned_update import fit_update, fixed_prior
from src.transfer.strategies import fit_strategy, source_model
from src.transfer.table_update import (FULL, OVERALL, TWO_NUMBERS, _expit, fit_tables,
                                       make_table)

LABEL_BUDGETS = (50, 100, 250)
KEEP = ["roc_auc", "brier_scaled", "cal_intercept", "cal_slope", "oe_ratio"]


def corrected(p_fit, y, sd):
    """Fixed shrinkage of a risk score; returns a function risk -> corrected risk."""
    centre = float(logit(p_fit).mean())
    (a, b), _ = fit_update(p_fit, y, fixed_prior(sd, centre))
    return lambda p: _expit(a + b * (logit(p) - centre))


def run(source, target, task, seeds=range(50), max_source_rows=50000, model_name="logreg"):
    label = LABELS[task]
    feats = [f for f in feature_list(task) if target[f].notna().any()]
    src = cap_per_dataset(source[source[label].notna()], label, max_source_rows)
    Xs, ys = src[feats], src[label].astype(int).to_numpy()
    base = source_model(model_name, Xs, ys, 0)
    risk = lambda d: base.predict_proba(d[feats])[:, 1]  # noqa: E731
    rows = []
    for seed in seeds:
        split = target_split(target, label, 0.3, seed)
        halves = np.random.default_rng([seed, 1]).permutation(len(split.adapt))
        report, clinic = (split.adapt.iloc[h] for h in np.array_split(halves, 2))
        test, y_test = split.test, split.test[label].astype(int).to_numpy()
        table = make_table(report, report[label])
        p_clinic, p_test = risk(clinic), risk(test)
        out = {"as_is": p_test}
        adapted = {}
        for detail in (OVERALL, TWO_NUMBERS, FULL):
            adapted[detail] = fit_tables(logit(p_clinic), clinic, table, detail)
            out[f"table_{detail}"] = adapted[detail](logit(p_test), test)
        budgets = label_budgets(clinic, label, list(LABEL_BUDGETS), seed)
        for n, sub in budgets.items():
            y, p_sub = sub[label].astype(int).to_numpy(), risk(sub)
            out[f"labels_{n}"] = corrected(p_sub, y, 0.5)(p_test)
            both = corrected(adapted[FULL](logit(p_sub), sub), y, 0.25)
            out[f"table_full+labels_{n}"] = both(out[f"table_{FULL}"])
        y_clinic = clinic[label].astype(int).to_numpy()
        out["all_labels_two_numbers"] = corrected(p_clinic, y_clinic, 5.0)(p_test)
        local = fit_strategy("target_only", model_name, Xs, ys, clinic[feats], y_clinic, seed)
        out["all_labels_local_model"] = local.predict_proba(test[feats])[:, 1]
        for name, p in out.items():
            res = evaluate(y_test, p, 0.5)
            rows.append({"task": task, "seed": seed, "method": name, "n_report": len(report),
                         "n_clinic": len(clinic), **{k: res[k] for k in KEEP}})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, nargs="+", required=True)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--task", choices=list(LABELS), required=True)
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--max-source-rows", type=int, default=50000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    source = pd.concat([pd.read_csv(s, low_memory=False) for s in a.source], ignore_index=True)
    target = pd.read_csv(a.target, low_memory=False)
    res = run(source, target, a.task, range(a.seeds), a.max_source_rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)
    print(res.groupby("method")[KEEP].mean().round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
