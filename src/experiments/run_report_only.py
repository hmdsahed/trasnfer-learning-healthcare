"""Can a published report alone adapt foreign risk models, and do the foreign models add anything?

Every split of the target survey sets test people aside (30%) and then forms separate "report"
people, who are only seen as a printed table (group shares and rates, rounded to 0.1%). The
ceiling, ``local_model``, is trained on the individual records of the same report people.

    python -m src.experiments.run_report_only --source us=nhanes_harmonized.csv \
        kr=knhanes_harmonized.csv --target bdhs2017_harmonized.csv --task htn --out results/htn.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate, logit
from src.evaluation.splits import target_split
from src.experiments.run_baselines import cap_per_dataset
from src.models.baselines import make_model
from src.models.features import LABELS, feature_list
from src.transfer.report_only import CORE, make_report, report_only_risk

REPORT_SIZES = (500, None)  # None = everyone who is not a test person, about half of them
KEEP = ["roc_auc", "brier_scaled", "cal_intercept", "cal_slope", "oe_ratio"]
RIVALS = ("overall_only", "tables_straight", "tables_curved", "tables_average")


def source_scores(data, task, target, max_rows):
    """(data, full score, core score, other inputs) of one source country."""
    label = LABELS[task]
    feats = [f for f in feature_list(task) if target[f].notna().any() and data[f].notna().any()]
    d = cap_per_dataset(data[data[label].notna()], label, max_rows)
    y = d[label].astype(int)

    def score(names):
        model = make_model("logreg", 0).fit(d[names], y)
        return lambda X: logit(model.predict_proba(X[names])[:, 1])

    return d, score(feats), score(CORE), [f for f in feats if f not in CORE]


def run(sources: dict, target, task, seeds=range(50), max_source_rows=20000):
    label = LABELS[task]
    fitted = {k: source_scores(d, task, target, max_source_rows) for k, d in sources.items()}
    settings = {k: {k: v} for k, v in fitted.items()}
    if len(fitted) > 1:
        settings["all"] = fitted
    feats = [f for f in feature_list(task) if target[f].notna().any()]
    rows = []
    for seed in seeds:
        split = target_split(target, label, 0.3, seed)
        order = np.random.default_rng([seed, 1]).permutation(len(split.adapt))
        people = split.adapt.iloc[np.array_split(order, 2)[0]]
        test, y_test = split.test, split.test[label].astype(int).to_numpy()
        local = make_model("logreg", 0).fit(people[feats], people[label].astype(int))
        p_local = local.predict_proba(test[feats])[:, 1]
        for size in REPORT_SIZES:
            printed = people if size is None else people.iloc[:size]
            report = make_report(printed, printed[label])
            for name, chosen in settings.items():
                out = report_only_risk(test, chosen, report, seed) | {"local_model": p_local}
                for method, p in out.items():
                    res = evaluate(y_test, p, 0.5)
                    rows.append({"task": task, "source": name, "report": size or "full",
                                 "n_report": len(printed), "seed": seed, "method": method,
                                 **{k: res[k] for k in KEEP}})
    return pd.DataFrame(rows)


def check(results: pd.DataFrame) -> pd.DataFrame:
    """The pass rule of ``docs/report_only_pass_rule.md``: one row per disease and report size."""
    r = results[results["source"] == "all"]
    w = r.pivot_table(index=["task", "report"], columns="method", values="brier_scaled")
    tables = w[["tables_straight", "tables_curved", "tables_average"]].max(axis=1)
    out = pd.DataFrame({"report_only": w["report_only"], "best_tables_only": tables,
                        "overall_only": w["overall_only"], "local_model": w["local_model"]})
    out["gain_over_tables"] = out["report_only"] - out["best_tables_only"]
    out["gain_over_overall"] = out["report_only"] - out["overall_only"]
    out["passes"] = (out[["gain_over_tables", "gain_over_overall"]] >= 0.005).all(axis=1)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", nargs="+", required=True, help="name=file.csv, one per country")
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--task", choices=list(LABELS), required=True)
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--max-source-rows", type=int, default=20000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    sources = {k: pd.read_csv(f, low_memory=False) for k, f in (s.split("=", 1) for s in a.source)}
    target = pd.read_csv(a.target, low_memory=False)
    res = run(sources, target, a.task, range(a.seeds), a.max_source_rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)
    print(res.groupby(["report", "source", "method"], sort=False)[KEEP].mean().round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
