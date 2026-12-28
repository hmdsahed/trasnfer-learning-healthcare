"""Old Bangladesh 2022 report plus a few people tested in 2017-18. Rule: docs/old_report_pass_rule.md

    python -m src.experiments.run_old_report --source us=nhanes_harmonized.csv \
        kr=knhanes_harmonized.csv in=nfhs5_harmonized.csv --target bdhs2017_harmonized.csv \
        --out results/old_report.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate, logit
from src.experiments.run_other_survey import printed_report
from src.experiments.run_report_only import KEEP, source_scores
from src.models.baselines import make_model
from src.models.features import LABELS, feature_list
from src.transfer.old_report import correct_level, fit_old_report
from src.transfer.report_only import expit, report_only_risk

PEOPLE = (50, 100, 250, 500)
STRENGTHS = ((0.2, 0.05), (0.3, 0.1), (0.5, 0.15), (1.0, 0.15), (1.0, 0.5))
RIVALS = {"report_alone": "tables_average", "foreign_alone": "as_is"}


def village_split(d, seed, share=0.4):
    """Test rows and the other rows in random order; no village is in both."""
    rng = np.random.default_rng([seed, 13])
    villages = rng.permutation(d["psu"].unique())
    is_test = d["psu"].isin(villages[: int(share * len(villages))]).to_numpy()
    return np.flatnonzero(is_test), rng.permutation(np.flatnonzero(~is_test))


def run(sources, target, tasks=("htn", "dm"), seeds=range(100), max_source_rows=20000):
    rows = []
    for task in tasks:
        label = LABELS[task]
        d = target[target[label].notna()].reset_index(drop=True)
        y = d[label].astype(int).to_numpy()
        feats = [f for f in feature_list(task) if d[f].notna().any()]
        fitted = {k: source_scores(s, task, d, max_source_rows) for k, s in sources.items()}
        report, bands = printed_report(task)
        z = {k: logit(p) for k, p in report_only_risk(d, fitted, report, 0, bands).items()}
        for seed in seeds:
            test, others = village_split(d, seed)
            new = {k: v[test] for k, v in z.items()}

            def add(n, method, p):
                res = evaluate(y[test], p, 0.5)
                rows.append({"task": task, "people": n, "seed": seed, "method": method,
                             **{k: res[k] for k in KEEP}})

            add(0, "old_report", expit(new["report_only"]))
            many = others[:4000]
            local = make_model("logreg", 0).fit(d.loc[many, feats], y[many])
            add(len(many), "local_model", local.predict_proba(d.loc[test, feats])[:, 1])
            for n in PEOPLE:
                few = others[:n]
                seen = {k: v[few] for k, v in z.items()}
                add(n, "old_report", expit(fit_old_report(seen, y[few])(new)))
                add(n, "level_and_spread_only",
                    expit(correct_level(seen["report_only"], y[few])(new["report_only"])))
                for name, key in RIVALS.items():
                    for i, (a, b) in enumerate(STRENGTHS):
                        f = correct_level(seen[key], y[few], a, b)
                        add(n, f"{name}_{i}", expit(f(new[key])))
                if n >= 100 and len(np.unique(y[few])) == 2:
                    m = make_model("logreg", 0).fit(d.loc[few, feats], y[few])
                    add(n, "local_model", m.predict_proba(d.loc[test, feats])[:, 1])
    return pd.DataFrame(rows)


def check(res):
    """One row per disease and number of people; the rule uses 50, 100 and 250."""
    w = res.pivot_table(index=["task", "people"], columns="method", values="brier_scaled")
    out = w.loc[(slice(None), list(PEOPLE)), ["old_report", "level_and_spread_only"]].copy()
    for name in RIVALS:
        out[name] = w.filter(regex=f"^{name}_").max(axis=1)
    out["no_people"] = [w.loc[(t, 0), "old_report"] for t, _ in out.index]
    gains = out[list(RIVALS)].rsub(out["old_report"], axis=0)
    out["passes"] = (gains >= 0.005).all(axis=1) & (out["old_report"] >= out["no_people"])
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", nargs="+", required=True, help="name=file.csv, one per country")
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    sources = {k: pd.read_csv(f, low_memory=False) for k, f in (s.split("=", 1) for s in a.source)}
    res = run(sources, pd.read_csv(a.target, low_memory=False), seeds=range(a.seeds))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)
    print(check(res).round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
