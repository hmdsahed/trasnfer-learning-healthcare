"""Adapt foreign models with reports of the 2022 Bangladesh survey; test on the 2017-18 survey.

The numbers below are printed in two open papers, so this needs no 2022 records. The rule for the
test is the second one in ``docs/report_only_pass_rule.md``.

    python -m src.experiments.run_other_survey --source us=nhanes_harmonized.csv \
        kr=knhanes_harmonized.csv in=nfhs5_harmonized.csv --target bdhs2017_harmonized.csv \
        --out results/other_survey.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate
from src.experiments.run_report_only import KEEP, source_scores
from src.models.features import LABELS
from src.transfer.report_only import (CORE, Bands, add_other_inputs, expit, input_correlation,
                                      report_only_risk, synthetic_population)
from src.transfer.summary_rivals import entropy_balance, sage

# (people, rate in %) per group. Hypertension: PMC13809506, Table 3 (weighted rates).
# Diabetes: PMC12487037, Table 3 (unweighted rates).
PRINTED = {
    "htn": (Bands((35, 40, 45, 50, 55, 60, 65), (18.5, 23, 27.5), 85), {
        "age": [(5601, 7.0), (1615, 16.8), (1304, 21.7), (1153, 27.2), (957, 32.6),
                (865, 35.4), (809, 37.8), (1456, 45.4)],
        "sex": [(7644, 23.4), (6116, 17.4)],
        "education": [(3490, 29.9), (3477, 19.6), (4552, 15.7), (2241, 17.9)],
        "bmi": [(2066, 12.6), (5453, 14.8), (4401, 25.2), (1731, 35.9)],
    }),
    "dm": (Bands(age_max=85), {
        "age": [(2586, 6.38), (3074, 10.67), (2953, 16.59), (2127, 24.26), (1678, 24.25),
                (1417, 24.42)],
        "sex": [(7631, 16.81), (6204, 15.62)],
        "education": [(3484, 17.28), (3501, 16.62), (4602, 15.04), (2248, 16.73)],
        "bmi": [(2093, 10.27), (7945, 14.31), (3106 + 691, (695 + 205) / (3106 + 691) * 100)],
    }),
}


def printed_report(task):
    """The published numbers as a report. The overall rate follows from the rates by sex."""
    bands, groups = PRINTED[task]
    rows = {f"{k}{i}": v for k, vs in groups.items() for i, v in enumerate(vs)}
    n = sum(v[0] for v in groups["sex"])
    rows = {"all": (n, sum(a * b for a, b in groups["sex"]) / n), **rows}
    r = pd.DataFrame(rows, index=["n", "rate"]).T.astype(float)
    r["rate"] = (r["rate"] / 100).round(4)
    r.insert(1, "share", r["n"] / n)
    return r, bands


def risks(sources, target, task, max_source_rows=20000, seed=0):
    """Test people, their outcomes and the risks from every method (sources averaged)."""
    label = LABELS[task]
    test = target[target[label].notna()].reset_index(drop=True)
    report, bands = printed_report(task)
    fitted = {k: source_scores(d, task, target, max_source_rows) for k, d in sources.items()}
    out = report_only_risk(test, fitted, report, seed, bands)
    logits = {}
    for i, (data, _, _, others) in enumerate(fitted.values()):
        y, names = data[label].to_numpy(float), CORE + others
        people = add_other_inputs(
            synthetic_population(report, input_correlation(data), seed=seed + i, bands=bands),
            data, others, seed + i,
        )
        for name, means in (("sage", None), ("sage_with_means", people)):
            for step, f in sage(data, y, names, report, means, bands).items():
                logits.setdefault(f"{name}_{step}", []).append(f(test))
        logits.setdefault("entropy_balance", []).append(
            entropy_balance(data, y, names, report, bands=bands)(test)
        )
    out |= {k: expit(np.mean(v, axis=0)) for k, v in logits.items()}
    return test, test[label].astype(int).to_numpy(), out


def scaled_brier(y, p, w=None):
    mean = np.average(y, weights=w)
    return 1 - np.average((y - p) ** 2, weights=w) / (mean * (1 - mean))


def village_intervals(test, y, out, reference="report_only", draws=1000, seed=0):
    """95% interval of the gain of ``reference`` over every method, resampling villages."""
    codes, villages = pd.factorize(test["psu"])
    rng = np.random.default_rng(seed)
    gains = {k: [] for k in out if k != reference}
    for _ in range(draws):
        w = np.bincount(rng.integers(len(villages), size=len(villages)), minlength=len(villages))[codes]
        base = scaled_brier(y, out[reference], w)
        for k in gains:
            gains[k].append(base - scaled_brier(y, out[k], w))
    return {k: np.percentile(v, [2.5, 97.5]) for k, v in gains.items()}


def run(sources, target, tasks=("htn", "dm"), draws=1000):
    rows = []
    for task in tasks:
        test, y, out = risks(sources, target, task)
        ci = village_intervals(test, y, out, draws=draws)
        for method, p in out.items():
            res = evaluate(y, p, 0.5)
            low, high = ci.get(method, (np.nan, np.nan))
            gain = scaled_brier(y, out["report_only"]) - res["brier_scaled"]
            rows.append({"task": task, "method": method, "n_test": len(y),
                         **{k: res[k] for k in KEEP}, "gain_of_report_only": gain,
                         "gain_low": low, "gain_high": high})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", nargs="+", required=True, help="name=file.csv, one per country")
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    sources = {k: pd.read_csv(f, low_memory=False) for k, f in (s.split("=", 1) for s in a.source)}
    res = run(sources, pd.read_csv(a.target, low_memory=False))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)
    print(res.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
