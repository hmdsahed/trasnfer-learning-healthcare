"""Adapt a source model with a country's published tables instead of patient labels.

Survey reports print how common a disease is overall and by age, sex, BMI or education.
``fit_tables`` corrects the source model's logit z,

    logit P(y=1) = z + a + b * (z - c) + (one offset per published group),

so that the mean predicted risk in every published group matches its published prevalence.
It needs target people *without* outcomes (their inputs only) and the tables. Corrections
start at zero and are held back by ``sd``, so a noisy table row moves the model little.

With ``OVERALL`` only ``a`` is used: this is the usual correction for a different overall
prevalence, and the simple rival that detailed tables have to beat.

Status: exploratory, see ``notebooks/08_published_tables_bangladesh.ipynb``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OVERALL, TWO_NUMBERS, FULL = "overall", "two_numbers", "full"
SD = {OVERALL: (5, 0, 0), TWO_NUMBERS: (5, 1, 0), FULL: (5, 1, 0.25)}  # sd of a, b, offsets
AGE_CUTS, BMI_CUTS = (25, 30, 35, 40, 45, 50, 55, 60, 65), (18.5, 25, 30)


def _expit(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def table_groups(X: pd.DataFrame) -> pd.DataFrame:
    """1/0 columns: everyone, sex, age band, BMI class, education level. Missing = in no group.

    One-way groups only, because published reports often do not cross age with sex.
    """
    out = {"all": np.ones(len(X))}
    age = np.digitize(X["age"], AGE_CUTS)
    for s in (0, 1):
        out[f"sex{s}"] = X["sex"] == s
    for a in range(len(AGE_CUTS) + 1):
        out[f"age{a}"] = age == a
    bmi = np.where(X["bmi"].notna(), np.digitize(X["bmi"], BMI_CUTS), -1)
    for b in range(len(BMI_CUTS) + 1):
        out[f"bmi{b}"] = bmi == b
    for e in range(4):
        out[f"education{e}"] = X["education"] == e
    return pd.DataFrame(out, index=X.index).astype(float)


def make_table(X: pd.DataFrame, y) -> pd.DataFrame:
    """The 'published report': prevalence and number of people per group."""
    g = table_groups(X)
    n = g.sum()
    return pd.DataFrame({"n": n, "prevalence": g.mul(np.asarray(y, float), axis=0).sum() / n.where(n > 0)})


def fit_tables(z, X: pd.DataFrame, table: pd.DataFrame, detail: str = FULL, max_iter: int = 200):
    """Fit on target people without outcomes; returns a function (z, X) -> risk."""
    z = np.asarray(z, float)
    centre = float(z.mean())
    sd_a, sd_b, sd_g = SD[detail]
    rows = ["all"] if detail == OVERALL else list(table.index)
    g = table_groups(X)[rows].to_numpy()
    size = g.sum(0)
    n, prev = table.loc[rows, "n"].to_numpy(float), table.loc[rows, "prevalence"].to_numpy(float)
    use = (size > 0) & (n > 0)
    g, size, n, prev = g[:, use], size[use], n[use], prev[use]
    offsets = [r for r, u in zip(rows, use) if u and r != "all"] if sd_g else []

    def design(z, X):
        cols = [np.ones(len(z))]
        if sd_b:
            cols.append(z - centre)
        if offsets:
            cols.extend(table_groups(X)[offsets].to_numpy().T)
        return np.column_stack(cols)

    B = design(z, X)
    sds = np.array([sd_a] + ([sd_b] if sd_b else []) + [sd_g] * len(offsets), float)
    theta, best = np.zeros(B.shape[1]), np.inf
    var = np.clip(prev * (1 - prev), 0.01, None) / n  # sampling noise of a published number

    def loss(t):
        m = g.T @ _expit(z + B @ t) / size
        return np.sum((prev - m) ** 2 / var) + np.sum((t / sds) ** 2)

    best = loss(theta)
    for _ in range(max_iter):  # Gauss-Newton with step halving
        q = _expit(z + B @ theta)
        m = g.T @ q / size
        J = (g * (q * (1 - q))[:, None]).T @ B / size[:, None]
        step = np.linalg.solve(J.T @ (J / var[:, None]) + np.diag(1 / sds ** 2),
                               J.T @ ((prev - m) / var) - theta / sds ** 2)
        t = 1.0
        while t > 1e-4 and loss(theta + t * step) > best:
            t /= 2
        if t <= 1e-4:
            break
        theta = theta + t * step
        new = loss(theta)
        if best - new < 1e-8 * max(best, 1):
            break
        best = new
    return lambda z_new, X_new: _expit(np.asarray(z_new, float) + design(np.asarray(z_new, float), X_new) @ theta)
