"""Rivals that also update a source model from group summaries of the target, without records.

``sage`` follows Zhang and Rothenhaeusler, "Summary-powered prediction under distribution shift"
(arXiv 2609.30908, Algorithms 1 and 2), written from the paper, not from the authors' code. Their
method can also use the mean of each input within each group. Survey reports rarely print those
means, so they are optional here. ``entropy_balance`` is the reweighting they compare with:
source people are weighted until their group shares and group rates equal the report's.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.transfer.report_only import STANDARD, expit, report_groups


def _design(X, names, mean, sd):
    return np.column_stack([np.ones(len(X)), ((X[names].fillna(mean) - mean) / sd).to_numpy(float)])


def _summaries(source, y, report, bands):
    """Group indicators, group x outcome, and the same two moments in the target."""
    g = report_groups(source, bands)[report.index]
    use = ((g.sum() > 20) & (report["n"] > 0)).to_numpy()
    g = g.to_numpy()[:, use]
    share, rate = report["share"].to_numpy()[use], report["rate"].to_numpy()[use]
    return g, np.column_stack([g, g * y[:, None]]), np.r_[share, share * rate]


def _independent(Z):
    """Columns that are not determined by an intercept and the earlier columns."""
    kept, basis = [], [np.ones(len(Z)) / np.sqrt(len(Z))]
    for j in range(Z.shape[1]):
        v = Z[:, j].astype(float)
        size = np.linalg.norm(v - v.mean())
        for _ in range(2):
            Q = np.column_stack(basis)
            v = v - Q @ (Q.T @ v)
        if size > 0 and np.linalg.norm(v) > 0.02 * size:
            kept.append(j)
            basis.append(v / np.linalg.norm(v))
    return kept


def sage(source, y, names, report, group_means=None, bands=STANDARD):
    """Returns {step: function X -> logit} for the estimated step ("auto") and fixed steps.

    ``group_means``: optional people whose input means within each group are taken as the target's.
    """
    d = source.dropna(subset=names)
    y = np.asarray(y, float)[source[names].notna().all(axis=1).to_numpy()]
    mean, sd = d[names].mean(), d[names].std()
    X = _design(d, names, mean, sd)
    fit = LogisticRegression(C=1e6, max_iter=1000).fit(X[:, 1:], y)
    theta = np.r_[fit.intercept_, fit.coef_[0]]
    p = expit(X @ theta)
    H = (X * (p * (1 - p))[:, None]).T @ X / len(X)
    g, Z, target = _summaries(d, y, report, bands)
    if group_means is not None:
        use = ((report_groups(d, bands)[report.index].sum() > 20) & (report["n"] > 0)).to_numpy()
        gt = report_groups(group_means, bands)[report.index].to_numpy()[:, use]
        Xt = _design(group_means, names, mean, sd)
        for k in range(1, X.shape[1]):
            Z = np.column_stack([Z, g * X[:, [k]]])
            target = np.r_[target, (gt * Xt[:, [k]]).mean(0)]
    keep = _independent(Z)
    Z, target = Z[:, keep], target[keep]
    centred = Z - Z.mean(0)
    beta = np.linalg.lstsq(centred, (p - y)[:, None] * X, rcond=None)[0]
    step = np.linalg.solve(H, (target - Z.mean(0)) @ beta)
    n_s, n_t = len(d), float(report["n"].max())
    diff = target - Z.mean(0)
    z2 = diff @ np.linalg.solve(np.cov(centred.T), diff) / (1 / n_s + 1 / n_t)
    shift = (1 / n_s + 1 / n_t) * max(z2 / len(diff) - 1, 0)
    auto = (1 / n_s + shift) / (1 / n_s + shift + 1 / n_t)

    def at(gamma):
        return lambda new: _design(new, names, mean, sd) @ (theta - gamma * step)

    return {"auto": at(auto), **{s: at(s) for s in (0.1, 0.25, 0.5, 0.75, 1.0)}}


def entropy_balance(source, y, names, report, ridge=1e-3, max_iter=200, bands=STANDARD):
    """Logistic model fitted to source people weighted to match the report. Returns X -> logit.

    ``ridge`` allows small misses, needed because the report is rounded and noisy.
    """
    y = np.asarray(y, float)
    _, Z, target = _summaries(source, y, report, bands)
    keep = _independent(Z)
    Z, target = Z[:, keep], target[keep]
    scale = Z.std(0)
    Z = (Z - target) / scale
    lam = np.zeros(Z.shape[1])

    def loss(lam):
        a = Z @ lam
        top = a.max()
        return top + np.log(np.exp(a - top).mean()) + ridge * lam @ lam / 2

    for _ in range(max_iter):
        a = Z @ lam
        w = np.exp(a - a.max())
        w /= w.sum()
        m = w @ Z
        H = (Z * w[:, None]).T @ Z - np.outer(m, m) + ridge * np.eye(len(m))
        step = -np.linalg.solve(H, m + ridge * lam)
        s, now = 1.0, loss(lam)
        while s > 1e-6 and loss(lam + s * step) > now:
            s /= 2
        lam = lam + s * step
        if np.abs(s * step).max() < 1e-6:
            break
    mean, sd = source[names].mean(), source[names].std()
    X = _design(source, names, mean, sd)
    fit = LogisticRegression(C=1.0, max_iter=1000).fit(X[:, 1:], y, sample_weight=w * len(w))
    return lambda new: _design(new, names, mean, sd)[:, 1:] @ fit.coef_[0] + fit.intercept_[0]
