"""Learned updating: adapt a source model with few target labels, using how much regions
*inside* the source countries differ as the guide to how far the update may go.

The source model is kept. Only its logit is corrected, so any model that outputs a risk
can be used:

    logit P(y=1) = a + b * (z - c)      z = source model's logit, c = fixed centring value

1. ``learn_prior``: in the source data, let every region (survey stratum) have its own
   (a, b) ~ N(mean, cov) and estimate mean and cov by EM. ``cov`` is what "a normal
   difference between places" looks like. Sampling noise inside a region is accounted for,
   so small regions, and regions without cases, can be used.
2. ``fit_update``: in the target, find the posterior mode of (a, b) under that prior. With
   no labels this is about the source model; with many labels the data decide.
3. A new country may differ more than regions do. The prior covariance is multiplied by
   each value in ``SCALES`` and the resulting models are averaged, weighted by how well
   each scale explains the target labels (Laplace approximation of the evidence).

``fixed_prior`` gives the simple rival: the same update with a hand-set strength.
Status: did not pass its Bangladesh test (docs/method_learned_updating.md), see ``notebooks/07_learned_updating_bangladesh.ipynb``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.evaluation.metrics import logit

SCALES = (1.0, 2.0, 4.0, 8.0, 16.0)  # multiples of the learned covariance
MIN_VAR = 1e-3  # keeps the covariance invertible when regions hardly differ


@dataclass
class Prior:
    mean: np.ndarray  # (a, b)
    cov: np.ndarray
    centre: float
    n_regions: int = 0


def fixed_prior(sd: float, centre: float) -> Prior:
    """Centred on the unchanged source model, same strength for intercept and slope."""
    return Prior(np.array([centre, 1.0]), np.eye(2) * sd ** 2, centre)


def _expit(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def _floor(cov):
    w, u = np.linalg.eigh((cov + cov.T) / 2)
    return (u * np.clip(w, MIN_VAR, None)) @ u.T


def _region_modes(x, y, g, k, mean, cov, start, iters=50):
    """Posterior mode and covariance of (a, b) for all k regions at once (Newton)."""
    prec = np.linalg.inv(cov)
    beta = start.copy()
    for _ in range(iters):
        q = _expit(beta[g, 0] + beta[g, 1] * x)
        r, w = y - q, q * (1 - q)
        grad = np.column_stack([np.bincount(g, r, k), np.bincount(g, r * x, k)]) - (beta - mean) @ prec
        h01 = np.bincount(g, w * x, k)
        hess = np.stack([np.bincount(g, w, k), h01, h01, np.bincount(g, w * x * x, k)], 1).reshape(-1, 2, 2) + prec
        step = np.linalg.solve(hess, grad[:, :, None])[:, :, 0]
        step *= np.minimum(1, 2 / np.maximum(np.abs(step).max(1), 1e-12))[:, None]
        beta += step
        if np.abs(step).max() < 1e-6:
            break
    return beta, np.linalg.inv(hess)


def learn_prior(p_source, y, regions, max_iter=1000, tol=1e-5) -> Prior:
    """Mean and covariance of the correction (a, b) over regions of the source data.

    ``p_source`` should be out-of-fold predictions, otherwise a flexible source model looks
    better calibrated on its own data than it is.
    """
    z, y = logit(p_source), np.asarray(y, dtype=float)
    names, g = np.unique(np.asarray(regions).astype(str), return_inverse=True)
    k = len(names)
    if k < 5:
        raise ValueError(f"learned updating needs at least 5 regions in the source, got {k}")
    centre = float(z.mean())
    x = z - centre
    mean, cov = np.array([centre, 1.0]), np.eye(2) * 0.1
    beta = np.tile(mean, (k, 1))
    for _ in range(max_iter):
        beta, v = _region_modes(x, y, g, k, mean, cov, beta)
        d = beta - beta.mean(0)
        new = _floor((v + d[:, :, None] * d[:, None, :]).mean(0))
        change = max(np.abs(new - cov).max(), np.abs(beta.mean(0) - mean).max())
        mean, cov = beta.mean(0), new
        if change < tol:
            break
    return Prior(mean, cov, centre, k)


def fit_update(p_source, y, prior: Prior, scale: float = 1.0):
    """Posterior mode of (a, b) on the target labels, and the log evidence of this scale."""
    x, y = logit(p_source) - prior.centre, np.asarray(y, dtype=float)
    cov = prior.cov * scale
    beta, v = _region_modes(x, y, np.zeros(len(y), dtype=int), 1, prior.mean, cov, prior.mean[None, :])
    beta = beta[0]
    eta = np.clip(beta[0] + beta[1] * x, -35, 35)
    loglik = np.sum(y * eta - np.logaddexp(0, eta))
    d = beta - prior.mean
    evidence = (loglik - 0.5 * d @ np.linalg.solve(cov, d)
                + 0.5 * np.linalg.slogdet(v[0])[1] - 0.5 * np.linalg.slogdet(cov)[1])
    return beta, float(evidence)


class LearnedUpdate:
    """Source model + correction, averaged over prior scales."""

    def __init__(self, base, prior: Prior, scales=SCALES):
        self.base, self.prior, self.scales = base, prior, tuple(scales)

    def fit(self, X, y):
        p = self.base.predict_proba(X)[:, 1]
        fits = [fit_update(p, y, self.prior, s) for s in self.scales]
        self.betas = np.array([f[0] for f in fits])
        e = np.array([f[1] for f in fits])
        self.weights = np.exp(e - e.max())
        self.weights /= self.weights.sum()
        return self

    def predict_proba(self, X):
        x = logit(self.base.predict_proba(X)[:, 1]) - self.prior.centre
        p = sum(w * _expit(a + b * x) for w, (a, b) in zip(self.weights, self.betas))
        return np.column_stack([1 - p, p])
