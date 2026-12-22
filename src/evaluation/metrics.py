"""Class-sensitive metrics. Accuracy is reported but never on its own."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score, roc_curve)


EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_intercept(y, offset, iters=200) -> float:
    """Maximum-likelihood intercept a for logit P(y=1) = a + offset (offset held fixed)."""
    y, offset = np.asarray(y, dtype=float), np.asarray(offset, dtype=float)
    a = 0.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-np.clip(a + offset, -35, 35)))
        grad, hess = np.sum(y - q), np.sum(q * (1 - q))
        if hess < 1e-12:
            break
        step = float(np.clip(grad / hess, -2, 2))  # damped Newton: no overshoot
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def fit_intercept_slope(y, lp, iters=300) -> tuple[float, float]:
    """Unpenalised logistic regression of y on the linear predictor lp: (intercept, slope).

    Plain Newton-Raphson, so it behaves the same on every scikit-learn version.
    """
    y, lp = np.asarray(y, dtype=float), np.asarray(lp, dtype=float)
    X = np.column_stack([np.ones_like(lp), lp])
    beta = np.array([0.0, 1.0])
    for _ in range(iters):
        q = 1 / (1 + np.exp(-np.clip(X @ beta, -35, 35)))
        w = q * (1 - q)
        hess = X.T @ (X * w[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, X.T @ (y - q))
        step *= min(1.0, 2.0 / max(np.max(np.abs(step)), 1e-12))  # damped Newton
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def calibration(y, p) -> dict:
    """Calibration on held-out data. Perfect calibration: intercept 0, slope 1, O/E 1.

    cal_intercept : calibration-in-the-large (intercept with the model's logit as offset);
                    > 0 means the model predicts too low on average
    cal_slope     : < 1 means predictions are too extreme, > 1 too modest
    oe_ratio      : observed cases / expected (sum of predicted risks)
    brier_scaled  : 1 - Brier / Brier of always predicting the test prevalence (higher is better)
    """
    y = np.asarray(y).astype(int)
    lp = logit(p)
    prev = y.mean()
    _, slope = fit_intercept_slope(y, lp)
    return {
        "cal_intercept": fit_intercept(y, lp),
        "cal_slope": slope,
        "oe_ratio": y.sum() / np.clip(np.asarray(p), EPS, 1).sum(),
        "brier_scaled": 1 - brier_score_loss(y, p) / (prev * (1 - prev)),
    }


def youden_threshold(y, p) -> float:
    """Threshold maximising sensitivity + specificity - 1 (chosen on training data only)."""
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))


def evaluate(y, p, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * sens / (prec + sens) if prec and sens and not np.isnan(prec) else 0.0
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        **calibration(y, p),
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1": f1,
        "accuracy": (tp + tn) / len(y),
        "threshold": threshold,
        "prevalence": y.mean(),
        "n_test": len(y),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
