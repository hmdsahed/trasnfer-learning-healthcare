"""Combine an out-of-date report, foreign models and a few tested people.

``report_only_risk`` gives several risks for the same person: from the report and foreign models
together, from the report alone, and from the foreign models alone. The first is the starting
point. A few people tested now then correct it in four directions, each held back by a prior:
its level, its spread, and how far to move towards the foreign models or towards the report.
With no tested people the starting point is returned unchanged.

The settings were chosen on US, Korean and Indian cases. See ``docs/old_report_pass_rule.md``.
"""

from __future__ import annotations

import numpy as np

from src.transfer.report_only import expit

START, TOWARDS = "report_only", ("as_is", "tables_average")
SD_LEVEL, SD_SLOPE, SD_TRUST = 0.3, 0.1, 0.5


def _mode(offset, D, y, sd, max_iter=50):
    """Most likely coefficients of a logistic model with normal priors around zero."""
    penalty = 1 / np.asarray(sd, float) ** 2
    c = np.zeros(D.shape[1])
    for _ in range(max_iter):
        p = expit(offset + D @ c)
        H = (D * (p * (1 - p))[:, None]).T @ D + np.diag(penalty)
        step = np.clip(np.linalg.solve(H, D.T @ (y - p) - penalty * c), -1, 1)
        c = c + step
        if np.abs(step).max() < 1e-7:
            break
    return c


def correct_level(z, y, sd_level=SD_LEVEL, sd_slope=SD_SLOPE):
    """The simple rival: correct level and spread of one score. Returns logit -> logit."""
    z, centre = np.asarray(z, float), float(np.mean(z))
    design = lambda q: np.column_stack([np.ones(len(q)), q - centre])  # noqa: E731
    c = _mode(z, design(z), np.asarray(y, float), [sd_level, sd_slope])
    return lambda q: q + design(q) @ c


def fit_old_report(logits: dict, y, sd_trust=SD_TRUST):
    """``logits``: method -> logit for the tested people, ``y``: their outcomes.

    Returns a function (the same kind of dict for new people) -> logit.
    """
    start = np.asarray(logits[START], float)
    centre = start.mean()
    gaps = {k: float(np.mean(logits[k] - start)) for k in TOWARDS}

    def design(d):
        columns = [np.ones(len(d[START])), d[START] - centre]
        columns += [d[k] - d[START] - gaps[k] for k in TOWARDS]
        return np.column_stack(columns)

    sd = [SD_LEVEL, SD_SLOPE] + [sd_trust] * len(TOWARDS)
    c = _mode(start, design(logits), np.asarray(y, float), sd)
    return lambda d: d[START] + design(d) @ c
