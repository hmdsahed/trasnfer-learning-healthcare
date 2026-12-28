"""Adapt foreign risk models to a country that has published only a survey report.

No individual record from the target country is used, with or without outcomes. The report
gives, for each one-way group (sex, age band, BMI class, education), the share of adults in
the group and the disease rate. The method has three parts.

1. ``synthetic_population``: people whose group shares follow the report and whose inputs are
   correlated as in a source country (Gaussian copula).
2. ``fit_correction``: start from a source model that uses only the inputs in the report and add
   a small smooth correction so that its mean risks on those people agree with the reported rates.
   Inputs the report does not describe keep the effect they have in the full source model.
3. ``report_only_risk``: average over source countries, then mix with ``tables_only``, a model
   made from the report without any foreign model. The mix is made on the logit scale.

The settings below were chosen with Korea, the US, India and Indian states as targets, before
any result on Bangladesh. The rule for that test is in ``docs/report_only_pass_rule.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.neighbors import NearestNeighbors

CORE = ["age", "sex", "bmi", "education"]
CENTRE, SCALE = np.array([42, 0.5, 24, 1.8]), np.array([14, 0.5, 4.5, 1.0])
SD_LEVEL, SD_SHAPE, SD_SLOPE = 5.0, 0.1, 0.01  # held-back correction of a source model
SD_TABLES = 1.0  # coefficients of the model made from the report alone
MODEL_ERROR = 0.05  # extra uncertainty of a printed rate, in sd of one person's outcome
TABLES_WEIGHT = 0.3
N_PEOPLE = 4000


@dataclass(frozen=True)
class Bands:
    """Where a report cuts age and BMI. ``age_max`` closes its last age band."""

    age: tuple = (25, 35, 45, 55, 65)
    bmi: tuple = (18.5, 25)
    age_max: float = 70


STANDARD = Bands()


def expit(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def report_groups(X: pd.DataFrame, bands: Bands = STANDARD) -> pd.DataFrame:
    """1/0 columns for the groups a survey report usually prints. Missing = in no group."""
    age = np.digitize(X["age"], bands.age)
    bmi = np.where(X["bmi"].notna(), np.digitize(X["bmi"], bands.bmi), -1)
    out = {"all": np.ones(len(X))}
    out.update({f"age{k}": age == k for k in range(len(bands.age) + 1)})
    out.update({f"sex{k}": X["sex"] == k for k in range(2)})
    out.update({f"education{k}": X["education"] == k for k in range(4)})
    out.update({f"bmi{k}": bmi == k for k in range(len(bands.bmi) + 1)})
    return pd.DataFrame(out, index=X.index).astype(float)


def make_report(X: pd.DataFrame, y, bands: Bands = STANDARD) -> pd.DataFrame:
    """What a published report would print: people, share and rate per group, to 0.1%."""
    g = report_groups(X, bands)
    n = g.sum()
    rate = g.mul(np.asarray(y, float), axis=0).sum() / n.where(n > 0)
    return pd.DataFrame({"n": n, "share": (n / len(X)).round(3), "rate": rate.round(3)})


def input_correlation(source: pd.DataFrame) -> np.ndarray:
    """Normal-score correlation of the core inputs in a source country."""
    d = source[CORE].dropna()
    return np.corrcoef(norm.ppf((d.rank() - 0.5) / len(d)).T)


def synthetic_population(report, correlation, n: int = N_PEOPLE, seed: int = 0,
                         bands: Bands = STANDARD) -> pd.DataFrame:
    """People implied by the report's shares; ages are spread evenly within a band."""
    rng = np.random.default_rng(seed)
    u = norm.cdf(rng.multivariate_normal(np.zeros(4), correlation, n))

    def shares(name, k):
        s = np.array([report["share"].get(f"{name}{i}", 0.0) for i in range(k)])
        return s / s.sum()

    def pick(cumulative, v):
        return np.clip(np.searchsorted(cumulative, v, "right") - 1, 0, len(cumulative) - 2)

    a = shares("age", len(bands.age) + 1)
    low, high = np.r_[18, bands.age], np.r_[bands.age, bands.age_max]
    cum = np.r_[0, a.cumsum()]
    k = pick(cum, u[:, 0])
    age = low[k] + (u[:, 0] - cum[k]) / np.maximum(a[k], 1e-9) * (high - low)[k]
    sex = (u[:, 1] > shares("sex", 2)[0]).astype(float)
    b = np.clip(shares("bmi", len(bands.bmi) + 1), 0.002, None)
    # Log-normal above 10 kg/m2 that has the reported shares; piecewise when there are 4+ classes.
    q = norm.ppf((b / b.sum()).cumsum()[:-1])
    edge = np.log(np.array(bands.bmi) - 10)
    slope = np.diff(edge) / np.diff(q)
    v = norm.ppf(np.clip(u[:, 2], 1e-4, 1 - 1e-4))
    piece = np.clip(np.searchsorted(q, v) - 1, 0, len(slope) - 1)
    bmi = np.clip(10 + np.exp(edge[piece] + slope[piece] * (v - q[piece])), 12, 60)
    education = pick(np.r_[0, shares("education", 4).cumsum()], u[:, 3]).astype(float)
    return pd.DataFrame({"age": np.floor(age), "sex": sex, "bmi": bmi, "education": education})


def _scaled(X):
    X = X[CORE].fillna(dict(zip(CORE, CENTRE)))
    return (X.to_numpy(float) - CENTRE) / SCALE


def _basis(X, curves):
    q = _scaled(X)
    columns = [np.ones(len(q)), *q.T] + ([q[:, 0] ** 2, q[:, 2] ** 2] if curves else [])
    return np.column_stack(columns)


def add_other_inputs(people, source, names, seed: int = 0) -> pd.DataFrame:
    """Copy inputs the report does not describe from similar people in the source country."""
    people = people.copy()
    if not names:
        return people
    donors = source.dropna(subset=CORE + names)
    near = NearestNeighbors(n_neighbors=10).fit(_scaled(donors)).kneighbors(
        _scaled(people), return_distance=False
    )
    column = np.random.default_rng(seed).integers(10, size=len(people))
    rows = near[np.arange(len(people)), column]
    for name in names:
        people[name] = donors[name].to_numpy(float)[rows]
    return people


def _posterior_mode(offset, B, groups, n, rate, prior_sd, model_error=0.0, max_iter=60):
    """Coefficients c so that group means of expit(offset + B c) agree with the reported rates."""
    size = groups.sum(0)
    use = (size > 20) & (n > 0)
    A, n, rate = groups[:, use] / size[use], n[use], rate[use]
    spread = np.clip(rate * (1 - rate), 0.005, None)
    variance = spread / n + model_error**2 * spread
    penalty = 1 / np.asarray(prior_sd, float) ** 2
    c = np.zeros(B.shape[1])

    def loss(c):
        return np.sum((rate - A.T @ expit(offset + B @ c)) ** 2 / variance) + penalty @ c**2

    current = loss(c)
    for _ in range(max_iter):
        p = expit(offset + B @ c)
        J = A.T @ (B * (p * (1 - p))[:, None])
        step = np.linalg.solve(
            J.T @ (J / variance[:, None]) + np.diag(penalty),
            J.T @ ((rate - A.T @ p) / variance) - penalty * c,
        )
        size_ = 1.0
        while size_ > 1e-4 and loss(c + size_ * step) > current:
            size_ /= 2
        if size_ <= 1e-4 or np.abs(step).max() < 1e-7:
            break
        c = c + size_ * step
        current = loss(c)
    return c


def fit_correction(score, people, report, bands: Bands = STANDARD):
    """Correct a source score (function X -> logit). Returns a function X -> corrected logit."""
    z = score(people)
    centre = z.mean()

    def design(X, z):
        return np.column_stack([_basis(X, True), z - centre])

    c = _posterior_mode(
        z, design(people, z), report_groups(people, bands)[report.index].to_numpy(),
        report["n"].to_numpy(float), report["rate"].to_numpy(float),
        [SD_LEVEL] + [SD_SHAPE] * 6 + [SD_SLOPE], MODEL_ERROR,
    )

    def corrected(X):
        z = score(X)
        return z + design(X, z) @ c

    return corrected


def tables_only(people, report, curves: bool = False, bands: Bands = STANDARD):
    """The rival: a logistic model made from the report, no foreign model. Returns X -> logit."""
    B = _basis(people, curves)
    c = _posterior_mode(
        np.zeros(len(B)), B, report_groups(people, bands)[report.index].to_numpy(),
        report["n"].to_numpy(float), report["rate"].to_numpy(float),
        [SD_LEVEL] + [SD_TABLES] * (B.shape[1] - 1), MODEL_ERROR,
    )
    return lambda X: _basis(X, curves) @ c


def overall_only(score, people, report):
    """The usual simple correction: shift the score to match the overall rate."""
    z = score(people)
    c = _posterior_mode(
        z, np.ones((len(z), 1)), np.ones((len(z), 1)),
        report.loc[["all"], "n"].to_numpy(float), report.loc[["all"], "rate"].to_numpy(float),
        [SD_LEVEL],
    )
    return lambda X: score(X) + c[0]


def report_only_risk(X_new, sources: dict, report, seed: int = 0,
                     bands: Bands = STANDARD) -> dict:
    """Risks for new people from every method.

    ``sources`` maps a country to (source data, full score, core score, names of other inputs),
    where a score is a function X -> logit. Results of several sources are averaged as logits.
    """
    per_source = []
    for i, (data, full, core, others) in enumerate(sources.values()):
        core_people = synthetic_population(
            report, input_correlation(data), seed=seed + i, bands=bands
        )
        people = add_other_inputs(core_people, data, others, seed + i)
        rest = full(X_new) - core(X_new) - np.mean(full(people) - core(people))
        straight, curved = (tables_only(people, report, c, bands)(X_new) for c in (False, True))
        foreign = fit_correction(core, people, report, bands)(X_new) + rest
        tables = (straight + curved) / 2
        per_source.append({
            "as_is": full(X_new),
            "overall_only": overall_only(full, people, report)(X_new),
            "tables_straight": straight,
            "tables_curved": curved,
            "tables_average": tables,
            "foreign_corrected": foreign,
            "report_only": (1 - TABLES_WEIGHT) * foreign + TABLES_WEIGHT * tables,
        })
    return {k: expit(np.mean([p[k] for p in per_source], axis=0)) for k in per_source[0]}
