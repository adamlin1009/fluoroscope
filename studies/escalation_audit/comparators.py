"""Separate access regimes. Each scored log includes exactly the labels it purchases."""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from .design import COST_REVIEW, COST_VOTE
from .feedback import NEW, OLD


# Common action codes: 0 no change, 1 only old releases, 2 only new,
# 3 different releases. Both issued may be wrong on multiclass problems.
def category(old, new):
    return np.select(
        [
            (old >= 0) & (new < 0),
            (old < 0) & (new >= 0),
            (old >= 0) & (new >= 0) & (old != new),
        ],
        [1, 2, 3],
        default=0,
    ).astype(int)


@dataclass(frozen=True)
class Paired:
    old: np.ndarray
    new: np.ndarray
    label: np.ndarray
    purchased: np.ndarray

    def __post_init__(self):
        if (
            any(
                a.shape != self.old.shape
                for a in (self.new, self.label, self.purchased)
            )
            or self.purchased.dtype != bool
        ):
            raise ValueError("invalid comparison")
        if np.any(self.label[self.purchased] < 0) or np.any(
            self.label[~self.purchased] != -1
        ):
            raise ValueError("paired label leak or missing purchase")

    @property
    def h(self):
        return category(self.old, self.new)

    def value(self):
        # Never convert an unobserved reference into a negative example.
        d = np.zeros(self.old.shape)
        m = self.purchased
        a, b, y = self.old[m], self.new[m], self.label[m]
        d[m] = ((b >= 0) & (b != y)).astype(float) - ((a >= 0) & (a != y))
        return d

    def active(self, probability, center):
        p = np.asarray(probability)[self.h]
        if (
            np.any(p[self.h > 0] <= 0)
            or np.any(p > 1)
            or np.any(self.purchased & (p == 0))
        ):
            raise ValueError("propensities")
        m = np.asarray(center)[self.h]
        if center[0] != 0:
            raise ValueError("identical actions have zero contrast")
        return m + self.purchased * (self.value() - m) / np.where(p == 0, 1, p)


def expose(y, eligible):
    mask = np.asarray(eligible, bool)
    label = np.full(len(mask), -1, dtype=int)
    label[mask] = y[mask]
    return label


def paired_data(bank, new=NEW):
    a, b = bank.actions(OLD), bank.actions(new)
    return a, b, category(a, b)


def active_fit(banks):
    if tuple(b.task for b in banks) != ("strategyqa", "mmlu") or any(
        b.roster != "development" for b in banks
    ):
        raise ValueError("development only")
    freq = []
    first = []
    second = []
    rc = []
    for bank in banks:
        a, b, h = paired_data(bank)
        d = bank.change()
        freq.append(np.bincount(h, minlength=4) / bank.n)
        first.append(np.bincount(h, d, minlength=4) / bank.n)
        second.append(np.bincount(h, d**2, minlength=4) / bank.n)
        rc.append(
            [
                bank.wrong(r).sum() / max(1, (bank.actions(r) >= 0).sum())
                for r in (OLD, NEW)
            ]
        )
    f = np.mean(freq, axis=0)
    center = np.mean(first, axis=0) / np.maximum(f, 1e-12)
    residual = np.clip(
        np.mean(second, axis=0) / np.maximum(f, 1e-12) - center**2, 0.0001, 1
    )
    residual[0] = 0

    def propensity(z):
        return np.r_[0.0, np.clip(z * np.sqrt(residual[1:]), 0.05, 1.0)]

    def cost(z):
        p = propensity(z)
        v = f @ (center**2 + residual / np.maximum(p, 0.01)) - (f @ center) ** 2
        return v * (6 * COST_VOTE + COST_REVIEW * (f @ p))

    fit = minimize_scalar(
        cost, method="bounded", bounds=(0.0, 1 / np.sqrt(min(residual[1:])))
    )
    if not fit.success:
        raise ArithmeticError("active fit")
    # Include a scarce-label alternative in case optimal full screening saturates.
    a, b = 0.0, 1 / min(np.sqrt(residual[1:]))
    for _ in range(60):
        m = (a + b) / 2
        if f @ propensity(m) < (1 - f[0]) / 2:
            a = m
        else:
            b = m
    return {
        "center": center.tolist(),
        "optimal": propensity(fit.x).tolist(),
        "scarce": propensity(b).tolist(),
        "release_risk": np.mean(rc, axis=0).tolist(),
    }


def active_quotas(probability):
    """Prestratify a single U for the source. Class-specific IPW remains exact."""
    p = np.asarray(probability)
    cut = np.unique(np.r_[0.0, p, 1.0])
    for a, b in itertools.pairwise(cut):
        yield (b - a), (a + b) / 2


def calls_until_disagree(v):
    """Sequential cost sensitivity, in role order, first invalid or disagreement."""
    if v.shape[1] != 3:
        raise ValueError("triple required")
    return 1 + (v[:, 0] >= 0).astype(int) + ((v[:, 0] >= 0) & (v[:, 0] == v[:, 1]))
