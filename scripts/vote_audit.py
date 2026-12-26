"""Bounds and label acquisition for random three-way review, without item labels.

Each row is one case and each column is one model. A random adviser receives
two distinct peers uniformly from the remaining columns. Accuracies and
tolerances, if supplied, are fractions, as are all returned quantities.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

TOL = 1e-8


@dataclass(frozen=True)
class Design:
    votes: np.ndarray
    change: np.ndarray
    override: np.ndarray

    @property
    def mass(self):
        return abs(self.change).mean()

    def weights(self, rule):
        """With-replacement draw probabilities. Zero mass means no label is needed."""
        amounts = {
            "uniform": np.ones(len(self.change)),
            "overrides": self.override,
            "net": abs(self.change),
        }[rule]
        if not amounts.sum():
            return np.zeros_like(amounts)
        return amounts / amounts.sum()


def design(votes):
    v = np.asarray(votes)
    if v.ndim != 2 or len(v) == 0 or v.shape[1] < 3 or not np.isin(v, [0, 1]).all():
        raise ValueError("Expected complete binary votes for at least three models")
    v = v.astype(float)
    m = v.shape[1]
    k = v.sum(axis=1)
    # Ordered triples. The adviser can be the lone NO or the lone YES.
    d = k * (m - k) / (m * (m - 1))
    delta = d * (2 * k - m) / (m - 2)
    return Design(v, delta, d)


def accuracy_range(a, mean_accuracy):
    """Sharp effect bounds subject only to exact mean adviser accuracy."""
    r = a.votes.mean(axis=1)
    weights = abs(2 * r - 1)
    total = (weights.sum() + len(r) * (2 * mean_accuracy - 1)) / 2
    if not -TOL <= total <= weights.sum() + TOL:
        raise ValueError("Mean accuracy impossible for these votes")
    # A unit of agreement with the plurality contributes w to the constraint
    # and |delta| to the gain. Allocate it at the smallest/largest ratios first.
    ratio = np.divide(
        abs(a.change), weights, out=np.zeros_like(weights), where=weights > 0
    )
    order = np.argsort(ratio)

    def fill(indices):
        w = weights[indices]
        mass = np.clip(total - (w.cumsum() - w), 0, w)
        if abs(mass.sum() - total) > TOL:
            raise ArithmeticError("Mass mismatch")
        return (ratio[indices] @ (2 * mass - w)) / len(r)

    return fill(order), fill(order[::-1])


def constrained(a, accuracy, tolerance=0.0):
    """Min and max with a known mean (scalar) or per-model accuracies (vector).

    Let z_i in [-1,1] be the signed conditional expectation of the reference.
    For accuracy q and signed votes A, E[A z] is within 2*tolerance of 2q-1.
    Return two extrema. Each has an independently checked feasible assignment
    and a linear combination of model scores certifying the bound.
    """
    q = np.asarray(accuracy, dtype=float)
    if (
        q.shape not in ((), (a.votes.shape[1],))
        or not ((q >= 0) & (q <= 1)).all()
        or not 0 <= tolerance <= 1
    ):
        raise ValueError("Invalid aggregate accuracy information")
    matrix = (2 * a.votes - 1).T
    if q.ndim == 0:
        matrix = matrix.mean(axis=0, keepdims=True)
    center = np.atleast_1d(2 * q - 1)
    width = 2 * tolerance
    n = len(a.change)
    coeffs = np.vstack((matrix, -matrix))
    rhs = n * np.r_[center + width, -center + width]

    def extreme(direction):
        target = direction * a.change
        fit = linprog(
            -target,
            A_ub=coeffs,
            b_ub=rhs,
            bounds=(-1, 1),
            method="highs",
            options={
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
        if fit.status == 2:
            raise ValueError("Aggregate accuracy impossible for these votes")
        if not fit.success:
            raise ArithmeticError(fit.message)
        z = fit.x
        if max(abs(z)) > 1 + TOL or max(abs(matrix @ z / n - center)) > width + TOL:
            raise ArithmeticError("Infeasible accuracy witness")
        # Any signed lambda certifies an upper bound, by the triangle inequality:
        # <target,z> <= <lambda,center> + width ||lambda||_1 + E|target - A'lambda|.
        hi, lo = np.split(-fit.ineqlin.marginals, 2)
        lam = hi - lo
        limit = (
            lam @ center + width * abs(lam).sum() + abs(target - lam @ matrix).mean()
        )
        value = target @ z / n
        if not np.isclose(value, limit, atol=TOL, rtol=0):
            raise ArithmeticError("No matching upper certificate")
        return direction * value

    return extreme(-1), extreme(1)


def second_moments(a):
    """Second moments of unbiased estimators, before seeing a single label."""
    d = a.override.mean()
    pooled = np.divide(
        a.change**2, a.override, out=np.zeros_like(a.change), where=a.override > 0
    )
    return {
        "uniform": (a.change**2).mean(),
        "event": d**2,
        "overrides": d * pooled.mean(),
        "net": a.mass**2,
    }


def sample(a, budget, seed):
    """Draw indices before any labels are available. Retain repeats."""
    if not isinstance(budget, int) or budget <= 0:
        raise ValueError("Positive fixed budget required")
    if a.mass == 0:
        return np.empty(0, dtype=int)
    return np.random.default_rng(seed).choice(
        len(a.votes), size=budget, replace=True, p=a.weights("net")
    )


def score(a, indices, labels):
    """Fixed-size net audit. Pass only the labels of the sampled rows."""
    from scipy.stats import binomtest

    keys, y = np.asarray(indices), np.asarray(labels)
    if (
        keys.ndim != 1
        or y.shape != keys.shape
        or not np.isin(y, (0, 1)).all()
        or not np.issubdtype(keys.dtype, np.integer)
        or ((keys < 0) | (keys >= len(a.votes))).any()
        or (a.change[keys] == 0).any()
    ):
        raise ValueError("Expected sampled indices and corresponding binary labels")
    if a.mass == 0 and not len(keys):
        return 0.0, 0.0, 0.0
    if not len(keys):
        raise ValueError("Empty audit")
    _, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    if not (y[first[inv]] == y).all():
        raise ValueError("A repeated question has inconsistent labels")
    successes = int(((a.change[keys] > 0) == y).sum())
    interval = binomtest(successes, len(keys)).proportion_ci(0.95, method="exact")
    return tuple(a.mass * (2 * p - 1) for p in (successes / len(keys), *interval))
