"""Fixed-horizon iid sign gates. Requires independent assignments, one item per unit."""

import numpy as np
from scipy.stats import beta, binom, norm

from .comparators import paired_data
from .feedback import EIGHT, LEAN, LEAN_P, bit, lean_score

SCALES = {"eight": 4 / 3, "sparse8": 8 / 3, "lean": 2.0, "paired": 1.0}


def activity(bank, method):
    # E|Z| for a Bernoulli sign, allowing independent stochastic rounding.
    if method == "paired":
        return abs(bank.change())
    if method == "eight":
        return np.ones(bank.n)
    if method == "sparse8":
        return np.mean([np.abs(bit(bank.emit(r), sparse=True)) for r in EIGHT], axis=0)
    if method == "lean":
        return LEAN_P @ np.array([np.abs(lean_score(bank.emit(r))) for r in LEAN])
    raise KeyError(method)


def cp(k, n, alpha):
    if not (0 <= k <= n and 0 < alpha < 1):
        raise ValueError("invalid count")
    lo = 0.0 if not k else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.isf(alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def sign_ci(signs, method):
    """Simultaneous 95% interval via the activity and conditional sign probabilities."""
    z = np.asarray(signs)
    if z.ndim != 1 or z.size == 0 or not np.isin(z, (-1, 0, 1)).all():
        raise ValueError("need signed observations")
    n = len(z)
    m = int(np.count_nonzero(z))
    k = int((z > 0).sum())
    if method == "eight" and m != n:
        raise ValueError("dense gate does not admit zeros")
    q = (1.0, 1.0) if method == "eight" else cp(m, n, 0.001)
    prop = cp(k, m, 0.05 if method == "eight" else 0.049)
    scale = SCALES[method]
    bounds = np.clip(scale * np.outer(q, 2 * np.array(prop) - 1), -1, 1)
    return (
        scale * z.mean(),
        max(-1.0, float(bounds.min())),
        min(1.0, float(bounds.max())),
    )


def cutoff(count, alpha):
    """Smallest observed # positive signs giving a strict positive CP bound."""
    count = np.asarray(count)
    k = np.maximum(
        1,
        np.minimum(
            count + 1,
            np.floor((count + norm.isf(alpha / 2) * np.sqrt(count)) / 2 + 0.5).astype(
                int
            ),
        ),
    )
    while True:
        up = binom.sf(k - 1, count, 0.5) >= alpha / 2
        down = binom.sf(k - 2, count, 0.5) < alpha / 2
        if not (up | down).any():
            return k
        k = k + up - down


def exact_operating(n, delta, q, method):
    """Integrate over random # active signs. Omitted tail probability < 3e−13."""
    scale = SCALES[method]
    if not (0 <= q <= 1 and abs(delta) <= scale * q + 1e-12 and n >= 1):
        raise ValueError("incompatible activity")
    if method == "eight" and q != 1:
        raise ValueError("fully active gate")
    if not q:
        return (0.0, 0.0, 1.0)
    m = np.arange(int(binom.ppf(1e-13, n, q)), int(binom.isf(1e-13, n, q)) + 1)
    w = binom.pmf(m, n, q)
    if abs(w.sum() - 1) > 1e-9:
        raise ArithmeticError("mass")
    k = cutoff(m, 0.05 if method == "eight" else 0.049)
    p = min(1.0, 0.5 + abs(delta) / (2 * scale * q))
    correct = float(w @ binom.sf(k - 1, m, p))
    wrong = float(w @ binom.cdf(m - k, m, p))
    if abs(delta) < 1e-14:
        wrong += correct
        correct = 0.0
    return correct, wrong, max(0.0, 1 - correct - wrong)


def paired_sign(bank, rows):
    """Permitted only in the flexible experiment, including labels on conflicts."""
    a, b, h = paired_data(bank)
    use = rows[h[rows] > 0]
    v = np.zeros(len(rows), np.int8)
    v[h[rows] > 0] = ((b[use] >= 0) & (b[use] != bank.truth[use])).astype(int) - (
        (a[use] >= 0) & (a[use] != bank.truth[use])
    )
    return v
