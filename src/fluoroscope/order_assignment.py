"""Majority voting under joint randomization of the two candidate orders.

Rows are distinct queries, never the two renderings of one query. An entry
v[i,j,o] is judge j's *candidate identity* (0 or 1) when slot A contains
identity o. No correct answer or score is needed to learn the schedule.
"""

from itertools import product

import numpy as np

# Each row denotes a fixed vector of reversals XOR one common fair coin.
SCHEMES = np.array([(0, *pair) for pair in product(range(2), repeat=2)], dtype=np.int8)
NAMES = tuple("".join(map(str, s)) for s in SCHEMES)


def check_votes(votes):
    v = np.asarray(votes)
    if (
        v.ndim != 3
        or v.shape[1:] != (3, 2)
        or not len(v)
        or not np.isin(v, [0, 1]).all()
    ):
        raise ValueError("Expected nonempty binary candidate identities [case, 3, 2]")
    return v.astype(np.int8, copy=False)


def ballots(votes):
    """Resolved answers for all four assignments and both global orientations."""
    v = check_votes(votes)
    orders = SCHEMES[:, None, :] ^ np.arange(2)[None, :, None]
    return v[:, np.arange(3), orders]


def majority(votes):
    """Probability of selecting candidate 1, shape [item, scheme]."""
    return (ballots(votes).sum(axis=-1) >= 2).mean(axis=-1)


def switch_cells(votes):
    """Return informative items, stable judge, stable answer and opposition.

    Ignore the last three outputs outside informative items. Opposition is
    evaluated in one orientation since the switchers always reverse together.
    """
    v = check_votes(votes)
    fixed = v[:, :, 0] == v[:, :, 1]
    active = fixed.sum(axis=1) == 1
    stable = fixed.argmax(axis=1)
    answer = v[np.arange(len(v)), stable, 0]
    switches = (~fixed)[:, None, :]
    ones = ((v[:, None, :, 0] ^ SCHEMES[None, :, :]) * switches).sum(axis=2)
    return active, stable, answer, active[:, None] & (ones == 1)


def maximizers(scores):
    """A uniform mixture over every maximizer, selected before the next query."""
    a = np.asarray(scores)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a finite nonempty score vector")
    winners = a == a.max()
    return winners / winners.sum()


def assign(votes):
    """Maximize how often two switchers cancel on the unlabeled calibration set."""
    _, _, _, oppose = switch_cells(votes)
    return maximizers(oppose.sum(axis=0))


def probability_correct(probability_one, target):
    p = np.asarray(probability_one)
    y = np.asarray(target)
    if (
        p.ndim not in (1, 2)
        or y.shape != (len(p),)
        or not np.isin(y, [0, 1]).all()
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Invalid prediction or target")
    return np.where(y.reshape((-1,) + (1,) * (p.ndim - 1)), p, 1 - p)


def decomposition(votes, target):
    """Per-item accuracy change against independent orders, one column per scheme."""
    active, _, answer, oppose = switch_cells(votes)
    z = 2 * probability_correct(answer, target) - 1
    return 0.25 * (active * z)[:, None] * (2 * oppose.astype(int) - 1)


def paired_bound(p, q):
    """Mean signed coefficients and two sharp bounds on the absolute gap.

    Each row holds P(candidate 1) for two queries with opposite true answers.
    The coefficient is multiplied by +1 if candidate 1 is correct for the
    FIRST query and by -1 otherwise. Labels are absent, never inferred.
    """
    a, b = np.asarray(p), np.asarray(q)
    if (
        a.ndim != 2
        or a.shape != b.shape
        or a.shape[1] != 2
        or not len(a)
        or not ((a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)).all()
    ):
        raise ValueError("Expected paired probabilities [group, 2]")
    d = a.astype(float) - b.astype(float)
    coefficient = (d[:, 0] - d[:, 1]) / 2
    return coefficient, float(np.abs(coefficient).mean()), float(np.abs(d).mean())
