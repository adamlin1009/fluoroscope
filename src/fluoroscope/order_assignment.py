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


def best_member_bound(panel, members):
    """Sharp paired-label upper limits against all individual members at once.

    panel[g, t] and members[g, t, j] are probabilities of selecting the same
    candidate on the two complementary queries t. The denominator 48 covers
    the four possible uniform tie sizes, both coin orientations and targets.
    Returns both the continuous relaxation and an exact +/- label witness.
    """
    from scipy.optimize import Bounds, LinearConstraint, linprog, milp

    p, s = np.asarray(panel), np.asarray(members)
    if s.ndim != 3 or s.shape[:2] != p.shape or not s.shape[2]:
        raise ValueError("Expected one array of paired probabilities per member")
    coefficients = np.column_stack(
        [paired_bound(p, q)[0] for q in s.transpose(2, 0, 1)]
    )
    unit = 48
    lattice = np.rint(coefficients * unit).astype(np.int64)
    if not np.allclose(lattice / unit, coefficients, atol=1e-12, rtol=0):
        raise ValueError("Off the assignment probability grid")
    # Group identical coefficient rows. Only the count of positive signs matters.
    rows, indices, counts = np.unique(
        lattice, axis=0, return_inverse=True, return_counts=True
    )
    groups, k = rows.shape
    denom = len(p) * unit
    # Minimize sum_g count[g] * |rows[g] @ w| over constant mixtures.
    c = np.r_[np.zeros(k), counts]
    lp = linprog(
        c,
        A_ub=np.block([[rows, -np.eye(groups)], [-rows, -np.eye(groups)]]),
        b_ub=np.zeros(2 * groups),
        A_eq=np.r_[np.ones(k), np.zeros(groups)][None],
        b_eq=[1],
        method="highs",
    )
    if not lp.success:
        raise ArithmeticError(lp.message)
    mixture = lp.x[:k].clip(0)
    mixture /= mixture.sum()
    cap = np.abs(coefficients @ mixture).mean()
    if not np.isclose(cap, lp.fun / denom, atol=1e-10, rtol=0):
        raise ArithmeticError("Mixture objective mismatch")
    # For every member j, t <= sum_g (2 u_g - count_g)*rows[g, j].
    opt = milp(
        c=np.r_[np.zeros(groups), -1],
        integrality=np.ones(groups + 1),
        bounds=Bounds(np.r_[np.zeros(groups), -denom], np.r_[counts, denom]),
        constraints=LinearConstraint(
            np.c_[-2 * rows.T, np.ones(k)], -np.inf, -rows.T @ counts
        ),
        options={"mip_rel_gap": 0.0},
    )
    if not opt.success or opt.mip_gap > 1e-8:
        raise ArithmeticError(opt.message)
    nplus = np.rint(opt.x[:-1]).astype(int)
    witness = np.full(len(p), -1, dtype=np.int8)
    for i, m in enumerate(nplus):
        witness[np.flatnonzero(indices == i)[:m]] = 1
    value = int((lattice.T @ witness).min())
    if abs(value + opt.fun) > 1e-6 or value / denom > cap + 1e-10:
        raise ArithmeticError("Discrete optimum mismatch")
    return {
        "exact": value / denom,
        "relaxed": float(cap),
        "nearest": float(np.abs(coefficients).mean(axis=0).min()),
        "mixture": mixture,
        "witness": witness,
    }
