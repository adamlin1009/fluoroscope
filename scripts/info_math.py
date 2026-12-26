"""Exact local audit weights, tied evaluation ballots and shared actions."""

import math
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from mono_rules import GROUPS, patterns

DOC = Path("docs/research/local-information")
BUDGET = 25
OBS = [(n, w) for n in range(BUDGET + 1) for w in range(n + 1)]
N, W = np.asarray(OBS).T
POSITIVE = 2 * W > N
POWER = 1 << np.arange(5)
LOW = np.array([sum(1 << k for k in g) for g in GROUPS])
BITS = (np.arange(32)[:, None] & POWER) > 0
IS_MAJORITY = BITS.sum(axis=1) >= 3
ONES = np.array([len(g) == 1 for g in GROUPS])


def same(x, y, tol=1e-9):
    if not np.allclose(x, y, rtol=0, atol=tol):
        raise ArithmeticError("Inconsistent information estimates")


def teams(names, priority):
    """Lexicographic by model ID, then arrange seats within each team by prior."""
    if names != sorted(set(names)) or sorted(priority) != names:
        raise ValueError("Incompatible model sets")
    return np.array(
        [
            sorted(t, key=lambda i: priority.index(names[i]))
            for t in combinations(range(len(names)), 5)
            if len({names[i].split("/")[0] for i in t}) == 5
        ]
    )


def design(x, y, panels):
    """Pattern ID 0 for unanimity, otherwise 1..15. Signs favor the minority."""
    if (
        not np.isin(x, [0, 1]).all()
        or not np.isin(y, [0, 1]).all()
        or x.shape[:1] != y.shape
    ):
        raise ValueError("Pilot requires complete binary comparisons")
    votes = 2 * x[:, panels].astype(np.int16) - 1
    code, sign = patterns(votes)
    return code.T.copy(), (-sign * (2 * y[:, None] - 1)).T.copy()


def totals(code, sign):
    if sign.shape != code.shape or code.ndim != 2 or not np.isin(sign, [-1, 1]).all():
        raise ValueError("Bad split matrix")
    ix = code + 16 * np.arange(len(code))[:, None]
    size = np.bincount(ix.ravel(), minlength=16 * len(code)).reshape(-1, 16)[:, 1:]
    wins = np.bincount(ix[sign == 1], minlength=16 * len(code)).reshape(-1, 16)[:, 1:]
    return size, wins


@lru_cache(maxsize=4)
def combinations_table(maximum):
    return np.array(
        [[math.comb(i, k) for k in range(BUDGET + 1)] for i in range(maximum + 1)],
        dtype=float,
    )


def law(size, wins, maximum):
    """Cell mass per team and pattern. A cell records labels and favorable labels."""
    total = size.sum(axis=-1, keepdims=True)
    if (
        size.shape != wins.shape
        or size.ndim != 2
        or size.shape[1] != 15
        or (wins > size).any()
        or (wins < 0).any()
        or (total < BUDGET).any()
        or (total > maximum).any()
    ):
        raise ValueError("Incompatible sampling frame")
    coeff = combinations_table(maximum)
    p = coeff[wins[..., None], W] * coeff[(size - wins)[..., None], N - W]
    p *= coeff[(total - size)[..., None], BUDGET - N]
    p /= coeff[total, BUDGET][..., None]
    same(p.sum(axis=-1), 1)
    return p


@lru_cache(maxsize=1)
def lookup():
    """For each vector of {incorrect,tie,correct}, a law over 32 final ballots."""
    q = ((np.arange(243)[:, None] // (3 ** np.arange(5))) % 3) / 2
    p = np.where(BITS[None], q[:, None], 1 - q[:, None]).prod(axis=2)
    base = 100 * p[:, IS_MAJORITY].sum(axis=1)
    gain = 100 * (p[:, LOW] - p[:, 31 - LOW])
    same(p.sum(axis=1), 1)
    same(base[:, None] + gain @ BITS[LOW], q * 100)
    return p, base, gain


def outcomes(x, y, panels):
    """Return a ballot lookup index, majority score and fifteen effects per case."""
    if (
        y.shape != x.shape[:1]
        or not np.isin(x, [0, 0.5, 1]).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Expected votes and binary references")
    correct = (1 - abs(x - y[:, None]))[:, panels]
    index = (2 * correct).astype(int) @ (3 ** np.arange(5))
    _, base, gain = lookup()
    return index, base[index], gain[index]


def pooled(gain, q):
    """Sum signed effects at shared observation keys before maximizing."""
    if gain.shape[-2:] != q.shape[:2] or q.shape[1:] != (15, len(N)):
        raise ValueError("Incompatible local statistics")
    score = np.einsum("...tp,tpc->...pc", gain, q, optimize=False) / len(q)
    sizes = np.stack(
        (score[..., :5, :].sum(axis=-2), score[..., 5:, :].sum(axis=-2)), axis=-2
    )
    return score, sizes


def ceilings(gain, q):
    seats, sizes = pooled(gain, q)
    return {
        "counts": sizes.sum(axis=-2).clip(min=0).sum(axis=-1),
        "counts_size": sizes.clip(min=0).sum(axis=(-1, -2)),
        "counts_ranks": seats.clip(min=0).sum(axis=(-1, -2)),
        "team_pattern": gain.clip(min=0).sum(axis=-1).mean(axis=-1),
    }


def local_actions(q, by_rank, by_size):
    if by_rank.shape != q.shape[1:] or by_size.shape != (2, len(OBS)):
        raise ValueError("Bad historical lookup")
    return {
        "unrestricted": q @ POSITIVE,
        "transfer_counts": (q * by_size[(~ONES).astype(int)]).sum(axis=2),
        "transfer_rank": (q * by_rank).sum(axis=2),
    }
