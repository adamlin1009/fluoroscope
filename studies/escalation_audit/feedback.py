"""The service estimator. No access to datasets, held-out rows or full panels."""

from dataclasses import dataclass

import numpy as np


def release(votes):
    """-1 is escalation. All requested roles must issue the same valid answer."""
    v = np.asarray(votes)
    if v.ndim != 2 or v.shape[1] < 1 or v.dtype.kind not in "iu" or np.any(v < -1):
        raise ValueError("expected a matrix of categorical votes or -1")
    return np.where(np.all(v == v[:, :1], axis=1), v[:, 0], -1)


@dataclass(frozen=True)
class Feedback:
    roles: tuple[int, ...]
    votes: np.ndarray
    label: np.ndarray

    def __post_init__(self):
        if len(self.roles) != self.votes.shape[-1] or len(set(self.roles)) != len(
            self.roles
        ):
            raise ValueError("role mismatch")
        h = release(self.votes) < 0
        if self.label.shape != h.shape or self.label.dtype.kind not in "iu":
            raise ValueError("label format")
        if np.any(self.label[~h] != -1) or np.any(self.label[h] < 0):
            raise ValueError("automatic reference leak or missing escalation")

    @property
    def handoff(self):
        return self.label >= 0

    def caught(self):
        return (
            (self.votes >= 0)
            & (self.votes != self.label[:, None])
            & self.handoff[:, None]
        )


def link_term(s, weights):
    """Old, new, or a single link's contribution. Each is averaged on its own arm."""
    roles = s.roles
    w = np.asarray(weights)
    if w.shape != (3, 3) or not np.isclose(w.sum(), 1, rtol=0, atol=1e-10):
        raise ValueError("path weights")
    l = s.caught().astype(float)
    if roles == (0, 1, 2):
        return l @ w.sum(axis=1)
    if roles == (3, 4, 5):
        return -l @ w.sum(axis=0)
    if len(roles) == 2 and 0 <= roles[0] < 3 <= roles[1] < 6:
        return (l[:, 1] - l[:, 0]) * w[roles[0], roles[1] - 3]
    raise ValueError("invalid link design")


def shared_term(s, shared, old):
    if not shared:
        raise ValueError("shared voters required")
    z = s.caught()[:, [s.roles.index(a) for a in shared]].mean(axis=1)
    return z if old else -z


# Pair potential with 1 fixed column and 18 trainable coordinates.
# 5 per same-side block and 8 oriented cross entries. No dependence on label names.
DIM = 19
RAW = np.r_[1.0, np.zeros(DIM - 1)]
ROBUST = np.r_[1.0, np.zeros(10), np.ones(8)]


def _potential(a, b, y, block):
    out = np.zeros((len(y), DIM))
    va, vb = a >= 0, b >= 0
    xa, xb = a == y, b == y
    both = va & vb
    diff = both & (a != b)
    out[:, 0] = both & (a == b) & ~xa
    if block == 2:
        cells = [
            diff & xa,
            diff & xb,
            diff & ~xa & ~xb,
            ~va & vb & xb,
            ~va & vb & ~xb,
            ~vb & va & xa,
            ~vb & va & ~xa,
            ~va & ~vb,
        ]
    else:
        cells = [
            diff & (xa | xb),
            diff & ~xa & ~xb,
            (va ^ vb) & ((va & xa) | (vb & xb)),
            (va ^ vb) & ~((va & xa) | (vb & xb)),
            ~va & ~vb,
        ]
    start = 1 + 5 * block
    out[:, start : start + len(cells)] = np.column_stack(cells)
    return out


def pair_features(s, *, directed=False):
    """O, N, M, R signed contributions. Mixed order = two same-side roles first.

    The first cross edge only is for the matched cyclic design. Uniformly
    averaging both is for complete mixing. The returned zeros do not label
    automatic answers as correct. They implement a cancellation.
    """
    if len(s.roles) != 3 or min(s.roles) < 0 or max(s.roles) > 5:
        raise ValueError("the design takes triples from six roles")
    i, j, k = s.roles
    if (i // 3) != (j // 3):
        raise ValueError("same group first")
    side = i // 3
    idx = s.handoff
    a, b, c = s.votes[idx].T
    y = s.label[idx]
    f = _potential(a, b, y, side)
    answer = np.zeros((len(idx), DIM))
    if k // 3 == side:
        v = (f + _potential(a, c, y, side) + _potential(b, c, y, side)) / 3
    else:

        def cross(x):
            return _potential(c, x, y, 2) if side else _potential(x, c, y, 2)

        v = (cross(a) if directed else (cross(a) + cross(b)) / 2) - f
    answer[idx] = v if not side else -v
    return answer


OLD = (0, 1, 2)
NEW = (3, 4, 5)
MIX = tuple((i, (i + 1) % 3, j + 3) for i in range(3) for j in range(3))
REV = tuple((i + 3, 3 + (i + 1) % 3, j) for i in range(3) for j in range(3))
EIGHT = (OLD, NEW, *MIX[::4], *REV[::4])
TWENTY = (OLD, NEW, *MIX, *REV)
LINKS = tuple((i, j) for i in OLD for j in NEW)


def bit(s, *, sparse=False):
    """Exact one-source statistic in {-1,1} or {-1,0,1} for iid uniform EIGHT."""
    if s.roles not in EIGHT:
        raise ValueError("not a cyclic arm")
    v = pair_features(s, directed=True) @ (RAW if sparse else ROBUST)
    if s.roles in (OLD, NEW):
        v = 3 * v
    if not sparse:
        v = 2 * v - (1 if s.roles[0] < 3 else -1)
    if not np.isin(v, [-1, 0, 1] if sparse else [-1, 1]).all():
        raise ArithmeticError("unexpected score support")
    return v.astype(np.int8)


# Exact log scores zero on automatic releases. The companion mixed block
# runs backwards so the second cross-pair cancels as well as the first.
LEAN = (OLD, NEW, *MIX[::4], *((i + 3, 3 + (i - 1) % 3, i) for i in range(3)))
LEAN_P = np.r_[1 / 6, 1 / 6, np.repeat(1 / 9, 6)]
LEAN_POTENTIAL = np.r_[1.0, np.zeros(10), np.full(8, 1 / 3)]


def lean_score(s):
    """Conditional mean of a sign in {−1,0,+1}; stochastic rounding at test time."""
    if s.roles not in LEAN:
        raise ValueError("not a double-matched triple")
    v = pair_features(s) @ LEAN_POTENTIAL
    unit = (3 if s.roles in (OLD, NEW) else 1.5) * v
    if (
        not np.allclose(4 * unit, np.rint(4 * unit))
        or np.max(abs(unit), initial=0) > 1 + 1e-12
    ):
        raise ArithmeticError("expected a bounded quarter-grid score")
    return np.rint(4 * unit) / 4


def signed_gate(s, u):
    p = lean_score(s)
    if u.shape != p.shape or not np.all((u >= 0) & (u < 1)):
        raise ValueError("independent uniform for each item required")
    return np.where(u < np.abs(p), np.sign(p), 0).astype(np.int8)
