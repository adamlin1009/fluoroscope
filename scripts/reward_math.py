"""Exact probabilities for a three-model vote compared with two baselines.

The safety calculations here use only votes, not which response is preferred.
Columns are ordered best to worst by the separate ranking task. Ties in
a model's scores contribute a fair coin shared between its two uses.
"""

from dataclasses import dataclass

import numpy as np
from vote_audit import Design


@dataclass(frozen=True)
class Decisions:
    pick: np.ndarray
    overturn_to_a: np.ndarray
    overturn_to_b: np.ndarray

    @property
    def majority(self):
        return self.pick + self.overturn_to_a - self.overturn_to_b

    @property
    def audit(self):
        return Design(
            self.pick[:, None],
            self.overturn_to_a - self.overturn_to_b,
            self.overturn_to_a + self.overturn_to_b,
        )


def selected_weights(m):
    if m < 3:
        raise ValueError("Need three distinct alternatives")
    remaining = np.arange(m - 1, -1, -1, dtype=float)
    return 3 * remaining * (remaining - 1) / (m * (m - 1) * (m - 2))


def _unanimous(x, selected):
    # Count pairs after a ranked winner, or pairs other than a random member.
    m = x.shape[1]

    def others(y):
        if selected:
            return y[:, ::-1].cumsum(axis=1)[:, ::-1] - y
        return y.sum(axis=1, keepdims=True) - y

    ordered = others(x) ** 2 - others(x * x)
    scale = 3 if selected else 1
    return scale * ordered / (m * (m - 1) * (m - 2))


def committee(votes):
    votes = np.asarray(votes, dtype=float)
    if (
        votes.ndim != 2
        or len(votes) == 0
        or votes.shape[1] < 3
        or not np.isin(votes, [0.0, 0.5, 1.0]).all()
    ):
        raise ValueError("Binary votes or fair ties required")
    m = votes.shape[1]
    results = {}
    for name, selected in (("random", False), ("selected", True)):
        p = votes @ selected_weights(m) if selected else votes.mean(axis=1)
        pos = ((1 - votes) * _unanimous(votes, selected)).sum(axis=1)
        neg = (votes * _unanimous(1 - votes, selected)).sum(axis=1)
        if ((pos < 0) | (neg < 0) | (pos > 1 - p + 1e-10) | (neg > p + 1e-10)).any():
            raise ArithmeticError("Impossible override rates")
        results[name] = Decisions(p, pos, neg)
    # For independent votes with probabilities x,y,z, P(majority A)
    # is xy + yz + xz - 2xyz. Average over all combinations directly.
    s, t, u = [(votes**k).sum(axis=1) for k in (1, 2, 3)]
    maj = 3 * (s * s - t) / (m * (m - 1)) - 2 * (s**3 - 3 * s * t + 2 * u) / (
        m * (m - 1) * (m - 2)
    )
    for d in results.values():
        if not np.allclose(d.majority, maj, rtol=0, atol=1e-10):
            raise ArithmeticError("Committee changed across baselines")
    return results


def order(votes, truth):
    # Require callers to sort paths lexicographically before ranking.
    if truth.shape != (len(votes),) or not np.isin(truth, [0, 1]).all():
        raise ValueError("Invalid ranking references")
    scores = (1 - abs(votes - truth[:, None])).mean(axis=0)
    return np.argsort(-scores, kind="stable"), scores
