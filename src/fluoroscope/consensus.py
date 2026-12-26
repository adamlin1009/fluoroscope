"""Agreement, automatic acceptance and order policies for binary panels.

The fit is specific to three judges. The threshold accounting works for
any odd panel. Fractions refer to expected decisions on a single case.
"""

from itertools import combinations

import numpy as np

from .order_assignment import SCHEMES, check_votes

EDGES = np.array(list(combinations(range(4), 2))).T
# Canonical 0 or 1, judge first, then the two display orders.
TABLES = ((np.arange(64)[:, None] >> np.arange(6)) & 1).reshape(64, 3, 2)


def thresholds(correct):
    """Per-ballot majority, coverage at successively stricter cutoffs and errors."""
    c = np.asarray(correct)
    if c.ndim != 2 or not len(c) or c.shape[1] < 3 or c.shape[1] % 2 != 1:
        raise ValueError("Expected a nonempty matrix with an odd number of judges >=3")
    if not np.isin(c, (0, 1)).all():
        raise ValueError("Correctness must be binary")
    n = c.shape[1]
    k = c.sum(axis=1)
    won = k > n // 2
    minimum = np.arange(n // 2 + 2, n + 1)
    accept = np.maximum(k, n - k)[:, None] >= minimum
    return won, accept, accept & ~won[:, None]


def by_schedule(votes):
    """Array [item, scheme, orientation, judge]. Keep ties and missing as given."""
    v = np.asarray(votes)
    if v.ndim != 3 or v.shape[1:] != (3, 2):
        raise ValueError("Expected three paired answers per record")
    orientations = SCHEMES[:, None, :] ^ np.arange(2)[None, :, None]
    return v[:, np.arange(3), orientations]


def codes(votes):
    """Represent each fully observed item by its six binary choices."""
    v = check_votes(votes)
    return v.reshape(-1, 6) @ (1 << np.arange(6))


def _slice(counts):
    """All vertices of the probability simplex cut at mean coverage, in batches.

    Use unnormalized integer weights. Zero rows are placeholders only.
    Each vertex is a unit vector or the intersection with a straddling edge.
    """
    counts = np.asarray(counts)
    if counts.ndim != 2 or counts.shape[1] != 4 or counts.dtype.kind not in "iu":
        raise ValueError("Expected a batch of four integer coverage counts")
    if (counts < 0).any() or (counts > 10**8).any():
        raise ValueError("Coverage count out of range")
    counts = counts.astype(np.int64)
    d = 4 * counts - counts.sum(axis=1, keepdims=True)
    v = np.zeros((len(d), 10, 4), dtype=np.int64)
    a = np.arange(4)
    v[:, a, a] = d == 0
    i, j = EDGES
    crossing = d[:, i] * d[:, j] < 0
    e = np.arange(4, 10)
    v[:, e, i] = crossing * abs(d[:, j])
    v[:, e, j] = crossing * abs(d[:, i])
    return v


def matched_vertices(counts):
    """Order weights at the independent policy's unanimity on these cases."""
    v = _slice(np.asarray(counts)[None, :])[0]
    keep = v.sum(1) > 0
    return v[keep] / v[keep].sum(axis=1, keepdims=True)


def matched_extremes(coverage, wins, wrong):
    """Average tied vertices maximizing wins and minimizing unanimous errors.

    Counts include both orientations. Inputs have one row per audit.
    With equal coverage the second objective is equivalent to minimizing wins.
    Evaluate both independently to expose implementation or data errors.
    """
    v = _slice(coverage)
    norm = v.sum(2)
    valid = norm > 0
    den = norm.clip(min=1)

    def solve(goal):
        if goal.shape != den.shape[:1] + (4,) or not np.isfinite(goal).all():
            raise ValueError("Inconsistent objective shape or values")
        scores = (v @ goal[:, :, None])[:, :, 0] / den
        scores[~valid] = -np.inf
        hits = scores >= scores.max(1, keepdims=True) - 1e-12
        return np.einsum("nva,nv->na", v, hits / den) / hits.sum(1, keepdims=True)

    return solve(np.asarray(wins, float)), solve(-np.asarray(wrong, float))


def opportunity(votes):
    """Sharp maxima over all binary labels under matched unanimity.

    For two mixtures with candidate-1 probabilities p and q, the largest
    signed accuracy gap over labels is mean(abs(p-q)). A convex maximum
    on each simplex slice can be achieved at vertices. Compress by table.
    """
    c = np.bincount(codes(votes), minlength=64)
    x = by_schedule(TABLES).sum(-1)
    p = (x >= 2).mean(axis=2)
    u = c @ ((x == 0) | (x == 3)).sum(axis=2)
    mix = matched_vertices(u)
    q = p @ mix.T
    uniform = p.mean(axis=1, keepdims=True)
    gain = (c @ abs(q - uniform)).max() / c.sum()
    diff = abs(q[:, :, None] - q[:, None, :])
    width = np.einsum("t,tij->ij", c, diff).max() / c.sum()
    return {
        "complete": int(c.sum()),
        "active": int(c[np.ptp(p, axis=1) != 0].sum()),
        "coverage": float(u.sum() / (8 * c.sum())),
        "max_gain": float(gain),
        "max_range": float(width),
        "max_wrong_range": float(width / 2),
    }


def events(votes, reference):
    """Two-orientation *counts* for each action, including three single members.

    Final axis counts answered, majority correct, automatic, automatic wrong.
    An unparseable vote or tie in a queried slot suspends the whole panel.
    Single judges accept their own decisive answers automatically.
    """
    x = np.asarray(votes)
    y = np.asarray(reference)
    if y.shape != (len(x),) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected one decisive reference per comparison")
    if not np.isin(x, (-1, 0, 1, 2)).all():
        raise ValueError("Unknown response type")
    b = by_schedule(x)
    valid = ((b == 0) | (b == 1)).all(axis=-1)
    k = (b == y[:, None, None, None]).sum(-1)
    auto = valid & ((k == 0) | (k == 3))
    panel = np.stack((valid, valid & (k >= 2), auto, auto & (k == 0)), axis=-1).sum(
        axis=2
    )
    v = (x == 0) | (x == 1)
    good = x == y[:, None, None]
    solo = np.stack((v, good, v, v & ~good), axis=-1).sum(axis=2)
    return np.concatenate((panel, solo), axis=1)


def fit_many(audit_counts):
    """Fit majority, low error and best single to each audit independently.

    Input is the sum of events on the usable, fully observed pilot examples
    for each draw. Tied human labels cost an audit but add no counts.
    """
    a = np.asarray(audit_counts)
    if a.ndim != 3 or a.shape[1:] != (7, 4) or a.dtype.kind not in "iu":
        raise ValueError("Expected integer counts per audit, policy and endpoint")
    if not np.all(a[:, :, 0] == a[:, :1, 0]):
        raise ValueError("Fit requires fully observed decisive ballots")
    hi, lo = matched_extremes(a[:, :4, 2], a[:, :4, 1], a[:, :4, 3])
    scores = a[:, 4:, 1]
    hits = scores == scores.max(1, keepdims=True)
    single = hits / hits.sum(1, keepdims=True)
    policies = np.zeros((len(a), 3, 7))
    policies[:, 0, :4] = hi
    policies[:, 1, :4] = lo
    policies[:, 2, 4:] = single
    return policies


def global_weights(votes):
    """Hold all six of an item's responses out of the deployment rule."""
    from .order_assignment import assign

    return np.pad(
        np.array([[1, 0, 0, 0], [0.25] * 4, [0, 1 / 3, 1 / 3, 1 / 3], assign(votes)]),
        ((0, 0), (0, 3)),
    )
