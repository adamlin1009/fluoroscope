"""Costs and excess risks of mixing. These log scores have no access to a Bank."""

from collections import Counter
from itertools import combinations

import numpy as np

from .completion import is_release
from .feedback import NEW, OLD


def parts(arm, live, key, ask):
    """Return signed difference and two q components if relevant. No key on release.

    Each request returns one previously unobserved vote. Supplier must be
    isolated from the adjudication. Intended for uniformly balanced triples.
    """
    if (
        len(arm) != 3
        or len(set(arm)) != 3
        or not set(arm) <= set(range(6))
        or len(live) != 3
    ):
        raise ValueError("three live votes required")
    if is_release(live):
        if key != -1:
            raise ValueError("unmasked label")
        return 0, 0.0, 0.0
    if key < 0:
        raise ValueError("missing reference")
    seen = dict(zip(arm, live, strict=True))

    def wrong(panel):
        guess = None
        for k in sorted(panel, key=lambda j: (j not in seen, j)):
            if k not in seen:
                seen[k] = ask(k)
            val = seen[k]
            if val < 0 or val == key or (guess is not None and val != guess):
                return 0
            guess = val
        return 1

    d = wrong(NEW) - wrong(OLD)
    if not d:
        return 0, 0.0, 0.0
    # On nonzeros a full endpoint releases wrong. If the other also releases,
    # the answers differ. Otherwise k votes agree with the wrong consensus.
    wrong_arm, other = (NEW, OLD) if d > 0 else (OLD, NEW)
    for j in other:
        if j not in seen:
            seen[j] = ask(j)
    values = [seen[j] for j in other]
    if is_release(values):
        return d, 0.0, 1.0
    k = values.count(seen[wrong_arm[0]])
    return d, 0.5, 1 - k * (k + 1) / 12


def weighted(parts, m):
    """Zero if D is zero, else D / P(H | votes) for the balanced live assignment."""
    if not 0 < m <= 1:
        raise ValueError("positive mixed traffic required")
    d, e, w = parts
    den = (1 - m) * np.asarray(e) + m * np.asarray(w)
    if np.any((np.asarray(d) != 0) & (den <= 0)):
        raise ValueError("unobserved signed contrast")
    return np.divide(d, den, where=den > 0, out=np.zeros_like(den, dtype=float))


def excess_signal(log, m):
    """Handoff-only score of the live policy's excess over a fair endpoint coin."""
    if not 0 < m < 1:
        raise ValueError("both endpoints and mixed triples must have support")
    z = log.caught().astype(float)
    if set(log.roles) in (set(NEW), set(OLD)):
        return m / (1 - m) * z.mean(axis=1)
    a = np.array([i < 3 for i in log.roles])
    if len(a) != 3 or a.sum() not in (1, 2):
        raise ValueError("mixed triple required")
    return -0.5 * (z[:, a].mean(axis=1) + z[:, ~a].mean(axis=1))


def row_mixing(votes, truth):
    """Closed-form independent recount of the uniform mixed triple error."""
    o, n = (
        Counter(x for x in xs if x >= 0 and x != truth) for xs in (votes[:3], votes[3:])
    )
    return sum(o[x] * n[x] * (o[x] + n[x] - 2) for x in o) / 36


def rate(arm, votes, truth):
    v = [votes[i] for i in arm]
    return int(is_release(v) and v[0] != truth)


def verify_risk(rows):
    """All unlabeled equality classes at truth 0. Distinct wrong tokens do not merge."""
    triples = tuple(a for a in combinations(range(6), 3) if a not in (OLD, NEW))
    ceiling = [-18] * 3
    for v in rows:
        raw = sum(rate(a, v, 0) for a in triples)
        if abs(row_mixing(v, 0) * 18 - raw) > 1e-10:
            raise ArithmeticError("pair count")
        cost = raw - 9 * (rate(OLD, v, 0) + rate(NEW, v, 0))
        h = sum(not is_release([v[j] for j in a]) for a in (OLD, NEW))
        ceiling[h] = max(ceiling[h], cost)
        if cost > 4 * (h == 2):
            raise ArithmeticError("excess bound")
    return ceiling


def pair_excess(log, m):
    """Use the error of a matched within-side pair in place of an individual."""
    if not 0 < m < 1:
        raise ValueError("positive support for both types required")
    caught = log.caught()

    def same(i, j):
        return caught[:, i] & (log.votes[:, i] == log.votes[:, j])

    if set(log.roles) in (set(OLD), set(NEW)):
        return (
            m
            / (1 - m)
            * np.mean([same(i, j) for i, j in combinations(range(3), 2)], axis=0)
        )
    i, j = next(
        (i, j)
        for i, j in combinations(range(3), 2)
        if log.roles[i] // 3 == log.roles[j] // 3
    )
    return -same(i, j).astype(float)


def complete_excess(observed, labels, m):
    """Full-information weighting on an assigned handoff, regardless of D."""
    from .completion import arm_list
    from .feedback import release

    if not (len(labels) == len(observed) and np.all(labels >= 0)):
        raise ValueError("handoff key missing")
    arms, p = arm_list(m)
    r = np.stack([release(observed[:, a]) for a in arms])
    q = p @ (r < 0)
    if np.any(q <= 0):
        raise ValueError("impossible handoff")
    end = np.stack([release(observed[:, a]) for a in (OLD, NEW)])
    return (
        p @ ((r >= 0) & (r != labels)) - np.mean((end >= 0) & (end != labels), axis=0)
    ) / q
