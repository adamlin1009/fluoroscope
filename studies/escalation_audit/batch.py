"""Fixed-horizon e-values for grouped audits, conditional on a fixed input bank.

The rules in this file use only assignment, signed logs and allowed group sizes.
For each direction multiply factors across sources, average across stakes, and
compare to 40. The input can be a single log or a stack of possible logs.
"""

from functools import lru_cache

import numpy as np
from scipy.special import logsumexp

from .group_sign import BETS

STAKES = np.array((0.02, 0.04, 0.08, 0.16, 0.32))


def coin(plus, minus, size, lam):
    """One random sign or zero per row, with arbitrary revealing dependence."""
    r = np.asarray(size)
    if np.any((plus < 0) | (minus < 0) | (plus + minus > r)):
        raise ValueError("sign counts exceed allowed rows")
    r = np.maximum(r, 1)
    v = lam * r
    c = np.minimum(1, 2 * np.exp(-v))
    # A zero base to the zeroth power is the empty product.
    u = c * (2 * np.exp(v) / c - 1) ** (plus / r)
    w = c * (np.maximum(2 * np.exp(-v) / c - 1, 0)) ** (minus / r)
    return u * w / c, (u - c) + w


@lru_cache(maxsize=512)
def menu(r, pmax, nmax, lam):
    """Two possible source logs, one reveals all positive, one all negative."""
    if min(r, pmax, nmax) < 0 or max(pmax, nmax) > r:
        raise ValueError("bad caps")
    a, b = np.arange(pmax + 1), np.arange(nmax + 1)
    _, w = coin(0, b, r, lam)
    upper = 2 * np.exp(lam * (a[:, None] - b))
    upper[a[:, None] + b > r] = np.inf
    pos = (upper - w).min(axis=1)
    neg = (upper - pos[:, None]).min(axis=0)
    if min(pos.min(), neg.min()) < -1e-11:
        raise ArithmeticError("negative price")
    return np.maximum(pos, 0), np.maximum(neg, 0)


def direct(arm, plus, minus, size, pmax, nmax, lam, mode):
    """Paired: arm zero samples the source. Endpoint: zero reveals positives."""
    arm = np.broadcast_to(arm, plus.shape)
    if not np.isin(arm, (0, 1)).all():
        raise ValueError("expected a binary lottery")
    if mode == "paired":
        if ((arm == 1) & (plus + minus != 0)).any():
            raise ValueError("positive count on skipped group")
        c = np.minimum(1, 2 * np.exp(-lam * size))
        return np.where(
            arm == 0, np.maximum(0, 2 * np.exp(lam * (plus - minus)) - c), c
        )
    if mode != "endpoint" or np.any(np.where(arm == 0, minus, plus)):
        raise ValueError("incompatible one-sided observation")
    out = np.zeros_like(plus, dtype=float)
    cap = np.column_stack([size, pmax, nmax])
    for r, a, b in np.unique(cap, axis=0):
        choose = np.all(cap == (r, a, b), axis=1)
        p, n = menu(int(r), int(a), int(b), lam)
        out[:, choose] = np.where(
            arm[:, choose] == 0, p[plus[:, choose]], n[minus[:, choose]]
        )
    return out


def combine(logs):
    """Last two axes are direction, then stake. Resolve ties by abstaining."""
    yes = logsumexp(logs, axis=-1) >= np.log(40 * logs.shape[-1])
    return yes[..., 0].astype(int) - yes[..., 1].astype(int)


def factors(
    scores,
    size,
    bound,
    radius,
    *,
    mode=None,
    plus=None,
    minus=None,
    caps=None,
    arms=None,
):
    """Arrays are [log, source]. Size and directional caps must be preobservable.

    Scores are inverse-probability scaled and unnormalized group totals. The
    previous test uses the largest group, even if the shadow sees no changes.
    """
    if (
        bound <= 0
        or scores.ndim != 2
        or size.shape != scores.shape[1:]
        or radius.shape != size.shape
        or np.min(size) <= 0
    ):
        raise ValueError("incomplete source counts")
    if mode not in (None, "paired", "coin", "endpoint"):
        raise ValueError("unknown access rule")
    if caps is not None and (mode != "endpoint" or np.any(sum(caps) + radius > size)):
        raise ValueError("invalid fixed opportunities")
    if (radius < 0).any() or (np.abs(scores) + radius > bound * size + 1e-10).any():
        raise ValueError("violated score bound")
    use = size if caps is None else sum(caps)
    if mode and (
        not np.array_equal(scores, 2 * (plus - minus))
        or any(x.shape != scores.shape or x.dtype.kind != "i" for x in (plus, minus))
    ):
        raise ValueError("wrong sign scaling")
    out = {}
    for side in (1, -1):
        pair = (plus, minus) if side == 1 else (minus, plus)
        pos, neg = (size, size) if caps is None else caps[::side]
        for f, lam in zip(BETS, STAKES, strict=True):
            low = side * scores - radius
            t = np.minimum(lam, 0.99 / (bound * size))
            tmp = {
                "generic": 1 + f * low / (bound * size.max()),
                "affine": np.exp(-(lam - t) * size) * (1 + t * low),
            }
            if mode:
                g, s = coin(*pair, use, lam)
                penalty = np.exp(-lam * radius)
                tmp["geometric"] = g * penalty
                tmp["additive"] = s * penalty
                if mode in ("paired", "endpoint"):
                    idx = arms if side == 1 or mode == "paired" else 1 - arms
                    tmp["direct"] = (
                        direct(idx, *pair, use, pos, neg, lam, mode) * penalty
                    )
            for k, v in tmp.items():
                if not np.isfinite(v).all() or (v < 0).any():
                    raise ArithmeticError("invalid test factor")
                out.setdefault(k, []).append(v)
    # Each group has a factor for each method, direction and stake.
    with np.errstate(divide="ignore"):
        return list(out), np.log(np.asarray(list(out.values()))).reshape(
            len(out), 2, len(STAKES), *scores.shape
        ).transpose(4, 3, 0, 1, 2)


def decide(test, scores, size, bound, radius, **kw):
    """Single logged assignment only. Fix the test and opportunity rule first.

    scores, size and radius are per-source totals. For half-sign designs give
    mode, plus and minus counts. For paired/endpoint also pass the actual arms,
    with zero denoting sampled/old. Optional shadow caps are (new-only, old-only).
    """
    for k in ("plus", "minus", "arms"):
        if k in kw:
            kw[k] = np.asarray(kw[k])[None, :]
    if "caps" in kw:
        kw["caps"] = tuple(np.asarray(x) for x in kw["caps"])
    names, logs = factors(
        np.asarray(scores)[None, :], np.asarray(size), bound, np.asarray(radius), **kw
    )
    return int(combine(logs[:, 0, names.index(test)].sum(axis=0)))
