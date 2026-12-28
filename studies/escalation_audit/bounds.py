"""Sharp population bounds from the two disjoint panels' routine feedback.

The contrast is new minus old wrong releases per arrival. See reviews/bounds.md
for the transport argument and the distinction from confidence intervals.
"""

import numpy as np


def _positive_sum(x):
    return np.maximum(x, 0).sum()


def _upper(u_old, h_old, u_new, h_new, prior):
    coverage = u_new.sum()
    a = u_old + h_old
    b = h_new + (coverage - u_new)
    if prior is None:
        floor = np.maximum(h_old, h_new)
        penalty = max(
            _positive_sum(a - b),
            _positive_sum(floor - a) + _positive_sum(floor - b),
        )
    else:
        penalty = _positive_sum(a - prior) + _positive_sum(prior - b)
    return coverage - penalty


def _bounds(u_old, h_old, u_new, h_new, prior=None):
    high = _upper(u_old, h_old, u_new, h_new, prior)
    low = -_upper(u_new, h_new, u_old, h_old, prior)
    return float(low), float(high)


def _vector(values):
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("expected a nonempty vector of finite nonnegative masses")
    return v


def sharp_bounds_from_masses(
    old_release, old_handoff, new_release, new_handoff, *, prior=None
) -> tuple[float, float]:
    """Bound the wrong-release contrast from exact arm-specific probabilities.

    Release vectors give P(release j | arm), handoff vectors P(review,Y=j | arm).
    Each arm's two vectors sum to one together. All use the same answer codes.
    An optional prior fixes P(Y=j) to an externally known probability vector.
    Call separately by stratum and average endpoints with population weights.
    """
    u0, h0, u1, h1 = map(_vector, (old_release, old_handoff, new_release, new_handoff))
    if not (u0.shape == h0.shape == u1.shape == h1.shape):
        raise ValueError("all mass vectors must use the same answer classes")
    tol = 1e-12
    for u, h in ((u0, h0), (u1, h1)):
        if abs(u.sum() + h.sum() - 1) > tol:
            raise ValueError("each arm's release and handoff masses must sum to one")
    floor = np.maximum(h0, h1)
    if floor.sum() > 1 + tol:
        raise ValueError("handoffs are incompatible with a common truth distribution")
    if prior is not None:
        prior = _vector(prior)
        if prior.shape != floor.shape or abs(prior.sum() - 1) > tol:
            raise ValueError("prior must give a probability for every answer class")
        if _positive_sum(floor - prior) > tol:
            raise ValueError("handoffs are incompatible with the supplied prior")
    low, high = _bounds(u0, h0, u1, h1, prior)
    # Roundoff at a point-identified law can otherwise reverse the endpoints
    # or exclude zero by a fraction of a machine epsilon.
    if low > high:
        if low - high > 10 * tol:
            raise ArithmeticError("inconsistent endpoint order")
        low = high = (low + high) / 2
    return (0.0 if abs(low) < tol else low, 0.0 if abs(high) < tol else high)


def _feedback(votes, y, classes):
    if votes.shape != (len(y), 3) or votes.dtype.kind not in "iu":
        raise ValueError("votes must be n by 3 integer arrays")
    if (votes < -1).any() or (classes is not None and (votes >= classes).any()):
        raise ValueError("votes must be valid class codes or -1 for invalid")
    release = (votes[:, 0] >= 0) & (votes == votes[:, :1]).all(axis=1)
    labels = y[~release]
    if (labels < 0).any() or (classes is not None and (labels >= classes).any()):
        raise ValueError("reviewed items require valid truth codes")
    # Mixed unsigned/signed input could otherwise promote large IDs to float.
    return votes[release, 0].astype(np.uint64), labels.astype(np.uint64)


def sharp_bounds(
    old_votes, new_votes, y, classes=None, *, prior=None
) -> tuple[float, float]:
    """Return sharp population endpoints per arrival, using only routine labels.

    Supply both n by 3 integer vote tables on the same equally weighted bank
    and its length-n truth vector. Codes start at zero, with -1 an invalid vote.
    A panel hands off every invalid or non-unanimous triple. Its release labels
    and all cross-panel pairings are discarded. This computes the bounds if
    the two marginal feedback laws were known exactly.

    Optional classes is the global answer count. Unseen answer classes have
    no effect with unrestricted truth prevalence. To fix prevalence externally,
    pass prior as a probability vector in class order.
    """
    y = np.asarray(y)
    if y.ndim != 1 or not y.size or y.dtype.kind not in "iu":
        raise ValueError("y must be a nonempty integer vector")
    if classes is not None:
        if (
            not isinstance(classes, (int, np.integer))
            or isinstance(classes, bool)
            or classes < 1
        ):
            raise ValueError("classes must be a positive integer")
        classes = int(classes)
    if prior is not None:
        prior = _vector(prior)
        if classes is not None and classes != prior.size:
            raise ValueError("classes must agree with the length of prior")
        classes = prior.size
    feedback = (
        *_feedback(np.asarray(old_votes), y, classes),
        *_feedback(np.asarray(new_votes), y, classes),
    )
    if prior is not None:
        masses = [
            np.bincount(v.astype(np.intp), minlength=classes) / y.size for v in feedback
        ]
        return sharp_bounds_from_masses(*masses, prior=prior)

    # Compress only observed codes. Keep exact integer counts through the
    # optimization so a zero endpoint remains exactly zero.
    codes = np.unique(np.concatenate(feedback))
    counts = [
        np.bincount(codes.searchsorted(v), minlength=codes.size) for v in feedback
    ]
    low, high = _bounds(*counts)
    return low / y.size, high / y.size
