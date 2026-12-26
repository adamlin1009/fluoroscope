"""Learning how to aggregate five votes without seeing the candidate names."""

from itertools import combinations

import numpy as np

GROUPS = tuple(combinations(range(5), 1)) + tuple(combinations(range(5), 2))
# Row k has the minority coalition voting +1, all others voting -1.
BALLOTS = np.array(
    [[1 if j in group else -1 for j in range(5)] for group in GROUPS], dtype=np.int16
)
BITS = 1 << np.arange(15, dtype=np.int32)
IDENTITY = (BALLOTS.T > 0) @ BITS
PATTERNS = np.zeros(32, dtype=np.int16)
for i, subset in enumerate(GROUPS):
    word = sum(1 << j for j in subset)
    PATTERNS[word] = PATTERNS[31 - word] = i + 1


def indicators(masks):
    return np.bitwise_and(np.asarray(masks)[..., None], BITS) > 0


def rules():
    """Small team identities, then all sets of mutually intersecting pairs."""
    allowed = [*IDENTITY.tolist()]
    for word in range(1 << 10):
        pairs = [set(GROUPS[k + 5]) for k in range(10) if word & (1 << k)]
        if all(a & b for a, b in combinations(pairs, 2)):
            allowed.append(word << 5)
    if len(set(allowed)) != 81:
        raise ArithmeticError("Missing coalition")
    return np.array(allowed, dtype=np.int32)


def tie_order(pool):
    pool = np.array(pool, dtype=np.int32)
    return pool[np.lexsort((pool, indicators(pool).sum(axis=1)))]


MONOTONE = tie_order(rules())
SIX = tie_order([0, *IDENTITY])


def positive_weights(mask):
    """One tie-free weighted majority representation on the five named seats."""
    if mask not in MONOTONE:
        raise ValueError("Expected a five-judge monotone rule")
    weights = np.ones(5, dtype=int)
    if mask == 0:
        return weights
    accept = indicators(mask)
    if accept[:5].any():
        weights[np.flatnonzero(accept[:5])] = 5
        return weights
    pairs = [set(GROUPS[k]) for k in np.flatnonzero(accept)]
    members = set.union(*pairs)
    weights[list(members)] = 3
    common = set.intersection(*pairs)
    if common:
        # A single edge has two interchangeable centers, both of weight 3.
        weights[min(common)] = 2 * len(pairs) + 1
    elif len(members) != 3 or len(pairs) != 3:
        raise ArithmeticError(
            "An intersecting family of pairs must be a star or triangle"
        )
    return weights


def scramble(mapping):
    if sorted(mapping) != list(range(10)):
        raise ValueError("Not a permutation")
    mask = MONOTONE.copy()
    permuted = np.flatnonzero((mask & 31) == 0)
    mask[permuted] = indicators(mask[permuted])[:, 5:][:, mapping] @ BITS[5:]
    return tie_order(mask)


def patterns(votes):
    """Return integer pattern codes (zero is unanimous) and signed majority."""
    if votes.shape[-1] != 5 or not np.isin(votes, [-1, 1]).all():
        raise ValueError("Five signed votes required")
    codes = (votes > 0) @ (1 << np.arange(5))
    return PATTERNS[codes], np.sign(votes.sum(axis=-1))


def design(votes, truth):
    if truth.shape != (len(votes),) or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Signed reference required")
    pat, majority = patterns(votes)
    keep = pat != 0
    # Relative to the majority, a positive sign rewards an exception.
    return pat[keep] - 1, -majority[keep] * truth[keep]


def samples(cases, budget, draws, rng):
    """First k slots of random permutations, without replacement within rows."""
    if cases < 1 or budget < 1 or draws < 1:
        raise ValueError("Invalid sample design")
    ids = np.broadcast_to(np.arange(cases, dtype=np.int32), (draws, cases))
    return rng.permuted(ids, axis=1)[:, : min(cases, budget)]


def counts(pat, sign, ids):
    if (
        len(pat) != len(sign)
        or not np.isin(sign, [-1, 1]).all()
        or not ((pat >= 0) & (pat < 15)).all()
    ):
        raise ValueError("Invalid codes")
    block = np.arange(len(ids), dtype=np.int32)[:, None] * 15
    cell = block + pat[ids]
    weights = sign[ids]
    return np.bincount(
        cell.ravel(), weights=weights.ravel(), minlength=len(ids) * 15
    ).reshape(-1, 15)


def empirical(hist, masks):
    """Masks already sorted in the chosen tie order."""
    total = hist @ indicators(masks).T
    return masks[total.argmax(axis=1)]


def ridge(counts_by_group, win_diff):
    """Fit five signed coefficients by grouped sufficient statistics.

    Multiply each training row by the sign of its minority to obtain a row
    of BALLOTS and the sign of which side wins. The loss is invariant.
    """
    x = BALLOTS.astype(float)
    outer = (x[:, :, None] * x[:, None, :]).reshape(15, -1)
    gram = (counts_by_group @ outer).reshape(-1, 5, 5) + np.eye(5)
    coef = np.linalg.solve(gram, (win_diff @ x)[:, :, None])[:, :, 0]
    return ((coef @ x.T) > 1e-8) @ BITS


def shuffled(empirical_counts, permutations):
    if len(empirical_counts) % len(permutations):
        raise ValueError("Need equal counts for each placebo")
    # Flatten the 64 groups of rows into a single batch product.
    masks = np.asarray(permutations)
    rows = empirical_counts.reshape(-1, len(masks), 15).transpose(1, 0, 2).copy()
    scores = rows @ indicators(masks).astype(float).transpose(0, 2, 1)
    return np.take_along_axis(masks, scores.argmax(axis=2), axis=1).T.ravel()


def train(margins, sizes, permutations):
    if (
        margins.shape != sizes.shape
        or margins.shape[1] != 15
        or (abs(margins) > sizes).any()
    ):
        raise ValueError("Invalid win margins")
    return {
        "monotone": empirical(margins, MONOTONE),
        "unrestricted": (margins > 0) @ BITS,
        "scrambled": shuffled(margins, permutations),
        "six": empirical(margins, SIX),
        "single": empirical(margins, IDENTITY),
        "ridge": ridge(sizes, margins),
    }


def placebos():
    rng = np.random.default_rng(96100)
    perm = np.array([rng.permutation(10) for _ in range(64)])
    return perm, np.stack([scramble(p) for p in perm])
