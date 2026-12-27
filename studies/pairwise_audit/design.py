"""Exact lotteries on a 3 reader × 3 slot table. No labels or records read here.

Truth-relative codes: 0 wrong, 1 correct, 2 no usable vote. All event masses
are integer counts out of 54 until policy integration.
"""

from functools import cache
from itertools import combinations, permutations
import numpy as np

TOTAL = 54
SLOTS = np.indices((3, 3, 3), dtype=np.int8).reshape(3, -1).T
NAMES = ("A", "B", "later", "earlier", "iid", "shared", "distributed")
A, B, LATER, EARLIER, IID, SHARED, DISTRIBUTED = range(7)
FIELDS = ("correct", "wrong", "defer", "coverage", "unsafe")
C, E, F, U, W, CCF, FFF = range(7)
RADIX = 3 ** np.arange(8, -1, -1, dtype=np.int32)
STARTS = np.array(list(combinations(range(6), 3)))


def require(test, message):
    if not test:
        raise ValueError(message)


def lotteries():
    """Construct both two-slot cycles procedurally, without classifying by sums."""
    code = np.arange(27)
    repeated = code % 13 == 0  # indices 000, 111, 222 in base three
    distinct = np.all(np.diff(np.sort(SLOTS, axis=1), axis=1) != 0, axis=1)
    forward = np.zeros(27, dtype=bool)
    for s in range(3):
        for reader in range(3):
            t = np.full(3, s)
            t[reader] = (s + 1) % 3
            forward[t @ [9, 3, 1]] = True
    first = repeated | distinct
    masks = np.array(
        [first, ~first, forward, ~first & ~forward, np.ones(27, dtype=bool), repeated, distinct]
    )
    size = masks.sum(axis=1)
    require(size.tolist() == [9, 18, 9, 9, 27, 3, 6], "Incorrect support")
    w = masks * (TOTAL // size[:, None])
    validate(w)
    return w.astype(np.int32)


def validate(w):
    require(w.shape == (7, 27) and w.dtype.kind in "iu", "Lottery dimensions")
    require((w >= 0).all() and (w.sum(1) == TOTAL).all(), "Lottery mass")
    for i, j in permutations(range(3), 2):
        pairs = np.eye(9, dtype=int)[SLOTS[:, i] * 3 + SLOTS[:, j]]
        require((w[:5] @ pairs == TOTAL // 9).all(), "Ordered pair mismatch")
    require(np.array_equal(2 * w[B], w[LATER] + w[EARLIER]), "Cycles")
    require(np.array_equal(3 * w[A], w[SHARED] + 2 * w[DISTRIBUTED]), "Mixture A")
    require(np.array_equal(3 * w[IID], w[A] + 2 * w[B]), "Mixture B")


WEIGHTS = lotteries()


def index(grids):
    g = np.asarray(grids)
    require(g.shape[-2:] == (3, 3) and g.dtype.kind in "iu", "Expected ternary grids")
    require(((g >= 0) & (g <= 2)).all(), "Bad ternary vote")
    return g.reshape(*g.shape[:-2], 9).astype(np.int32) @ RADIX


@cache
def tables():
    return (np.arange(3**9)[:, None] // RADIX % 3).reshape(-1, 3, 3).astype(np.int8)


def events(grids):
    """Shape (grid, event, assignment). Track 2 correct plus a failure and 3 failures."""
    v = grids[:, np.arange(3), SLOTS]
    c, e, f = [(v == value).sum(-1) for value in (1, 0, 2)]
    return np.stack(
        [
            (c >= 2) & (f == 0),
            (e >= 2) & (f == 0),
            f > 0,
            (c == 3) | (e == 3),
            e == 3,
            (c == 2) & (f == 1),
            f == 3,
        ],
        axis=1,
    ).astype(np.int32)


@cache
def counts():
    """Look up exact masses out of 54, indexed by grid then lottery then event."""
    book = (events(tables()) @ WEIGHTS.T).transpose(0, 2, 1).copy()
    require((book[:, :, :3].sum(-1) == TOTAL).all(), "Inconsistent deferral")
    require((book[:, :, W] <= book[:, :, U]).all(), "Invalid acceptance")
    return book


def pair_action(grids):
    """Choose a uniform pair in advance. Two independent uniform slots, both must agree."""

    def same(v):
        q = (grids == v).sum(axis=-1, dtype=np.int32)
        return 2 * sum(q[..., i] * q[..., j] for i, j in combinations(range(3), 2))

    c, w = same(1), same(0)
    return np.stack([c, w, TOTAL - c - w, c + w, w], axis=-1)


def exact():
    """Check observed pair histograms and theorems on every ternary and binary grid."""
    g = tables()
    require(np.array_equal(index(g), np.arange(len(g))), "Radix order")
    v = g[:, np.arange(3), SLOTS]
    book = counts()
    d = book[:, A] - book[:, B]
    for i, j in permutations(range(3), 2):
        codes = 3 * v[:, :, i] + v[:, :, j]
        for value in range(9):
            joint = (codes == value) @ WEIGHTS[:5].T
            require((joint == joint[:, :1]).all(), "Observed pair mismatch")
    varying = (np.ptp(g, axis=-1) > 0).sum(-1)
    const = varying < 3
    triple = v[const] @ np.array([9, 3, 1])
    for k in range(27):
        h = (triple == k) @ WEIGHTS[:5].T
        require((h == h[:, :1]).all(), "One fixed reader failed to protect joint law")
    require((d[:, F] == d[:, FFF]).all(), "Ternary issuance")
    require((d[:, C] - 2 * d[:, W] == -2 * d[:, U] - d[:, CCF]).all(), "Ternary decomposition")
    wrong_var = np.all(np.ptp((g == 0).astype(int), axis=2) > 0, axis=1)
    require(np.array_equal(d[:, W] != 0, wrong_var), "Error-product criterion")
    require(set(np.unique(abs(d[:, W]))) == {0, 3, 6}, "Error-product scale")
    require((pair_action(g)[:, None, U] >= book[:, :5, U]).all(), "Pair coverage")
    for perm in permutations(range(3)):
        require(np.array_equal(book[index(g[:, perm, :])], book), "Reader order")
        expected = list(range(len(NAMES)))
        if (perm[1] - perm[0]) % 3 == 2:
            expected[LATER], expected[EARLIER] = EARLIER, LATER
        require(np.array_equal(book[index(g[:, :, perm])], book[:, expected]), "Slot order")
    inv = book[index(np.where(g == 2, 2, 1 - g))]
    require(np.array_equal(inv[:, :, :4], book[:, :, [E, C, F, U]]), "YES/NO change")
    require((inv[:, :, W] + book[:, :, W] == book[:, :, U]).all(), "Reference flip")

    valid = np.all(g != 2, axis=(1, 2))
    binary = book[valid]
    delta = d[valid]
    gap = delta[:, C]
    old = binary[:, DISTRIBUTED, C] - binary[:, SHARED, C]
    k = varying[valid]
    require((delta[:, U] == 0).all() and (gap == 2 * delta[:, W]).all(), "Binary reversal")
    width = np.ptp(binary[:, [A, LATER, EARLIER], C], axis=1)
    require(np.array_equal(width, (k == 3) * 12), "Sharp width")
    require(np.array_equal(abs(gap), np.where(k < 3, 0, np.where(old == 0, 6, 12))), "Magnitude")
    require(np.array_equal(abs(gap) == 6, (k >= 2) & (old == 0)), "Missed grid")
    # On complete grids, choose a pair in advance = accept unanimous panels
    # and independently issue a third of the disputed majorities, in law.
    pair = pair_action(g[valid])
    for col in (C, E):
        unanimous = binary[:, A, W] if col == E else binary[:, A, U] - binary[:, A, W]
        require((3 * pair[:, col] == 2 * unanimous + binary[:, A, col]).all(), "Pair threshold")
    # Any identical columns, including all deterministic verdict-only policies.
    same = np.any(
        np.stack([np.all(g[:, :, a] == g[:, :, b], axis=1) for a, b in combinations(range(3), 2)]),
        axis=0,
    )
    require(np.array_equal(book[same, LATER], book[same, EARLIER]), "Verdict-only control")
    return {
        "ternary": len(g),
        "binary": int(valid.sum()),
        "violations_if_binary_identity_misapplied": int(np.sum(d[:, C] != 2 * d[:, W])),
        "binary_counts_by_gap_in_ninths": {str(z): int(np.sum(gap == z * 6)) for z in range(-2, 3)},
        "constant_row_tables": int(const.sum()),
        "binary_missed": int(np.sum((old == 0) & (k >= 2))),
        "max_ternary_abs_counts_of_54": dict(
            zip(FIELDS, np.abs(d[:, :5]).max(0).tolist(), strict=True)
        ),
    }
