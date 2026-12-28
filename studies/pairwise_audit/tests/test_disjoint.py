import numpy as np
import pytest

from studies.pairwise_audit.repeat import METRICS, moments, partition
from studies.pairwise_audit.replay import Bank
from studies.pairwise_audit.reviews.disjoint import tally
from collections import Counter


def test_shared_and_opposite():
    d = np.zeros((3, 20, 1))
    d[0] = 2
    d[1, :10], d[1, 10:] = 1, -1
    d[2, 1] = 1
    mask = np.ones((3, 20), bool)
    mask[2, 18] = False
    x = partition(d, mask)
    np.testing.assert_allclose(x[:, 0, :4], [[1, 2, 4, 4], [1, 0, 1, -1], [0.9, 0, 0, 0]])
    assert x[1, 0, 5] == 1


@pytest.mark.parametrize("truth", [0, 1])
def test_raw_recount(truth):
    d = np.array([[1, 1, 0, 1, 0, 0]])
    reads = np.array([[[1, 1, 0, 1, 0, 0], [1, 0, 0, 1, 0, 0], [1, 1, 2, 0, 0, 1]]])

    def relative(u):
        return np.where(u == 2, 2, (u == truth).astype(int))

    b = Bank(relative(d), relative(reads), np.zeros((1, 3), int), np.array([truth]))
    h = moments(b)[0]
    z = Counter()
    row = dict(
        drafts=d[0].tolist(),
        reads=[[v if v != 2 else None for v in r] for r in reads[0].tolist()],
        label=truth,
    )
    tally(row, z)
    for i, s in enumerate(("natural", "both_depart")):
        assert h[i, 0, 0] == z[s] / 10
        for j, k in enumerate(METRICS):
            assert h[i, j, 3] == pytest.approx(z[s, k, "disjoint"] / (432**2 * 10))
    assert h[0, 0, 0] == 0.9
    # With exactly three votes of each kind, opposite halves always have opposite majorities.
    assert h[0, METRICS.index("copy_unsafe"), 3] == pytest.approx(-0.9 / 81)


def test_only_one_split_cannot_fake_a_repeated_effect():
    d = np.array([[1, 1, 1, 1, 1, 0]])
    b = Bank(d, np.repeat(d[:, None, :], 3, axis=1), np.zeros((1, 3), int), np.ones(1, int))
    assert np.any(b.gap)
    assert not np.any(moments(b))


def test_exchangeability_alone_is_insufficient():
    """A fresh fair latent sign per six-slot bank can mimic persistent source effects."""
    cases = []
    from itertools import combinations

    for bit in (0, 1):
        for pos in combinations(range(6), 2):
            cases.append([1 - bit if j in pos else bit for j in range(6)])
    d = np.array(cases)
    b = Bank(
        d, np.repeat(d[:, None, :], 3, axis=1), np.zeros((len(d), 3), int), np.ones(len(d), int)
    )
    rows = moments(b).mean(axis=0)[0]
    p, mean, _, prod = rows[METRICS.index("yes"), :4]
    assert p == pytest.approx(0.6)
    assert mean == pytest.approx(0)
    assert prod / p == pytest.approx(4 / 81)
    assert rows[METRICS.index("cycle_yes"), 3] == 0
