"""Exact identities for the incumbent veto review. No data inputs or sampling."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import comb

INVALID = -1
ANSWERS = (0, 1, 2)
OPTIONS = (INVALID, *ANSWERS)
SUBSETS = tuple(tuple(combinations(range(3), j)) for j in range(4))


def wrong(votes, key):
    """Valid unanimous wrong answer. The input is a nonempty tuple."""
    return int(votes[0] >= 0 and votes[0] != key and len(set(votes)) == 1)


def log_bounds(old, shown, key):
    """Read only observed N votes and the masked reference."""
    if key is None:
        if not shown:
            return -1, 1
        return -int(len(shown) < 3), 0
    w = wrong((old,), key)
    upper = (wrong(shown, key) if shown else 1) - w
    return (upper if len(shown) == 3 else -w), upper


def q(j, k):
    return 1 - F(comb(3 - k, j), comb(3, j))


def check_release_necessity():
    """Only a complete O consensus can justify a release under every key."""
    for shown, answer in product(product((*OPTIONS, None), repeat=3), ANSWERS):
        choices = [OPTIONS if v is None else (v,) for v in shown]
        safe = all(
            int(answer != key) <= wrong(old, key)
            for old in product(*choices)
            for key in ANSWERS
        )
        assert safe == (shown == (answer,) * 3)


def check_logs():
    """Enumerate every log, comparing its extrema with all hidden completions."""
    logs = defaultdict(set)
    for old, key, new in product(OPTIONS, ANSWERS, product(OPTIONS, repeat=3)):
        w = wrong((old,), key)
        d = wrong(new, key) - w
        k = sum(v != old for v in new)
        hits = []
        for j, subsets in enumerate(SUBSETS):
            reviews = 0
            for selected in subsets:
                first = tuple(new[i] for i in selected)
                h = old == INVALID or any(v != old for v in first)
                reviews += h
                assert int(not h and old != key) <= w
                if not h and j:
                    assert d <= 0
                for finish in (False, True):
                    shown = new if finish and h else first
                    log = (old, shown, key if h else None)
                    logs[finish, selected, log].add(d)
            hits.append(F(reviews, len(subsets)))
            assert hits[-1] == (1 if old == INVALID else q(j, k))
        # Average over K too. Conditioning on a realized K=0 loses support.
        for counts in ((2, 0, 0, 1), (1, 1, 0, 0), (1, 2, 3, 4)):
            den = sum(counts)
            prob = sum(a * b for a, b in zip(counts, hits, strict=True)) / den
            assert prob or d == 0
            score = F(d, prob) if prob else 0
            assert sum(hits[j] * counts[j] * score for j in range(4)) == den * d
    for (_, _, log), possible in logs.items():
        assert log_bounds(*log) == (min(possible), max(possible))
    return len(logs)


def check_parity():
    """All one- and two-role margins match, even with the key revealed."""
    margins = []
    for parity in (0, 1):
        rows = [
            (0, n)
            for n in product((0, 1), repeat=3)
            if sum(n) % 2 == parity
            for _ in range(2)
        ] + [(1, (1, 1, 1))]
        diff = sum(wrong(n, y) - wrong((0,), y) for y, n in rows)
        assert F(diff, len(rows)) == F(2 * parity - 1, 9)
        margins.append(
            Counter(
                (indices, tuple(n[i] for i in indices), y)
                for y, n in rows
                for j in (1, 2)
                for indices in SUBSETS[j]
            )
        )
    assert margins[0] == margins[1]


def check_costs():
    """The two variance comparisons have identical cost and target."""
    masses = (F(1, 4), F(3, 8), F(0), F(3, 8))
    for j, coverage in ((1, F(1, 2)), (3, F(1, 3))):
        rate = coverage * sum(m * q(j, k) for k, m in enumerate(masses))
        assert rate == F(1, 4)
        assert j * coverage + (3 - j) * rate == 1
        for k, expected in ((1, 5), (3, 1)):
            # 1% of arrivals have D=-1, all in the indicated stratum.
            var = F(1, 100) * (1 / (coverage * q(j, k)) - 1)
            assert var == F(expected if j == 1 else 2, 100)

    # 40% of nonzeros at k=1 and 60% at k=3. The hybrid can beat both.
    def moment(x):
        return F(2, 5) / (1 - x / 2) + F(3, 5) / (1 + x / 2)

    assert moment(F(1, 5)) == F(98, 99) < moment(F(0)) < moment(F(1))
    assert 1 - F(2, 3) ** 9 == F(19171, 19683)
    # 1% old mistakes at k=1 and 4% challenger mistakes at k=3.
    harm, regressions = F(1, 100), F(4, 100)
    assert (harm + regressions) / (harm + regressions / 3) == F(15, 7)
    assert harm * q(1, 1) / 2 == (harm / 3) / 2
    assert harm * 6 + regressions * 2 < (harm + regressions) * 3


def check_crossing():
    """Both individual challengers fail the slope test. Their mixture passes."""
    m = F(2, 3)
    mismatch = [F(a, 10) for a in (5, 1, 4)]
    nonzero = [F(a, 90) for a in (40, 19, 31)]
    sizes = range(4)
    r = [m * sum(w * q(j, k) for k, w in enumerate(mismatch, 1)) for j in sizes]
    c = [j + (3 - j) * r[j] for j in sizes]
    u = [sum(w * q(j, k) for k, w in enumerate(nonzero, 1)) for j in sizes]

    def gain(x):
        def mix(v):
            return x * v[1] + (1 - x) * v[2]

        return mix(u) - max(mix(r) / m, mix(c) / 3)

    assert gain(0) == gain(1) == 0
    assert gain(F(1, 2)) == F(1, 108)
    t = (F(49, 75), F(1, 40), F(1, 40), F(89, 300))
    assert sum(t) == 1
    assert sum(t[j] * r[j] for j in sizes) == m / 3
    assert sum(t[j] * c[j] for j in sizes) == 1
    moment = sum(
        w / sum(t[j] * q(j, k) for j in sizes) for k, w in enumerate(nonzero, 1)
    )
    assert moment == F(18331225, 6111924) < 3


if __name__ == "__main__":
    check_release_necessity()
    total = check_logs()
    check_parity()
    check_costs()
    check_crossing()
    print(f"{total} log classes verified. Safety, weights, costs and parity verified.")
