"""Finite checks of the EA1 mixed-panel budget. No data files or dependencies."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, pairwise, permutations
from math import floor

QUARTER, HALF = F(1, 4), F(1, 2)
INVALID = -1
PANELS = [j for size in (1, 2, 3) for j in combinations(range(6), size)]
ENDPOINTS = [(0, 1, 2), (3, 4, 5)]
ALL = [j for j in PANELS if len(j) == 3]
CYCLE = ENDPOINTS + [
    tuple(sorted(j))
    for i in range(3)
    for j in [(i, (i + 1) % 3, i + 3), (i, i + 3, (i - 1) % 3 + 3)]
]
ORBITS = [
    ("112", "112"),
    ("112", "122"),
    ("111", "222"),
    ("000", "000"),
    ("000", "111"),
    ("111", "000"),
    ("111", "112"),
    ("112", "111"),
]


def mixed(panel):
    return panel[0] < 3 <= panel[-1]


def release(votes):
    return votes[0] != INVALID and len(set(votes)) == 1


def signal(row, truth, panel):
    votes = tuple(row[i] for i in panel)
    return votes, None if release(votes) else truth


def terms(panel, observed):
    """Sign and coefficients on 1,c in 3E or 2M, using masked observations."""
    votes, label = observed
    sign = 1 if panel[1] < 3 else -1
    if label is None:
        return sign, 0, 0
    if not mixed(panel):
        pairs = list(combinations(votes, 2))
        split = sum(not release(pair) for pair in pairs)
        wrong = sum(release(pair) and pair[0] != label for pair in pairs)
        assert (wrong, split) in {(1, 2), (0, 2), (0, 3)}
        return sign, wrong, split
    a, b, z = votes if sign > 0 else votes[::-1]
    g = int(a != label or z != label) + int(b != label or z != label)
    if release((a, b)):
        assert g == 2
        return sign, g - 2 * (a != label), 0
    assert g in (1, 2)
    return sign, g, -2


def canonical(prefix=()):
    if len(prefix) == 6:
        yield prefix
        return
    for y in range(INVALID, max((0, *prefix)) + 2):
        yield from canonical((*prefix, y))


def wrong(votes, truth):
    return int(release(votes) and votes[0] != truth)


def check_all_patterns():
    count = 0
    for row in canonical():
        count += 1
        contrast = wrong(row[3:], 0) - wrong(row[:3], 0)
        obs = {j: signal(row, 0, j) for j in ALL}
        for design in [CYCLE, ALL]:
            m = len(design) // 2 - 1
            total, slope = 0, 0
            bad = Counter()
            for j in design:
                s, a, b = terms(j, obs[j])
                factor = 3 if mixed(j) else 2 * m
                total += s * factor * a
                slope += s * factor * b
                if mixed(j):
                    bad[s] += int(b == -2)
            assert (total, slope) == (6 * m * contrast, 0)
            for j, s in zip(ENDPOINTS, (1, -1), strict=True):
                if obs[j][1] is not None:
                    assert 3 * bad[s] >= 2 * m
    assert count == 3263
    return count


def named_cells():
    """Each orbit has 216 draws, keeping role order and visible label names."""
    cells = defaultdict(lambda: defaultdict(Counter))
    for k, (o, n) in enumerate(ORBITS):
        for x in permutations(o):
            for y in permutations(n):
                for names in permutations(range(3)):
                    row = tuple(names[int(i)] for i in x + y)
                    for j in PANELS:
                        cells[j][signal(row, names[0], j)][k] += 1
    assert len(cells) == 41
    for logs in cells.values():
        for k in range(len(ORBITS)):
            assert sum(counts[k] for counts in logs.values()) == 216
        for c in logs.values():
            # Moving a unit to each derivative-only orbit preserves the logs.
            assert 6 * (c[6] + c[7]) == 3 * (c[0] + c[1]) + c[2] + 5 * c[3]
    return cells


def cap_from_v(v):
    return (9 - 12 * (1 - v) ** 2) / (9 - 4 * (1 - v) ** 2)


def verify(cap, v, cells=None):
    r = min(cap, 3 * QUARTER)
    p = 1 - r
    x = (v - QUARTER) / (2 * v - v**2 - QUARTER)
    c = HALF - v
    top = (1 + 2 * c) / 3
    k = 1 / r + 4 * x**2 / (3 - r)
    assert 0 <= x <= HALF and 0 <= c <= QUARTER
    slope = top**2 * (1 - 2 * x) / p - 2 * (QUARTER - v**2) / (3 * r)
    assert slope <= 0 and x * slope == 0 and k == 1 / r + 4 * (x * top) ** 2 / p
    if r >= F(1, 3):
        assert cap_from_v(v) == r and top * (1 - x) / p == v / r
    else:
        assert v == QUARTER and x == 0 and k == 1 / cap
    if cap >= 3 * QUARTER:
        assert k == F(16, 9)

    a = x * (4 * v - 1) / 6
    b = 1 - x - 2 * a
    masses = [(x - a) / 2] * 2 + [5 * a / 6, a / 6, b / 2, b / 2, a, a]
    drift = [F(0)] * 4 + [b / (2 * r), -b / (2 * r), -2 * x * v / r, 2 * x * v / r]
    assert min(masses) >= 0 and sum(masses) == 1 and sum(drift) == 0
    radius = min(m / abs(d) for m, d in zip(masses, drift, strict=True) if d)
    assert radius == (r * (4 * v - 1) / (12 * v) if x else r) and radius > 0
    d = [wrong(n, "0") - wrong(o, "0") for o, n in ORBITS]
    assert sum(m * y for m, y in zip(masses, d, strict=True)) == 0
    assert sum(t * y for t, y in zip(drift, d, strict=True)) == k

    pure_i = 4 * x * v**2 / ((1 - x) * r**2)
    mix_i = (1 - 2 * x * (1 - 4 * v**2) / 3) / r**2
    assert pure_i <= mix_i and (pure_i == mix_i) == (r == 3 * QUARTER)
    assert p * pure_i + r * mix_i == k
    if cells:
        for j, logs in cells.items():
            info = 0
            for observed, counts in logs.items():
                m = sum(masses[i] * count for i, count in counts.items()) / 216
                t = sum(drift[i] * count for i, count in counts.items()) / 216
                if not m:
                    assert not t
                    continue
                if len(j) == 3:
                    s, u, w = terms(j, observed)
                    z = (
                        s * (u + w * c - 1) / r
                        if mixed(j)
                        else 2 * s * ((u + w * c) / 3 - x * top) / p
                    )
                    assert t == m * z
                info += t**2 / m
            limit = mix_i if mixed(j) else pure_i
            assert info <= limit
            if len(j) == 3:
                assert info == limit
            elif x:
                assert info < limit
    return k


def check_quota():
    for n in range(1, 65):
        for budget in range(1, n + 1):
            mean = min(F(budget), 3 * n * QUARTER)
            frac = mean - floor(mean)
            assert floor(mean) + bool(frac) <= budget
            assert frac * (1 - frac) <= mean * (1 - mean / n)


def main():
    print("Canonical rows per design", check_all_patterns())
    cells = named_cells()
    print(
        "Named cells by panel size",
        [
            sum(len(logs) for j, logs in cells.items() if len(j) == size)
            for size in (1, 2, 3)
        ],
    )
    points = {F(i, 3000): QUARTER for i in range(1, 1001)}
    for i in range(1001):
        v = QUARTER + F(i, 4000)
        points[cap_from_v(v)] = v
    points.update({F(4, 5): HALF, F(1): HALF, F(1, 10**30): QUARTER})
    checked, values = 0, []
    for idx, (cap, v) in enumerate(sorted(points.items())):
        full = not idx % 100 or idx in {999, 1001, 1999, 2001, 2002}
        values.append(verify(cap, v, cells if full else None))
        checked += full
    assert all(a >= b for a, b in pairwise(values))
    print("Rational caps", len(values), "including full signal checks", checked)
    check_quota()
    print("Hard budgets checked through n = 64")


if __name__ == "__main__":
    main()
