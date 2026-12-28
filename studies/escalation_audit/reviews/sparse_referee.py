"""Data-free checks of sparse_referee.md. Standard library only."""

import json
from collections import defaultdict
from itertools import combinations, permutations
from math import isclose, sqrt


def certificate(h):
    """Low-handoff variance coefficient and signed pair estimator parameters."""
    if not 0 < h <= 15 / 47:
        raise ValueError("this low-handoff certificate needs 0 < h <= 15/47")
    v = sqrt(3 * (1 - h) / (4 * (3 + 5 * h)))
    u = h * v / (3 * (1 - h))
    k, c = 0.5 + u, 0.75 - u / 2 - v
    x = (1 + 2 * c) / 3
    p = x * (1 - h) / (x * (1 - h) + v)
    return {
        "h": h,
        "V": h * (5 * sqrt(1 - h) + sqrt(1 + 5 * h / 3)) ** 2 / 9,
        "p": p,
        "strata_O_N_M_R": [p / 2, p / 2, (1 - p) / 2, (1 - p) / 2],
        "c": c,
        "k": k,
        "u": u,
        "v": v,
        "x": x,
    }


def _states(row=(), largest=0):
    """Truth 0, invalid -1. Introduce wrong names in order of first use."""
    if len(row) == 6:
        yield row
    else:
        for value in range(-1, largest + 2):
            yield from _states(row + (value,), max(largest, value))


def _release(votes):
    return votes[0] >= 0 and len(set(votes)) == 1


def _delta(row, truth=0):
    def wrong(votes):
        return int(_release(votes) and votes[0] != truth)

    return wrong(row[3:]) - wrong(row[:3])


def _pair(a, b, other):
    return int(a > 0) if a == b and a >= 0 else other


def _panels(row, reverse):
    for sign, x, z in ((1, row[:3], row[3:]), (-1, row[3:], row[:3])):
        yield sign, False, x
        step = sign if reverse else 1
        for i in range(3):
            yield sign, True, (x[i], x[(i + step) % 3], z[i])


def _raw(row):
    reviews = nonzero = total = 0
    for sign, mixed, votes in _panels(row, False):
        if _release(votes):
            continue
        reviews += 1
        a, b, z = votes
        if mixed:
            value = _pair(a, z, 0) - _pair(a, b, 0)
        else:
            value = sum(_pair(i, j, 0) for i, j in combinations(votes, 2))
        assert abs(value) <= 1
        total += sign * value
        nonzero += abs(value)
    assert total == 3 * _delta(row)
    return reviews, nonzero


def _check_panels(row, c, k, endpoint_cap, mixed_center, mixed_cap, split_cap):
    """Check each unsigned arm magnitude, then the signed whole-row identity."""
    total = 0.0
    for sign, mixed, votes in _panels(row, True):
        if _release(votes):
            continue
        if mixed:
            a, b, z = votes
            g = (_pair(a, z, k) + _pair(b, z, k)) / 2 - _pair(a, b, c)
            bound = mixed_cap if _release((a, b)) else split_cap
            assert abs(g - mixed_center) <= bound + 1e-12
            total += sign * g / 3
        else:
            g = sum(_pair(i, j, c) for i, j in combinations(votes, 2)) / 3
            assert abs(g) <= endpoint_cap + 1e-12
            if c >= 0:
                assert g >= 0
            total += sign * g
    assert isclose(total, _delta(row), abs_tol=1e-12)


def check_gates():
    """Exact integer projection of the original cyclic design and stronger gates."""
    vertices = set()
    count = 0
    for row in _states():
        count += 1
        r, m = _raw(row)
        d = abs(_delta(row))
        assert 4 * d <= r <= 8 - d
        assert 3 * d <= m <= min(r, 6) - d
        vertices.add((d, r, m))
        for p in (1 / 5, 1 / 4, 1 / 3, 1 / 2):
            _check_panels(row, (3 * p - 1) / 2, p, p, 0, 1 - p, 1 - p)
    assert count == 3263
    assert {(0, 0, 0), (0, 6, 6), (0, 8, 6), (0, 8, 0)} <= vertices
    assert {(1, 4, 3), (1, 6, 5), (1, 7, 5), (1, 7, 3)} <= vertices
    return {"canonical_states": count, "distinct_raw_count_triples": len(vertices)}


def _local_family(h, v):
    """Null mass and signed derivative, using all permutations with repeats."""
    s, t = h * (1 - 2 * v) / 3, h * (2 * v / 3 - 2 / 9)
    for old, new, mass, slope in (
        ("000", "111", s, s / (4 * v)),
        ("111", "222", t, 0),
        ("112", "122", h, 0),
        ("000", "000", 1 - 10 * h / 9, 0),
        ("111", "112", 0, -h),
    ):
        assert mass >= -1e-15
        for x, z, d in ((old, new, slope), (new, old, -slope)):
            for a in permutations(x):
                for b in permutations(z):
                    for labels in permutations(range(3)):
                        row = tuple(labels[int(i)] for i in a + b)
                        yield row, labels[0], mass / 432, d / 216


def _near(a, b):
    assert isclose(a, b, rel_tol=1e-10, abs_tol=1e-13), (a, b)


def check(h):
    """Verify the regular upper certificate and all 20 triple information bounds."""
    params = certificate(h)
    v, u, x, p, c, k = (params[name] for name in ("v", "u", "x", "p", "c", "k"))
    for row in _states():
        _check_panels(row, c, k, x, u, 0.5, v)
    assert x * (1 - 2 * h) - (16 / 9) * h * v > 0
    endpoint_var = h * (1 - h) * x**2
    mixed_var = h / 12 + (1 - h) * u**2 + (2 / 3) * h * v**2
    _near(4 * (endpoint_var / p + mixed_var / (1 - p)), params["V"])
    family = list(_local_family(h, v))
    _near(sum(w for _, _, w, _ in family), 1)
    _near(sum(w * _delta(row, y) for row, y, w, _ in family), 0)
    deriv = sum(d * _delta(row, y) for row, y, _, d in family)
    _near(deriv, 2 * h + h * (1 - 2 * v) / (6 * v))
    checked = 0
    for triple in combinations(range(6), 3):
        old = tuple(i for i in triple if i < 3)
        new = tuple(i for i in triple if i >= 3)
        sign = 1 if len(old) > len(new) else -1
        order = old + new if sign == 1 else new + old
        cells = defaultdict(lambda: [0.0, 0.0])
        for row, y, w, d in family:
            votes = tuple(row[i] for i in order)
            value = cells[votes, None if _release(votes) else y]
            value[0] += w
            value[1] += d
        info = handoff = 0.0
        for (votes, y), (w, d) in cells.items():
            a, b, _ = votes
            handoff += w * (y is not None)
            if not old or not new:
                score = -h / (1 - h) if y is None else 1
            elif y is None:
                score = -h / (3 * (1 - h))
            elif a != b:
                score = 1
            else:
                score = (1 if a == y else -1) / (2 * v)
            _near(d, sign * w * score)
            if w > 0:
                info += d**2 / w
        _near(handoff, h)
        _near(info, h / (1 - h))
        _near(deriv**2 / info, params["V"])
        checked += 1
    assert checked == 20
    return {**params, "triple_laws_checked": checked}


if __name__ == "__main__":
    print(
        json.dumps([check_gates(), *(check(h) for h in (0.05, 0.2, 15 / 47))], indent=2)
    )
