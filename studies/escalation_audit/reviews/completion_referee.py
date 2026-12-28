"""Constructed-row certificate for completion_referee.md. Standard library only."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import isclose, sqrt

OLD = (0, 1, 2)
NEW = (3, 4, 5)
ALL = tuple(combinations(range(6), 3))
MIXED = tuple(a for a in ALL if a != OLD and a != NEW)
CYCLIC = tuple(
    tuple(sorted((x[i], x[(i + 1) % 3], z[i])))
    for x, z in ((OLD, NEW), (NEW, OLD))
    for i in range(3)
)
COMPLEMENTS = ((0, 1, 5), (2, 3, 4))


def _polynomial(x):
    return 81 + 54 * x - 108 * x**2 - 142 * x**3 - 45 * x**4


def _root():
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _polynomial(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


X_STAR = _root()
M_STAR = 1 - 8 / (17 + 18 * X_STAR + 5 * X_STAR**2)


def certificate(cap=1.0):
    """Actual mixed fraction, two release scores, conflict mass and variance."""
    if not 0 < cap <= 1:
        raise ValueError("expected a mixed-traffic cap in (0, 1]")
    m = min(cap, M_STAR)
    x = 0 if m <= 9 / 17 else (sqrt(40 / (1 - m) - 4) - 9) / 5
    a = x / m
    b = (6 - 3 * (1 - m) * a) / (9 + m)
    w = (3 * b - a) / (3 * b + a)
    v = 1 / m + (1 - m) * a**2
    return m, a, b, w, v


def _rows(row=(), largest=0):
    """Fix truth to 0, reserve -1 for invalid, relabel wrong tokens on first use."""
    if len(row) == 6:
        yield row
        return
    for j in range(-1, largest + 2):
        yield from _rows(row + (j,), max(j, largest))


def _release(row, arm):
    x, y, z = arm
    return row[x] >= 0 and row[x] == row[y] == row[z]


def _contrast(row, truth=0):
    def wrong(arm):
        return int(_release(row, arm) and row[arm[0]] != truth)

    return wrong(NEW) - wrong(OLD)


def _sigma(arm):
    return 1 if sum(j >= 3 for j in arm) >= 2 else -1


def _profile(row, mixed):
    def counts(arms):
        signs = [_sigma(a) for a in arms if _release(row, a)]
        return len(signs) / len(arms), sum(signs) / len(arms)

    return (*counts((OLD, NEW)), *counts(mixed))


def _moments(profile, m, a, b):
    pe, se, pm, sm = profile
    q = (1 - m) * (1 - pe) + m * (1 - pm)
    r = (1 - m) * a * se + m * b * sm
    v = (1 - m) * a**2 * pe + m * b**2 * pm
    return q, r, v


def _profiles():
    count = 0
    profiles = set()
    for row in _rows():
        count += 1
        d = _contrast(row)
        chosen = _profile(row, CYCLIC)
        dense = _profile(row, MIXED)
        for p in (chosen, dense):
            profiles.add((p, d))
            if d:
                if p[0] == 1:
                    assert p[2] == 0
                else:
                    assert p[0] == 0.5 and p[2] <= 0.5
        reviewed = sum(not _release(row, arm) for arm in COMPLEMENTS)
        assert not d or reviewed >= 1
        # Check the one-extra-vote conflict identity with arbitrary invalids.
        ro, rn = _release(row, OLD), _release(row, NEW)
        cross = int(ro and row[0] != row[3])
        assert cross - cross * (not rn) == int(ro and rn and row[0] != row[3])
    assert count == 3263
    return count, profiles


def _witness(w, t, z):
    """Finite latent law at the null with its signed log derivative."""
    for flip in (0, 1):
        for sign in (1, -1):
            conflict = (0, 0, 0, 1, 1, 1)
            if sign == -1:
                conflict = conflict[::-1]
            yield tuple(x ^ flip for x in conflict), flip, w / 4, sign * z
            for j in OLD if sign == 1 else NEW:
                row = tuple(int(i != j) ^ flip for i in range(6))
                yield row, flip, (1 - w) / 12, sign * t


def _check_cells(m, a, b, w, v):
    t, z = 3 * b, 1 / m
    law = tuple(_witness(w, t, z))
    derivative = sum(p * s * _contrast(row, y) for row, y, p, s in law)
    assert isclose(derivative, v)
    endpoint = (1 - w) / (1 + w) * t**2
    hybrid = w * z**2 + (1 - w) * (5 / 9) * t**2
    assert endpoint <= hybrid + 1e-12
    assert isclose((1 - m) * endpoint + m * hybrid, v)
    for arm in ALL:
        cells = defaultdict(lambda: [0.0, 0.0])
        for row, y, p, s in law:
            if p == 0:
                continue
            # Released cells expose exactly one answer. Escalations expose all.
            key = (row[arm[0]],) if _release(row, arm) else (row, y)
            cells[key][0] += p
            cells[key][1] += p * s
        info = 0.0
        for key, (p, slope) in cells.items():
            if len(key) == 1:
                value = _sigma(arm) * (b if arm in MIXED else a)
            else:
                row, y = key
                q, r, _ = _moments(_profile(row, CYCLIC), m, a, b)
                value = (_contrast(row, y) - r) / q
            assert isclose(slope / p, value, abs_tol=1e-11)
            info += slope**2 / p
        assert isclose(info, hybrid if arm in MIXED else endpoint, abs_tol=1e-11)


# Coefficients of 1, e*a, m*b in the scaled score. Each line lists all
# observation codes with that coefficient triple. See completion_referee.md.
_AFFINE = """
0 -1 0 E
0 0 -1 M
-7/24 0 1 B0001
1/72 -1 0 E0010
-3/20 0 0 A1234 B0100 E0011 E0121
-1/4 0 0 A0100
1 0 0 B0011
-299/360 0 3 E0110
267/20 -9 -27 A0101
-1 0 0 B1100
-7/120 0 0 B0012
-1/5 0 0 E0120
31/20 -9 0 A0102
0 0 0 B0101 B0102 B1122 B1200 B1212 B1213 B1234
-1/10 0 0 A0123 A1200 E0012 E0123
-383/180 0 6 E1120
124/5 -9 -54 A1201
-43/60 2 0 E1230
79/20 -18 0 A1203
0 0 3 A0111 A1211 B0111 B1211
2 -1 -10/3 E0111 E1121
0 0 -3 B1101 B1112
-1/20 0 0 A0122 A1233 B0112 B0123
13/5 -9 0 A0112 A1213
1/20 0 0 B1201 B1203
19/20 0 0 B0122 B1233
9/20 0 0 E0112 E1123
-11/10 0 0 B1102 B1123
29/15 -1 -3 E1122
3/5 0 0 A1212
13/12 0 -3 E1231
2/15 -1 0 E1234
"""
FOUR = {}
for _line in _AFFINE.strip().splitlines():
    _c, _u, _v, *_codes = _line.split()
    for _key in _codes:
        assert _key not in FOUR
        FOUR[_key] = (Fraction(_c), Fraction(_u), Fraction(_v))


@lru_cache(None)
def _code(letter, x, y):
    """Roles in x and in y may be permuted within each block."""

    def relabel(values):
        names = {0: 0}
        return "".join(str(names.setdefault(i, len(names))) for i in values)

    return letter + min(
        relabel(left + right) for left in permutations(x) for right in permutations(y)
    )


def four_assignment():
    """Live triple probabilities, keyed by sorted global role IDs."""
    return {a: (1 - M_STAR) / 2 if a in (OLD, NEW) else M_STAR / 18 for a in ALL}


def four_choices(arm, live):
    """Shadow role probabilities for one observed triple, empty on release."""
    if (
        len(arm) != 3
        or len(live) != 3
        or len(set(arm)) != 3
        or not set(arm) <= set(range(6))
    ):
        raise ValueError("expected three distinct role IDs and their live votes")
    if live[0] >= 0 and live[0] == live[1] == live[2]:
        return {}
    majority, minority = (OLD, NEW) if _sigma(arm) == -1 else (NEW, OLD)
    pair = tuple(value for role, value in zip(arm, live) if role in majority)
    if len(pair) == 3:
        return {role: Fraction(1, 3) for role in minority}
    agree = pair[0] >= 0 and pair[0] == pair[1]
    choices = {
        role: Fraction(1, 2) if agree else Fraction(5, 12)
        for role in minority
        if role not in arm
    }
    if not agree:
        remaining = next(role for role in majority if role not in arm)
        choices[remaining] = Fraction(1, 6)
    return choices


@lru_cache(None)
def _four_value(key):
    m, a, b, _, _ = certificate()
    c, u, v = FOUR[key]
    return (c + u * ((1 - m) * a) + v * (m * b)) / (
        (1 - m) if key.startswith("E") else m
    )


def _observed_code(arm, live, shadow_role=None, shadow_vote=None, truth=None):
    choices = four_choices(arm, live)
    majority = OLD if _sigma(arm) == -1 else NEW
    if not choices:
        if any(x is not None for x in (shadow_role, shadow_vote, truth)):
            raise ValueError("a live release must mask shadow and truth")
        return "E" if set(arm) == set(majority) else "M"
    if shadow_role not in choices or shadow_vote is None or truth is None or truth < 0:
        raise ValueError("a handoff requires an eligible shadow role, vote and truth")

    def encode(role, value):
        if value < 0:
            return -1 - int(role)
        return 0 if value == truth else int(value) + 1

    x = tuple(encode(i, v) for i, v in zip(arm, live) if i in majority)
    y = tuple(encode(i, v) for i, v in zip(arm, live) if i not in majority)
    y += (encode(shadow_role, shadow_vote),)
    letter = "E" if len(x) == 3 else "A" if shadow_role in majority else "B"
    return _code(letter, x, y)


def four_score(arm, live, *, shadow_role=None, shadow_vote=None, truth=None):
    """Use only the live triple and, on handoff, its single shadow vote and truth."""
    key = _observed_code(arm, live, shadow_role, shadow_vote, truth)
    return -_sigma(arm) * _four_value(key)


def _observed_cells(row, examples):
    """Independently rebuild the integer design weights through the log API."""
    observed = Counter()
    mean = 0.0
    assignment = four_assignment()
    for arm in ALL:
        weight = 108 if arm in (OLD, NEW) else 12
        live = tuple(row[i] for i in arm)
        choices = four_choices(arm, live)
        sign = -_sigma(arm)
        if choices:
            for role, p in choices.items():
                key = _observed_code(arm, live, role, row[role], 0)
                observed[key, sign] += weight * p
                kwargs = {"shadow_role": role, "shadow_vote": row[role], "truth": 0}
                mean += assignment[arm] * float(p) * four_score(arm, live, **kwargs)
                examples.setdefault(key, (arm, live, kwargs))
        else:
            key = _observed_code(arm, live)
            observed[key, sign] += weight
            mean += assignment[arm] * four_score(arm, live)
            examples.setdefault(key, (arm, live, {}))
    assert abs(mean - _contrast(row)) < 1e-13
    return observed


def _check_api(examples):
    def token(value):
        if value < 0:
            return -2
        return 0 if value == 1 else value + 10

    # Rotate role names, reverse the endpoints, shuffle the live order, and
    # rename truth to 10 with 0 now standing for the first wrong answer.
    assert set(examples) == set(FOUR)
    for arm, live, extra in examples.values():
        choices = four_choices(arm, live)
        score = four_score(arm, live, **extra)
        for shift in (0, 3):
            ids = tuple((i // 3 * 3 + (i + 1) % 3 + shift) % 6 for i in range(6))
            roles = {ids[i]: p for i, p in choices.items()}
            renamed = {}
            if extra:
                renamed = {
                    "shadow_role": ids[extra["shadow_role"]],
                    "shadow_vote": token(extra["shadow_vote"]),
                    "truth": 10,
                }
            for order in permutations(range(3)):
                a = tuple(ids[arm[i]] for i in order)
                x = tuple(token(live[i]) for i in order)
                assert four_choices(a, x) == roles
                assert four_score(a, x, **renamed) == (-score if shift else score)
    for votes, kwargs in (
        ((1, 1, 1), {"truth": 1}),
        ((0, 1, 1), {}),
        ((0, 1, 1), {"shadow_role": 1, "shadow_vote": 0, "truth": 0}),
    ):
        try:
            four_score(OLD, votes, **kwargs)
        except ValueError:
            continue
        raise AssertionError("accepted a malformed log")


def _four_cells(row):
    """Yield cell, orientation, integer weight (out of 216 per arm family)."""
    # For handoff scores treat each invalid as a unique synthetic wrong token.
    row = tuple(x if x >= 0 else -1 - i for i, x in enumerate(row))
    for sign, x, y in ((1, row[:3], row[3:]), (-1, row[3:], row[:3])):
        if x[0] == x[1] == x[2]:
            yield "E", sign, 108
        else:
            for other in y:
                yield _code("E", x, (other,)), sign, 36
        for i in range(3):
            pair = x[:i] + x[i + 1 :]
            for j, singleton in enumerate(y):
                if pair[0] == pair[1] == singleton:
                    yield "M", sign, 12
                    continue
                only_minority = pair[0] == pair[1]
                if not only_minority:
                    yield _code("A", pair, (singleton, x[i])), sign, 2
                for other in y[:j] + y[j + 1 :]:
                    yield (
                        _code("B", pair, (singleton, other)),
                        sign,
                        (6 if only_minority else 5),
                    )


def _four_bounds():
    """Exact enclosures for the positive root and all scaled second moments."""
    low, high = Fraction(716901579, 10**9), Fraction(716901580, 10**9)
    assert _polynomial(low) > 0 > _polynomial(high)
    ml, mh = (1 - 8 / (17 + 18 * x + 5 * x**2) for x in (low, high))
    el, eh = 1 - mh, 1 - ml
    al, ah = low * el / mh, high * eh / ml
    bl, bh = ml * (6 - 3 * ah) / (9 + mh), mh * (6 - 3 * al) / (9 + ml)
    assert 1 / mh + al**2 / eh > Fraction(1549, 1000)
    corners = list(product((al, ah), (bl, bh)))
    bounds = {}
    for key, (c, u, v) in FOUR.items():
        value = max(abs(c + u * x + v * y) for x, y in corners)
        bounds[key] = value**2 / (el if key.startswith("E") else ml)
    return bounds


def check_four():
    bounds = _four_bounds()
    observed = set()
    examples = {}
    maximum = 0
    for row in _rows():
        d = _contrast(row)
        cells = Counter()
        for key, sign, weight in _four_cells(row):
            cells[key, sign] += weight
            observed.add(key)
        assert cells == _observed_cells(row, examples)
        total = [0, 0, 0]
        endpoint, mixed, bound = 0, 0, 0
        counts = sorted(Counter(row).values())
        tight = d and (counts == [1, 5] or (counts == [3, 3] and -1 not in row))
        for (key, sign), weight in cells.items():
            if key.startswith("E"):
                endpoint += weight
            else:
                mixed += weight
            for index, value in enumerate(FOUR[key]):
                total[index] += weight * sign * value
            if tight and len(key) > 1:
                if counts == [3, 3]:
                    assert not key.startswith("E")
                    expected = (1, 0, 0)
                elif key.startswith("E"):
                    expected = (2, -1, -Fraction(10, 3))
                else:
                    expected = (0, 0, 3)
                assert FOUR[key] == tuple(sign * d * x for x in expected)
            bound += weight * bounds[key]
        assert endpoint == mixed == 216
        assert total == [216 * d, 0, 0]
        if not tight:
            maximum = max(maximum, bound / 216)
    assert observed == set(FOUR) and len(FOUR) == 57
    assert maximum < Fraction(1546, 1000)
    _check_api(examples)
    print(f"four-vote cells={len(FOUR)}, slack second moments below 1.546")


def check():
    count, profiles = _profiles()
    caps = sorted({i / 1000 for i in range(1, 1001)} | {9 / 17, M_STAR, 1 / 3})
    assert abs(_polynomial(X_STAR)) < 1e-12
    for cap in caps:
        m, a, b, w, v = certificate(cap)
        _check_cells(m, a, b, w, v)
        maximum = 0.0
        for p, d in profiles:
            q, r, second = _moments(p, m, a, b)
            if q == 0:
                assert d == r == 0
            else:
                score = (d - r) / q
                assert isclose(q * score + r, d, abs_tol=1e-12)
                second += q * score**2
                if d:
                    assert q + 1e-12 >= min(m, 0.5)
            maximum = max(maximum, second)
        assert isclose(maximum, v, abs_tol=1e-11)
    print(f"rows={count}, distinct moment profiles={len(profiles)}, caps={len(caps)}")
    print("mixed, endpoint score, mixed score, conflict mass, variance")
    for cap in (0.05, 1 / 3, 0.5, 9 / 17, 0.6, 0.7, 1.0):
        print(*certificate(cap))
    check_four()


if __name__ == "__main__":
    check()
