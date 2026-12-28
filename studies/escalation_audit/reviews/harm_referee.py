"""Constructed checks of concurrent wrong releases in EA1. No replay data."""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import comb

OLD = (0, 1, 2)
NEW = (3, 4, 5)
PANELS = tuple(j for j in combinations(range(6), 3) if j not in (OLD, NEW))
I = range(3)
COORDS = tuple(product(I, repeat=2))


def canonical(row=()):
    """Fix truth at zero, reserve -1 for invalid, rename wrong tokens by first use."""
    if len(row) == 6:
        yield row
    else:
        for token in range(-1, max((0, *row)) + 2):
            yield from canonical((*row, token))


def release(votes):
    return votes[0] >= 0 and len(set(votes)) == 1


def wrong(votes):
    return int(release(votes) and votes[0] > 0)


def votes(row, panel):
    return tuple(row[i] for i in panel)


def decode(panel):
    """Sign, omitted majority-side index and included minority-side index."""
    old = [x for x in panel if x < 3]
    new = [x - 3 for x in panel if x >= 3]
    if len(old) == 2:
        return 1, 3 - sum(old), new[0]
    return -1, 3 - sum(new), old[0]


def cyclic(i, j, k):
    # Units of 1/(2 k^2). Exactly one fractional cell per row if k is odd.
    shift = (j - i) % k
    return 2 if shift < k // 2 else int(k % 2 and shift == k // 2)


def design(kind):
    if kind == "dense":
        u = v = [[1] * 3] * 3
    elif kind == "cyclic":
        u = [[cyclic(i, j, 3) for j in I] for i in I]
        v = [[2 - w for w in line] for line in u]
    elif kind == "seven":
        u = [[0, 0, 2], [0, 0, 2], [0, 4, 0]]
        v = [[0, 2, 0], [0, 2, 0], [2, 0, 4]]
    else:
        raise ValueError(kind)
    result = {}
    for j in PANELS:
        s, omitted, singleton = decode(j)
        mass = u[omitted][singleton] if s > 0 else v[singleton][omitted]
        if mass:
            result[j] = mass
    assert sum(result.values()) == 18
    return result


def check_rows(rows):
    for kind in ("dense", "cyclic", "seven"):
        arms = design(kind)
        maxima = Counter()
        for row in rows:
            endpoints = [row[:3], row[3:]]
            h = sum(not release(side) for side in endpoints)
            baseline = 9 * sum(map(wrong, endpoints))
            selected = [(w, votes(row, j)) for j, w in arms.items()]
            diff = sum(w * wrong(v) for w, v in selected) - baseline
            maxima[h] = max(maxima[h], diff)
            # Units of 1/18 conditional on replacing a fair endpoint draw.
            assert diff <= 2 * h
            if kind != "seven":
                assert diff <= 4 * int(h == 2)
                if h == 2:
                    assert sum(w * release(v) for w, v in selected) <= 4
            elif h == 1:
                assert diff <= 1
        assert maxima == {0: 0, 1: int(kind == "seven"), 2: 4}
        print(kind, len(arms), "max excess × 18 by handoff count", dict(maxima))


def check_witness():
    counts = Counter()
    for i, j in COORDS:
        row = tuple(int(t not in (i, 3 + j)) for t in range(6))
        for arm in PANELS:
            counts[arm] += wrong(votes(row, arm))
    assert len(counts) == 18 and set(counts.values()) == {2}
    print("All 18 mixed triples release a wrong consensus on 2 of 9 witness rows.")


def check_support():
    # Every crossing and alignment constraint uses one of two masses.
    for kind in ("dense", "cyclic", "seven"):
        arms = design(kind)
        u, v = Counter(), Counter()
        for panel, mass in arms.items():
            s, i, j = decode(panel)
            if s > 0:
                u[i, j] += mass
            else:
                v[j, i] += mass
        for i, j in COORDS:
            aligned = sum(u[i, k] for k in I if k != j) + sum(
                v[k, j] for k in I if k != i
            )
            assert aligned == 4 and u[i, j] + v[i, j] <= 4
            if kind != "seven":
                assert u[i, j] + v[i, j] == 2
                for a in (u, v):
                    assert sum(a[i, t] for t in I) == sum(a[t, j] for t in I) == 3


def check_special_supports(rows):
    for row in rows:
        endpoint = (wrong(row[:3]), wrong(row[3:]))
        dual = int(not release(row[:3]) and not release(row[3:]))
        unequal = binary = 0
        for arm in PANELS:
            sign, omitted, singleton = decode(arm)
            i, j = (omitted, singleton) if sign == 1 else (singleton, omitted)
            error = wrong(votes(row, arm))
            if (i == j) == (sign == 1):
                unequal += error
            if i == 2:
                binary += (1 if sign == 1 else 2) * error
        # Multiply the rowwise excess by 9/m for the unequal design.
        assert unequal - 4 * endpoint[0] - 5 * endpoint[1] <= 2 * dual
        if max(row) <= 1:
            assert 2 * binary - 9 * sum(endpoint) <= 4 * int(not release(row[:3]))
    print("Checked nine mixed arms with unequal endpoints and six for binary votes.")


def base12(row, panel, v12, arms):
    """Twelve times the unsigned endpoint or centered mixed statistic."""
    seq = votes(row, panel)
    c = 6 - v12
    if panel in (OLD, NEW):
        if release(seq):
            return 0
        pairs = list(combinations(seq, 2))
        total = sum(12 * wrong(pair) if release(pair) else c for pair in pairs)
        return F(total, 3)
    sign, _, _ = decode(panel)
    a, b, z = panel if sign > 0 else panel[::-1]

    def weight(role):
        # For the cyclic support, use 1/4 on an edge whose opposite
        # (same-orientation) triple has zero mass and 3/4 on the other edge.
        if len(arms) == 18:
            return 6
        majority = OLD if sign > 0 else NEW
        opposite = tuple(sorted([k for k in majority if k != role] + [z]))
        return 9 if opposite in arms else 3

    pair = (row[a], row[b])
    if release(pair):
        return -6 if release(seq) or pair[0] > 0 else 6
    assert weight(a) + weight(b) == 12
    return v12 - sum(weight(i) for i in (a, b) if row[i] == row[z] == 0)


def moments(row, arms, v12):
    end = [base12(row, p, v12, arms) for p in (OLD, NEW)]
    mixed = {p: base12(row, p, v12, arms) for p in arms}
    signed = sum(decode(p)[0] * arms[p] * mixed[p] for p in arms)
    delta = wrong(row[3:]) - wrong(row[:3])
    assert 9 * (end[0] - end[1]) + signed == 108 * delta
    e2 = 2 * sum(x * x for x in end) / F(144)
    m2 = sum(arms[p] * mixed[p] ** 2 for p in arms) / F(18 * 36)
    return e2, m2


def check_scores(rows):
    for kind in ("dense", "cyclic"):
        arms = design(kind)
        threshold = F(1)
        for row in rows:
            e2, m2 = moments(row, arms, 3)
            # At v = 1/4 the second moment is e2/(1-m) + m2/m.
            if e2:
                threshold = min(threshold, (1 - m2) / (e2 + 1 - m2))
            assert m2 <= 1
            h = int(not release(row[:3])) + int(not release(row[3:]))
            if kind == "dense":
                assert m2 <= 1 - F(h, 4)
                assert e2 <= F(h, 2)
            for v in (F(3, 8), F(1, 2)):
                _, m2 = moments(row, arms, v * 12)
                assert m2 <= 1 - F(h, 3) * (1 - 4 * v**2)
        print(kind, "strict low-mass threshold", threshold)
        if kind == "dense":
            assert threshold == F(1, 3)
        else:
            assert threshold == F(1, 4)


def release_mass(row, arms, sign):
    return sum(
        w * release(votes(row, j)) for j, w in arms.items() if decode(j)[0] == sign
    )


def check_completion(rows):
    """Compare the release probabilities used in the full-completion proof."""
    dense, cyclic_arms = design("dense"), design("cyclic")
    for row in rows:
        if not release(row[:3]) and not release(row[3:]):
            continue
        for sign in (1, -1):
            assert release_mass(row, cyclic_arms, sign) == release_mass(
                row, dense, sign
            )


def profile(row):
    """Signed and unsigned cell masses × 54 on the tight rows at m=1/3."""
    signed, unsigned = Counter(), Counter()
    for panel in (OLD, NEW, *PANELS):
        sign = 1 if panel[1] < 3 else -1
        seq = votes(row, panel)
        if panel in (OLD, NEW):
            if release(seq):
                continue  # Zero endpoint release score from the conflict row.
            symbol = "A" if 0 in seq else "E"
            weight = 18
        else:
            a, b, z = seq if sign == 1 else seq[::-1]
            weight = 1
            if release(seq):
                symbol = "C"
            elif a == b:
                symbol = "P" if a == 0 else ("Q" if z == 0 else "B")
            elif 0 not in (a, b):
                assert z in (a, b, 0)
                symbol = "W" if z == 0 else "U"
            else:
                assert z in (a, b)
                symbol = "L" if z == 0 else "T"
        signed[symbol] += sign * weight
        unsigned[symbol] += weight
    return signed, unsigned


def check_forcing_rows():
    checks = {
        "000111": {"P": 9, "Q": -9},
        "000112": {"P": 9, "Q": -3, "E": -18, "W": -6},
        "111112": {"B": 3, "C": 3, "E": -18, "U": -6},
        "111011": {"C": 3, "Q": 3, "A": -18, "T": -6},
        "000011": {"C": 3, "P": 6, "Q": -3, "A": -18, "L": -6},
    }
    scores = {
        "P": 3,
        "Q": -3,
        "B": -3,
        "C": -3,
        "U": F(3, 2),
        "E": F(3, 2),
        "W": F(3, 2),
        "A": F(3, 2),
        "T": F(3, 2),
        "L": F(-3, 2),
    }
    total = Counter()
    for key in (*checks, "112112", "112122"):
        row = tuple(map(int, key))
        signed, unsigned = profile(row)
        if key in checks:
            assert signed == Counter(checks[key])
        else:
            total.update(unsigned)
        delta = wrong(row[3:]) - wrong(row[:3])
        assert sum(scores[x] * n for x, n in signed.items()) == 54 * delta
        assert sum(scores[x] ** 2 * n for x, n in unsigned.items()) == 162
    assert total == Counter(E=72, U=24, B=6, C=6)

    # On each crossed minority row, the forced score has mean u_ij-v_ij.
    for kind in ("dense", "cyclic"):
        arms = design(kind)
        for i, j in COORDS:
            row = tuple(int(t not in (i, 3 + j)) for t in range(6))
            value = 0
            for arm, w in arms.items():
                sign, _, _ = decode(arm)
                a, b, z = votes(row, arm)[::sign]
                level = -3 if a == b else (F(3, 2) if z else F(-3, 2))
                value += w * sign * level
            u = tuple(x for x in OLD if x != i) + (3 + j,)
            v = (i,) + tuple(x for x in NEW if x != 3 + j)
            assert value == 3 * (arms.get(u, 0) - arms.get(v, 0))
    print("Checked seven tight symmetrized rows and the crossed minority equations.")


def check_excess_scores(rows):
    """Verify harm estimation with and without a release control."""
    profiles = set()
    for kind in ("dense", "cyclic"):
        arms = design(kind)
        for row in rows:
            # Endpoint handoffs supply three pairs, mixed handoffs supply one.
            failed = [side for side in (row[:3], row[3:]) if not release(side)]
            endpoint_pairs = [pair for side in failed for pair in combinations(side, 2)]
            errors = sum(wrong(x) for x in (row[:3], row[3:]))
            auto, missed = 0, 0
            difference = 3 * sum(wrong(pair) for pair in endpoint_pairs)
            split = 3 * sum(not release(pair) for pair in endpoint_pairs)
            for j, mass in arms.items():
                seq = votes(row, j)
                if release(seq):
                    auto += mass
                    missed += mass * wrong(seq)
                else:
                    same_side = seq[:: decode(j)[0]][:2]
                    difference -= mass * wrong(same_side)
                    split -= mass * (not release(same_side))
            assert difference == missed - 9 * errors and split == 0
            profiles.add((len(failed), errors, auto, missed))
    grid = {F(i, 100) for i in range(1, 100)} | {F(9, 11), F(1, 3)}
    for m in grid:
        e = 1 - m
        for zero in (True, False):
            # Endpoint and mixed scores, including constants on releases.
            z = m / (3 - m) if zero else m / 3
            center = F(0) if zero else z
            split_value = -z if zero else F(0)
            endpoint_stats = [
                F(0),
                split_value,
                (1 + 2 * split_value) / 3,
                2 * split_value / 3,
            ]
            mixed_stats = [F(0), F(1), split_value]
            scores = [m * (x - center) / e for x in endpoint_stats]
            scores.extend(center - x for x in mixed_stats)
            assert max(scores) == z
            if m <= F(3, 4):
                assert min(scores) == center - 1
            z = 2 * m / (9 - 2 * m) if zero else 2 * m / 9
            center = F(0) if zero else z
            pure_control = -m * center / e
            scores = [center, pure_control]
            for h, endpoint_errors, auto, missed in profiles:
                pure_release = e * (1 - F(h, 2))
                mixed_release = m * F(auto, 18)
                q = 1 - pure_release - mixed_release
                f = m * F(missed - 9 * endpoint_errors, 18)
                r = pure_control * pure_release + center * mixed_release
                if q:
                    scores.append((f - r) / q)
                else:
                    assert f == r == 0
            assert max(scores) == z
            if zero or m <= F(9, 11):
                assert min(scores) == center - 1
    print(
        "Excess-score checks", len(profiles), "profiles at", len(grid), "mixed shares"
    )


def check_adaptation():
    for k in range(1001):
        q = F(k, 1000)
        harm = q * ((1 - q) / 3 + q / 6) / 9
        second = (1 - q) * 3 + q * (6 - q * F(9, 5))
        assert F(1, 54) - harm == (1 - q) ** 2 / 54
        assert F(17, 4) - second == F(9, 5) * (q - F(5, 6)) ** 2
    print("Adaptive two-arrival blocks: harm ≤ 1/54, variance coefficient ≤ 17/2.")


def check_larger_panels():
    for k in range(3, 27):
        # Conditional on a fixed number i of old voters.
        for i in range(1, k):
            assert i * (k - i) >= k - 1
            assert (i * (k - i) == k - 1) == (i in (1, k - 1))
            assert comb(k - 1, i) * k == comb(k, i) * (k - i)
        u = [[cyclic(i, j, k) for j in range(k)] for i in range(k)]
        assert all(sum(line) == k for line in u)
        assert all(sum(line) == k for line in zip(*u, strict=True))
        mixed = sum(1 + int(w == 1) for line in u for w in line)
        assert mixed == k * k + k * (k % 2)
        for i, j in product(range(k), repeat=2):
            align = sum(u[i][t] for t in range(k) if t != j) + sum(
                2 - u[t][j] for t in range(k) if t != i
            )
            assert align == 2 * (k - 1)
    print("Balanced minimal supports checked for k=3 through 26.")


def main():
    rows = list(canonical())
    assert len(rows) == 3263
    print("Canonical rows including invalid votes", len(rows))
    check_witness()
    check_rows(rows)
    check_support()
    check_special_supports(rows)
    check_scores(rows)
    check_completion(rows)
    check_forcing_rows()
    check_excess_scores(rows)
    check_adaptation()
    check_larger_panels()


if __name__ == "__main__":
    main()
