"""Exact finite-state and binomial checks for minimax_referee.md. No data inputs."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product

INVALID = -1
PANELS = list(combinations(range(6), 3))
SUBSETS = [s for k in range(1, 4) for s in combinations(range(6), k)]
ORDER = list(permutations(range(3)))


def release(votes):
    return votes[0] != INVALID and len(set(votes)) == 1


def outcome(votes, truth, panel):
    xs = tuple(votes[i] for i in panel)
    return xs, None if release(xs) else truth


def target(votes, truth):
    def wrong(xs):
        return int(release(xs) and xs[0] != truth)

    return wrong(votes[3:]) - wrong(votes[:3])


def panel_spec(panel):
    a = [i for i in panel if i < 3]
    b = [i for i in panel if i >= 3]
    sign, major, other = (1, a, b) if len(a) >= 2 else (-1, b, a)
    if not other:
        return sign, 3, True, panel
    i, j = major
    if (j - i) % 3 != 1:
        i, j = j, i
    k = other[0]
    return sign, 1, i % 3 == k % 3, (i, j, k)


SPECS = {panel: panel_spec(panel) for panel in PANELS}


def scores(panel, obs):
    """Return the averaged and cyclic centered scores using only the observation."""
    xs, truth = obs
    sign, weight, _, roles = SPECS[panel]
    if truth is None:
        return -sign, -sign

    def f(x, y):
        return int(x == y and x not in (truth, INVALID))

    if weight == 3:
        w = sum(f(x, y) for x, y in combinations(xs, 2))
        return (sign * (2 * w - 1),) * 2
    assigned = dict(zip(panel, xs, strict=True))
    x, y, z = (assigned[i] for i in roles)
    gx, gy = int(x != truth or z != truth), int(y != truth or z != truth)
    avg = sign * (gx + gy - 2 * f(x, y) - 1)
    cyclic = sign * (2 * (gx - f(x, y)) - 1)
    if not release((x, y)) and x != truth:
        assert cyclic == sign  # The singleton need not be queried in this case.
    return avg, cyclic


def states(xs=(), max_wrong=0):
    """All equality patterns, fixing invalid and truth and naming errors in order."""
    if len(xs) == 6:
        yield xs
        return
    for x in range(INVALID, max_wrong + 2):
        yield from states(xs + (x,), max(max_wrong, x))


def verify_identities():
    assert sum(spec[2] for spec in SPECS.values()) == 8
    count = 0
    for votes in states():
        count += 1
        avg20 = cyclic20 = cyclic8 = 0
        for panel, (_, weight, selected, _) in SPECS.items():
            avg, cyclic = scores(panel, outcome(votes, 0, panel))
            assert abs(avg) <= 1 and abs(cyclic) == 1
            avg20 += weight * avg
            cyclic20 += weight * cyclic
            cyclic8 += selected * cyclic
        d = target(votes, 0)
        assert avg20 == cyclic20 == 18 * d and cyclic8 == 6 * d
    assert count == 3263
    print(f"Verified all {count} equality patterns, including invalid votes.")


def submodel():
    rows = (
        ((0, 0, 0), (1, 1, 1), 3, 1),
        ((1, 1, 1), (1, 1, 2), 1, -3),
        ((1, 1, 1), (1, 2, 2), 2, -3),
        ((1, 1, 2), (1, 1, 2), 3, 0),
    )
    for a, b, mass, s in rows:
        for labels, left, right in product(ORDER, repeat=3):
            xs = tuple(labels[a[i]] for i in left)
            ys = tuple(labels[b[i]] for i in right)
            yield xs + ys, labels[0], mass, mass * s
            yield ys + xs, labels[0], mass, -mass * s


def verify_submodel():
    rows = list(submodel())
    total = sum(m for _, _, m, _ in rows)
    assert sum(q for _, _, _, q in rows) == 0
    assert sum(m * target(v, t) for v, t, m, _ in rows) == 0
    assert sum(q * target(v, t) for v, t, _, q in rows) * 3 == 4 * total
    for panel in SUBSETS:
        cells = defaultdict(lambda: [0, 0])
        for v, t, mass, deriv in rows:
            cell = cells[outcome(v, t, panel)]
            cell[0] += mass
            cell[1] += deriv
        info = Fraction(0)
        for obs, (m, q) in cells.items():
            assert abs(q) <= m
            info += Fraction(q * q, m * total)
            if len(panel) == 3:
                avg, cyclic = scores(panel, obs)
                assert avg == cyclic and q == m * avg and abs(q) == m
        if len(panel) == 3:
            assert info == 1
        elif len(panel) == 2:
            same = panel[0] // 3 == panel[1] // 3
            assert info == Fraction(1, 2 if same else 3)
        else:
            assert info == 0
    print(f"Verified signed likelihoods and information on all {len(SUBSETS)} subsets.")


def verify_matchings():
    # x[i] is the B singleton for the A pair omitting i. Similarly y[j].
    patterns = list(product(range(3), repeat=3))
    counts = Counter()
    for x, y in product(patterns, repeat=2):
        count = sum(
            all(x[i] != j and y[j] != i for i, j in enumerate(matching))
            for matching in ORDER
        )
        counts[count] += 1
    assert counts == {0: 387, 1: 300, 2: 42}
    print(
        "Eight-arm supports with 0, 1, 2 perfect matchings:",
        dict(sorted(counts.items())),
    )


def weights(n, p):
    """Integer lower bounds for mode-relative weights, with bounded total error."""
    a = p.numerator
    b = p.denominator - a
    mode = (n + 1) * a // (a + b)
    w = {mode: 10**40}
    for j in range(mode, n):
        z = w[j] * (n - j) * a // ((j + 1) * b)
        if not z:
            break
        w[j + 1] = z
    for j in range(mode, 0, -1):
        z = w[j] * j * b // ((n - j + 1) * a)
        if not z:
            break
        w[j - 1] = z
    # Every outward recurrence ratio is <= 1, so each weight, even a
    # truncated one, lies within n units above the recursively floored value.
    return w, sum(w.values()), n * (n + 1)


def tail_and_atom(data, k):
    w, total, error = data

    def bounds(z):
        return Fraction(z, total + error), Fraction(z + error, total)

    return bounds(sum(z for j, z in w.items() if j > k)), bounds(w[k])


def cutoff(n):
    null = weights(n, Fraction(1, 2))
    w, total, _ = null
    above = 0
    for k in range(max(w), -1, -1):
        if 40 * (above + w[k]) >= total:
            break
        above += w[k]
    (tl, tu), (bl, bu) = tail_and_atom(null, k)
    alpha = Fraction(1, 40)
    low, high = (alpha - tu) / bu, (alpha - tl) / bl
    assert 0 < low <= high < 1 and 2 * k > n
    return k, low, high


def gate(n, delta):
    k, low, high = cutoff(n)

    def reject(change):
        p = Fraction(1, 2) + Fraction(3, 8) * change
        (tl, tu), (bl, bu) = tail_and_atom(weights(n, p), k)
        return tl + low * bl, tu + high * bu

    power = reject(delta)
    wrong = reject(-delta)
    for lo, hi in ((low, high), power, wrong):
        assert 0 <= hi - lo < Fraction(1, 10**23)
    print(
        f"n={n:6d}  k={k:6d}  rho={float(low):.12f}  "
        f"power={float(power[0]):.12f}  wrong={float(wrong[0]):.9g}"
    )
    return power


def verify_gate():
    for rate, n in ((5, 558141), (10, 139534), (20, 34883)):
        delta = Fraction(rate, 1000)
        below = gate(n - 1, delta)
        above = gate(n, delta)
        assert below[1] < Fraction(4, 5) < above[0]
    # The first nonrandomized equal-tail crossing need not be monotone in n.
    for n in range(139534, 139671):
        k, _, _ = cutoff(n)
        (lo, hi), _ = tail_and_atom(weights(n, Fraction(403, 800)), k)
        if n < 139670:
            assert hi < Fraction(4, 5)
        else:
            assert lo > Fraction(4, 5)
        if n in (139534, 139670):
            print(f"Nonrandomized n={n}  K>{k}  power={float(lo):.12f}")


if __name__ == "__main__":
    verify_identities()
    verify_submodel()
    verify_matchings()
    verify_gate()
