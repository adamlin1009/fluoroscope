"""Independent checks of the EA1 per-triple handoff frontier. No data files."""

from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from itertools import combinations, pairwise, permutations
from math import prod

D = Decimal
HALF = D("0.5")
ZERO = D(0)
ONE = D(1)


def canonical_rows(prefix=()):
    """Truth 0, invalid -1, other names numbered in order of first appearance."""
    if len(prefix) == 6:
        yield prefix
        return
    for name in range(-1, max((0, *prefix)) + 2):
        yield from canonical_rows((*prefix, name))


def release(votes):
    return votes[0] >= 0 and len(set(votes)) == 1


def pair(x, y):
    """0 equal correct, 1 equal wrong, 2 unequal or invalid."""
    return int(x != 0) if x == y and x >= 0 else 2


def side(x, z):
    """Return coefficients on (1, c, k) of 18 times endpoint + nine-arm mean."""
    pairs = tuple(combinations(x, 2))
    kinds = [pair(*votes) for votes in pairs]
    wrong, diff = (0, 0) if release(x) else (kinds.count(1), kinds.count(2))
    if not release(x):
        assert (wrong, diff) in {(1, 2), (0, 2), (0, 3)}
    result = [6 * wrong, 6 * diff, 0]
    for a, b in pairs:
        for c in z:
            if release((a, b, c)):
                continue
            same = pair(a, b)
            cross = [pair(a, c), pair(b, c)]
            twice_mixed = (
                cross.count(1) - 2 * (same == 1),
                -2 * (same == 2),
                cross.count(2),
            )
            if same == 2:
                assert twice_mixed in {(0, -2, 2), (0, -2, 1), (1, -2, 1)}
            else:
                assert twice_mixed in {(0, 0, 2), (-2, 0, 2)}
            for j, coefficient in enumerate(twice_mixed):
                result[j] += coefficient
    return result


def check_upper():
    count = 0
    for row in canonical_rows():
        old, new = row[:3], row[3:]
        difference = int(release(new) and new[0] != 0) - int(
            release(old) and old[0] != 0
        )
        coeff = tuple(
            a - b for a, b in zip(side(old, new), side(new, old), strict=True)
        )
        assert coeff == (18 * difference, 0, 0)
        for x, z, d in ((old, new, difference), (new, old, -difference)):
            mixed_h = sum(
                not release((a, b, y)) for a, b in combinations(x, 2) for y in z
            )
            assert 9 * d <= mixed_h + 3 * (not release(x))
        count += 1
    assert count == 3263
    return count


# Column order is the displayed and swapped orientations for B and C.
ORBITS = [
    ("112", "112"),
    ("111", "222"),
    ("000", "111"),
    ("111", "000"),
    ("000", "000"),
    ("111", "112"),
    ("112", "111"),
]

# Number of named cells, and probabilities multiplied by 9 in each orbit.
ENDPOINTS = {
    "release": (3, (0, 9, 9, 9, 9, 9, 0)),
    "split": (18, (9, 0, 0, 0, 0, 0, 9)),
}
MIXED = {
    "release": (3, (2, 0, 0, 0, 9, 6, 3)),
    "pair correct": (6, (0, 0, 9, 0, 0, 0, 0)),
    "single correct": (6, (0, 0, 0, 9, 0, 0, 0)),
    "same wrong": (6, (1, 9, 0, 0, 0, 3, 0)),
    "split": (12, (6, 0, 0, 0, 0, 0, 6)),
}


def classify(votes, truth, endpoint):
    if release(votes):
        return "release"
    a, b, c = votes
    if endpoint:
        assert truth not in votes and len(set(votes)) == 2
        return "split"
    if a != b:
        assert truth not in votes and c in (a, b)
        return "split"
    if a == truth:
        return "pair correct"
    return "single correct" if c == truth else "same wrong"


def check_lower():
    """Check every fully named signal, including its visible truth and order."""
    logs = defaultdict(lambda: defaultdict(Counter))
    for j, (old, new) in enumerate(ORBITS):
        for x in permutations(old):
            for z in permutations(new):
                for names in permutations(range(3)):
                    row = tuple(names[int(v)] for v in x + z)
                    for panel in combinations(range(6), 3):
                        votes = tuple(row[i] for i in panel)
                        truth = None if release(votes) else names[0]
                        logs[panel][votes, truth][j] += 1
    assert len(logs) == 20
    total = 0
    for panel, signals in logs.items():
        endpoint = panel[0] >= 3 or panel[-1] < 3
        reverse = panel[1] >= 3
        table = ENDPOINTS if endpoint else MIXED
        counts = Counter()
        for (votes, truth), row in signals.items():
            if reverse and not endpoint:
                votes = votes[1:] + votes[:1]
            group = classify(votes, truth, endpoint)
            counts[group] += 1
            n, expected = table[group]
            indices = (0, 1, 3, 2, 4, 6, 5) if reverse else range(7)
            for j, index in enumerate(indices):
                assert row[j] * n * 9 == 216 * expected[index]
        assert counts == {name: n for name, (n, _) in table.items()}
        total += len(signals)
    assert total == 636
    return total


def parameters(h, e):
    den = e / (1 - e) - 2 * e / 3 - e**2 / (9 * (1 - h))
    v = ((h / 4 - e / 6) / den).sqrt()
    t = e * v / (3 * (1 - h))
    c = D("0.75") - t / 2 - v
    a = (1 + 2 * c) / 3
    slope = a * (1 - 2 * e) - 2 * (1 - e) * (HALF**2 - v**2) / (3 * v)
    return v, t, c, a, slope


def solve(h):
    upper = min(h, HALF)
    if parameters(h, upper)[-1] >= 0 or h == D(5) / 6:
        return upper
    lo, hi = ZERO, upper
    for _ in range(200):
        mid = (lo + hi) / 2
        v, *_, slope = parameters(h, mid)
        if v > HALF or slope > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def transition():
    lo, hi = ZERO, HALF
    for _ in range(200):
        h = (lo + hi) / 2
        if parameters(h, h)[-1] > 0:
            lo = h
        else:
            hi = h
    return (lo + hi) / 2


def dot(a, b):
    return sum(map(prod, zip(a, b, strict=True)))


def lower_path(h, e, v):
    b = h - 2 * e * (1 + v) / 3
    masses = [e, 2 * e * v / 3 - e / 9, b / 2, b / 2, 1 - h - 2 * e / 9, 0, 0]
    drift = [0, 0, b / (4 * v), -b / (4 * v), 0, -e, e]
    return masses, drift


def check_point(cap):
    h = min(cap, D(5) / 6)
    e = solve(h)
    v, t, c, a, slope = parameters(h, e)
    tol = D("1e-48")
    assert D("0.25") <= v <= HALF + tol and ZERO < t <= HALF + tol
    assert -tol <= c <= a <= 1
    assert slope >= -tol and (e == h or abs(slope) < tol)
    p = a * (1 - e) / (a * (1 - e) + v)
    k = 4 * (a * (e * (1 - e)).sqrt() + v * (e / (1 - e)).sqrt()) ** 2
    for q in (ZERO, cap, e):
        endpoint = a**2 * (e**2 + q * (1 - 2 * e))
        mixed = (1 - cap) * t**2 + cap / 4 - 2 * q * (HALF**2 - v**2) / 3
        excess = 4 * (endpoint / p + mixed / (1 - p)) - k
        assert excess < tol * h
        if q == e:
            assert abs(excess) < tol * h
    masses, drift = lower_path(h, e, v)
    assert min(masses) >= -tol and abs(sum(masses) - 1) < tol
    dprime = dot(drift, [0, 0, 1, -1, 0, -1, 1])
    for table, handoff in [(ENDPOINTS, e), (MIXED, h)]:
        information = ZERO
        for name, (_, likelihood) in table.items():
            mass = dot(masses, likelihood) / 9
            derivative = dot(drift, likelihood) / 9
            if name == "release":
                assert abs(1 - mass - handoff) < tol
            assert mass > 0
            information += derivative**2 / mass
        assert abs(information - e / (1 - e)) < tol * h
        assert abs(dprime**2 / information - k) < tol * h
    return e, v, p, k


def check_scope():
    h = D("0.1")
    e, v, _, _ = check_point(h)
    masses, drift = lower_path(h, e, v)
    cells = defaultdict(Counter)
    for index, (old, _) in enumerate(ORBITS):
        for x, y in combinations(map(int, old), 2):
            cells[pair(x, y)][index] += 1
    info = ZERO
    for counts in cells.values():
        column = [counts[j] for j in range(len(ORBITS))]
        info += dot(drift, column) ** 2 / (3 * dot(masses, column))
    assert info > e / (1 - e)
    print(f"Extra labeled pair information: {info:.12f} vs {e / (1 - e):.12f}")
    h = HALF
    e, _, p, k = check_point(h)
    _, t, _, a, _ = parameters(h, e)
    prob = h * 20 / 18
    variance = p * (2 * e * a / p) ** 2 + (1 - p) * (
        prob / (1 - p) ** 2 + (1 - prob) * (2 * t / (1 - p)) ** 2
    )
    assert variance > k
    print(f"Mean-only cap variance: {variance:.12f} vs {k:.12f}")
    example = [old + (1, 1, 1) for old in sorted(set(permutations((1, 1, 2))))]
    example.append((0, 0, 0, 1, 1, 1))
    assert len(example) == 4
    for panel in combinations(range(6), 3):
        handoffs = sum(not release(tuple(row[i] for i in panel)) for row in example)
        assert handoffs <= 3
    for row in example:
        assert release(row[3:]) and row[3] != 0
        assert not release(row[:3]) or row[0] == 0


def main():
    print("Canonical full rows:", check_upper())
    print("Named triple signals:", check_lower())
    with localcontext() as ctx:
        ctx.prec = 90
        switch = transition()
        print(f"Breakpoint: {switch:.18f}")
        caps = {D(i) / 1000 for i in range(1, 1001)}
        caps.update([D("1e-24"), D(5) / 6])
        for special in (switch, HALF, D(5) / 6):
            caps.update(special + j * D("1e-22") for j in (-1, 0, 1))
        results = {cap: check_point(cap) for cap in sorted(caps)}
        values = [record[-1] for record in results.values()]
        assert all(x <= y + D("1e-48") for x, y in pairwise(values))
        print(f"Caps checked: {len(caps)}")
        print("h, e, v, p, K")
        for h in (D(".01"), D(".1"), switch, D(".4"), HALF, D(".75"), D(5) / 6, ONE):
            print(", ".join(f"{x:.12f}" for x in (h, *results[h])))
        check_scope()


if __name__ == "__main__":
    main()
