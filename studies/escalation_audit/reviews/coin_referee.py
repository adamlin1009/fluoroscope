"""Independent checks of the fixed-batch half-retention tests. No input files."""

from itertools import product
from math import comb, exp, isclose, log, prod

from scipy.optimize import linprog

GRID = (0.02, 0.04, 0.08, 0.16, 0.32)


def tables(r, t):
    c = min(1.0, 2 * exp(-t * r))

    def side(s):
        y = 2 * exp(s * t * r) - c
        return [c ** (1 - a / r) * y ** (a / r) for a in range(r + 1)]

    return side(1), side(-1)


def close(x, y):
    return isclose(x, y, rel_tol=1e-9, abs_tol=1e-10)


def worst(values, points, p, n):
    """Maximize over joint count laws with the two required half-means."""
    a, b = zip(*points, strict=True)
    result = linprog(
        [-v for v in values],
        A_eq=[[1] * len(values), a, b],
        b_eq=[1, p / 2, n / 2],
        bounds=(0, None),
    )
    assert result.success
    return -result.fun


def check_marginals(t, u, w, p, n):
    c = u[0]
    points = list(product(range(p + 1), range(n + 1)))
    base = [u[a] * w[b] / c for a, b in points]
    improved = [u[a] - c + w[b] for a, b in points]
    assert all(0 <= x <= y + 1e-10 for x, y in zip(base, improved, strict=True))
    bound = (u[p] + w[n]) / 2
    assert close(worst(base, points, p, n), bound)
    assert close(worst(improved, points, p, n), bound)
    exact = exp(t * (p - n))
    assert bound <= exact + 1e-10
    sampled = 2 * exact - c
    assert sampled + 1e-10 >= improved[-1]
    assert close((sampled + c) / 2, exact)


def check_endpoint(r, t, u, w, rp, rn):
    """Counterfactual counts are used to check every constraint, never as data."""
    cells = {
        (p, n): 2 * exp(t * (p - n))
        for p, n in product(range(rp + 1), range(rn + 1))
        if p + n <= r
    }
    phi = {
        p: min(z - w[j] for (i, j), z in cells.items() if i == p) for p in range(rp + 1)
    }
    psi = {
        n: min(z - phi[i] for (i, j), z in cells.items() if j == n)
        for n in range(rn + 1)
    }
    tight = set()
    for (p, n), z in cells.items():
        assert phi[p] >= u[p] - 1e-10 and psi[n] >= w[n] - 1e-10
        assert phi[p] + psi[n] <= z + 1e-10
        if close(phi[p] + psi[n], z):
            tight.add((p, n))
    assert {p for p, _ in tight} == set(phi)
    assert {n for _, n in tight} == set(psi)
    return len(cells)


def check_all():
    counts = cells = 0
    for r in range(1, 7):
        for t in (*GRID, log(2) / r, log(3) / r):
            u, w = tables(r, t)
            for p in range(r + 1):
                for n in range(r + 1 - p):
                    check_marginals(t, u, w, p, n)
                    counts += 1
            cells += check_endpoint(r, t, u, w, r, r)
            for rp in range(r + 1):
                cells += check_endpoint(r, t, u, w, rp, r - rp)
    print(f"{2 * counts} joint-law optimizations, {cells} endpoint constraints")


def evidence(groups, k=0):
    """Each triple is the eligible size and the two retained counts."""
    total = 0.0
    for t in GRID:
        factors = []
        for r, a, b in groups:
            u, w = tables(r, t)
            factors.append(u[a] * w[b] / u[0])
        total += exp(-t * k) * prod(factors)
    return total / len(GRID)


def check_nulls():
    # Three positive and three negative sources. Retention tied within source.
    false = []
    for mask in product((0, 1), repeat=6):
        groups = [(16, 16 * x * (i < 3), 16 * x * (i >= 3)) for i, x in enumerate(mask)]
        pos = evidence(groups)
        neg = evidence([(r, b, a) for r, a, b in groups])
        if (pos >= 40) != (neg >= 40):
            false.append(mask)
    assert false == [(0, 0, 0, 1, 1, 1), (1, 1, 1, 0, 0, 0)]
    print(f"Independent {len(false) / 64:.4%}, quota {len(false) / comb(6, 3):.4%}")

    # Same fixed-batch clustered null as in the validation review.
    for mask in product((0, 1), repeat=8):
        # With one row of +1 each, and seven active rows in a size-eight source.
        groups = [(1, x, 0) for x in mask[:7]] + [(8, 0, 7 * mask[-1])]
        assert max(evidence(groups), evidence([(r, b, a) for r, a, b in groups])) < 40

    # A hidden negative on each conflicting pair cancels each positive sole release.
    hits = []
    for a in range(21):
        groups = [(1, 1, 0)] * a + [(1, 0, 0)] * (20 - a)
        assert evidence(groups, k=20) < 40
        assert evidence([(r, b, x) for r, x, b in groups]) < 40
        if evidence(groups) >= 40:
            hits.append(a)
    assert hits == list(range(10, 21))
    print(f"Unpenalized conflicts {sum(comb(20, a) for a in hits) / 2**20:.4%}")

    # Two rows of opposite signs. Each assignment reveals just one of the two.
    t = log(2)
    c = tables(2, t)[0][0]
    bad = sum(2 * exp(t * s) - c for s in (-1, 1)) / 2
    assert close(bad, 2)


if __name__ == "__main__":
    check_all()
    check_nulls()
