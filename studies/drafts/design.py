"""Independent algebraic checks and label-free pilot planning."""

import math
from itertools import product
from statistics import NormalDist

from common import CAP

Z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.80)


def majority(a, b, c):
    # Probability for independent Bernoulli votes, also valid for binary values.
    return a * b + a * c + b * c - 2 * a * b * c


def counts(grid):
    """No permutations. Use inclusion-exclusion to count triples with distinct slots."""
    a, b, c = grid
    A, B, C = map(sum, grid)
    ab, ac, bc = [
        sum(i * j for i, j in zip(r, t, strict=True)) for r, t in [(a, b), (a, c), (b, c)]
    ]
    abc = sum(u * v * w for u, v, w in zip(a, b, c, strict=True))
    tri = A * B * C - ab * C - ac * B - bc * A + 2 * abc
    pairs = A * B - ab + A * C - ac + B * C - bc
    return ab + ac + bc - 2 * abc, pairs - 2 * tri


def shift6(grid):
    shared, unique = counts(grid)
    return unique - 2 * shared


def controlled(response, y, p):
    """Assume a binary complete 3 by 2 response grid. No error-pattern enumeration."""
    good = [int(row[y] == y) for row in response]
    bad = [int(row[1 - y] == y) for row in response]
    accuracy = [a * (1 - p) + b * p for a, b in zip(good, bad, strict=True)]
    return (1 - p) * majority(*good) + p * majority(*bad), majority(*accuracy)


def completion(grid):
    holes = [(i, j) for i in range(3) for j in range(3) if grid[i][j] is None]
    if not holes:
        return shift6(grid), shift6(grid)
    temp = [list(row) for row in grid]
    vals = []
    for changes in product((0, 1), repeat=len(holes)):
        for (i, j), x in zip(holes, changes, strict=True):
            temp[i][j] = x
        vals.append(shift6(temp))
    return min(vals), max(vals)


def valid(rows):
    if any(set(r) != {"id", "group", "votes"} for r in rows):
        raise ValueError("Strict planning projection required")
    for key in ("id", "group"):
        if len(rows) != len({r[key] for r in rows if type(r[key]) is str and r[key].strip()}):
            raise ValueError("One unique nonempty identifier and group per row")
    for r in rows:
        m = r["votes"]
        if (
            len(m) != 3
            or any(len(row) != 3 for row in m)
            or any(
                x is not None and (type(x) is not int or x not in (0, 1)) for row in m for x in row
            )
        ):
            raise ValueError("Invalid ballot grid")


def planning(rows):
    valid(rows)
    n = len(rows)
    maxima = []
    complete = 0
    nonzero = 0
    varying = [0] * 4
    for r in rows:
        grid = r["votes"]
        lo, hi = completion(grid)
        maxima.append(max(abs(lo), abs(hi)))
        if not any(None in row for row in grid):
            complete += 1
            varying[sum(len(set(row)) > 1 for row in grid)] += 1
            nonzero += int(bool(hi))
    u = min(1 / 9, sum(v * v for v in maxima) / (36 * n) + math.sqrt(math.log(20) / (2 * n)) / 9)
    request = max(1200, 100 * math.ceil(Z * Z * u / 0.01**2 / 100))
    size = min(request, CAP)
    return {
        "groups": n,
        "complete": complete,
        "nonzero_complete": nonzero,
        "varying_readers": varying,
        "at_least_two": sum(varying[2:]),
        "pilot_absolute_effect_ceiling_pp": 100 * sum(maxima) / (6 * n),
        "pilot_rms_upper": math.sqrt(u),
        "requested_fresh_groups": request,
        "planned_after_cap": size,
        "capped": request > size,
        "approx_mde_pp_at_plan": 100 * Z * math.sqrt(u / size),
        "approx_mde_pp_at_pilot_completeness": 100
        * Z
        * math.sqrt(u / max(1, math.floor(size * complete / n))),
    }


def check_reference(rows, actual):
    expected = planning(rows)
    for k, x in actual.items():
        if k == "qualification":
            continue
        if k not in expected or not math.isclose(expected[k], x, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Independent plan mismatch for {k}")
    return expected
