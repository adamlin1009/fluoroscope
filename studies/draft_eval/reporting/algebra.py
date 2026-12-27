"""Post-outcome explanation of the original controlled curve.

This is a deterministic identity for three binary readers. It is not a new
experiment or a new endpoint. Verify against all three-reader response laws,
the published mechanism partitions and all original evaluation points.
"""

from fractions import Fraction as F
from itertools import product
from math import isclose

from public_check import ensure, read, HERE


def contribution(grid, truth):
    """Predict coefficients from the two potential verdicts of each reader."""
    sign = 1
    changed = 0
    for no, yes in grid:
        if no == yes:
            sign *= 1 if no == truth else -1
        else:
            changed += 1
            sign *= 1 if yes else -1
    return (sign if changed == 2 else 0, sign if changed == 3 else 0)


def rule(p, a, b, n=1):
    return p * (1 - p) * (a + (1 - 2 * p) * b) / n


def enumerate_errors(grid, y, p):
    effect = F(0)
    for errors in product((0, 1), repeat=3):
        verdict = int(sum(row[y ^ bit] for row, bit in zip(grid, errors, strict=True)) >= 2)
        k = sum(errors)
        independent = p**k * (1 - p) ** (3 - k)
        shared = p if k == 3 else 1 - p if k == 0 else 0
        effect += (independent - shared) * int(verdict == y)
    return effect


def exhaustive(rates):
    checked = 0
    for rows in product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=3):
        for y in (0, 1):
            a, b = contribution(rows, y)
            for p in rates:
                ensure(rule(p, a, b) == enumerate_errors(rows, y, p), "Incorrect advice identity")
                checked += 1
    return checked


def coefficients(table):
    driver = table["drivers"]["groups"]
    a = b = 0
    for name, z in driver.items():
        if name.startswith("two/"):
            _, movement, _, stable = name.split("/")
            a += z["n"] * (1 if (movement == "aligned") == (stable == "right") else -1)
    types = table["by_direction"]
    for m in range(4):
        b += (-1) ** m * types[f"{3 - m}F{m}R"]["matched"]["n"]
    n = table["complete"]
    ensure(n == sum(z["n"] for z in driver.values()), "Missing response class")
    for point in table["curve"]:
        p = F(str(point["p"]))
        expected = point["complete_gain"]["gain_pp"]
        ensure(
            isclose(float(100 * rule(p, a, b, n)), expected, abs_tol=1e-10, rel_tol=0),
            "Published curve differs",
        )
    return dict(n=n, A=a, B=b)


def fill_check(data):
    """Add observed complete sixths to each extreme of the missing grids."""
    independent = read(HERE / "results/independent.json")
    results = read(HERE / "results/summary.json")
    for task, x in data.items():
        audit = independent[task]
        ensure(
            results["tasks"][task] == audit["aggregate_sha256"] and audit["verified_fields"] == 207,
            "External recount",
        )
        counts = audit["incomplete_grid_bounds_sixths"]
        totals = [sum(int(k) * n for k, n in x["natural"]["histogram"].items())] * 2
        for key, count in counts.items():
            lo, hi = map(int, key.split(","))
            ensure(-2 <= lo <= hi <= 2 and count > 0, "Invalid support")
            totals[0] += lo * count
            totals[1] += hi * count
        ensure(sum(counts.values()) + x["primary"]["complete"] == x["n"], "Missing groups")
        for v, target in zip(
            totals, x["reference"]["all_item_binary_completion_bounds_pp"], strict=True
        ):
            ensure(
                isclose(v * 100 / (6 * x["n"]), target, abs_tol=1e-10, rel_tol=0),
                "Wrong fill bound",
            )
    return independent


def control(data):
    rates = {tuple(F(str(p["p"])) for p in x["advice"]["curve"]) for x in data.values()}
    ensure(len(rates) == 1 and len(next(iter(rates))) == 7, "Inconsistent design")
    return dict(
        exact_checks=exhaustive(next(iter(rates))),
        coefficients={t: coefficients(x["advice"]) for t, x in data.items()},
    )
