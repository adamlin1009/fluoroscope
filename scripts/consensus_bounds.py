"""Post-result finite bounds over pairs of global order mixtures.

The points are (rate unanimous, rate of majority agreement) for four schedules.
Each uses both orientations with equal probability. Nothing here chooses a
deployment rule or calls a judge. Input is the frozen PandaLM development split.
"""

import argparse
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

import numpy as np
from consensus_check import ballot, source
from consensus_data import PANELS, write
from scipy.optimize import linprog

from fluoroscope.order_assignment import NAMES


def differences(u, m, eps):
    """Return (coverage drift, majority gap, weights) at all candidate optima.

    The difference polygon is the convex hull of pairwise differences. Its
    intersection with the drift strip can have new vertices on either edge.
    Include the central slice, where the joint objective changes slope.
    """
    k = len(u)
    unit = [tuple(F(i == j) for i in range(k)) for j in range(k)]
    pts = [
        (u[i] - u[j], m[i] - m[j], unit[i] + unit[j])
        for i, j in product(range(k), repeat=2)
    ]
    for point in pts:
        if abs(point[0]) <= eps:
            yield point
    for (x, y, a), (v, t, b) in combinations(pts, 2):
        for z in dict.fromkeys((F(0), -eps, eps)):
            if min(x, v) < z < max(x, v):
                p = (z - v) / (x - v)
                w = tuple(p * i + (1 - p) * j for i, j in zip(a, b, strict=True))
                yield z, p * y + (1 - p) * t, w


def dual(u, m, eps, joint):
    """Upper bound by the range of M + weight * U plus a drift penalty.

    The joint objective is bounded by any convex combination of changes
    in M and 2W. Weights outside [0,1] cost their distance times epsilon.
    For M alone the penalty starts at zero on both sides.
    """
    cap = F(int(joint))
    slopes = {F(0), cap} | {
        (y - t) / (v - x)
        for (x, y), (v, t) in combinations(zip(u, m, strict=True), 2)
        if x != v
    }

    def bound(weight):
        r = [y + weight * x for x, y in zip(u, m, strict=True)]
        return max(r) - min(r) + eps * max(-weight, weight - cap, F(0))

    return min((bound(weight), weight) for weight in slopes)


def linear_check(counts, eps, joint):
    """Independent numerical LP in the two original weights and a common gain."""
    n = counts[:, 0]
    u, m, w = [counts[:, i] / n for i in (2, 1, 3)]
    ident = np.eye(2).repeat(len(n), axis=1)
    lhs = [np.r_[u, -u, 0], np.r_[-u, u, 0], np.r_[-m, m, 1]]
    rhs = [float(eps), float(eps), 0]
    if joint:
        lhs.append(np.r_[-2 * w, 2 * w, 1])
        rhs.append(0)
    solution = linprog(
        np.r_[np.zeros(2 * len(n)), -1],
        A_ub=lhs,
        b_ub=rhs,
        A_eq=np.column_stack((ident, np.zeros(2))),
        b_eq=[1, 1],
        method="highs",
    )
    if not solution.success:
        raise ArithmeticError(solution.message)
    return -solution.fun


def limits(counts, eps):
    """Exact upper limits and achieving mixtures at any allowed consensus rate."""
    eps = F(eps)
    a = np.asarray(counts)
    if a.shape != (4, 4) or a.dtype.kind not in "iu" or (a < 0).any():
        raise ValueError("Expected four schedules of nonnegative integer counts")
    total = int(a[0, 0])
    if not total or (a[:, 0] != total).any() or not F(0) <= eps <= F(1):
        raise ValueError("Use a common positive denominator and a valid tolerance")
    u, m, w = [[F(int(v), total) for v in a[:, i]] for i in (2, 1, 3)]
    if len({y + x - 2 * z for x, y, z in zip(u, m, w, strict=True)}) != 1:
        raise ValueError("Individual agreement sum changed")
    if any(z > x or x - z > y or y + z > 1 for x, y, z in zip(u, m, w, strict=True)):
        raise ValueError("Invalid response counts")
    points = list(differences(u, m, eps))
    for joint in (False, True):
        bound, weight = dual(u, m, eps, joint)

        def score(row, use_joint=joint):
            x, y, _ = row
            return min(y, y + x) if use_joint else y

        du, dm, v = opt = max(points, key=score)
        p, q = v[:4], v[4:]
        if sum(p) != 1 or sum(q) != 1 or min(v) < 0 or abs(du) > eps:
            raise ArithmeticError("Invalid feasible weights")
        left, right = [
            tuple(
                sum(t * r for t, r in zip(mix, column, strict=True))
                for column in (u, m, w)
            )
            for mix in (p, q)
        ]
        if (left[0] - right[0], left[1] - right[1], 2 * (left[2] - right[2])) != (
            du,
            dm,
            dm + du,
        ):
            raise ArithmeticError("Counts disagree with the identity")
        if (
            bound != score(opt)
            or abs(float(score(opt)) - linear_check(a, eps, joint)) > 1e-9
        ):
            raise ArithmeticError("Optimization checks disagree")
        yield {
            "objective": "joint" if joint else "majority",
            "tolerance": str(eps),
            "bound": str(score(opt)),
            "gain_M": str(dm),
            "drift_U": str(du),
            "gain_W": str((dm + du) / 2),
            "unanimity_left": str(left[0]),
            "unanimity_right": str(right[0]),
            "left": " ".join(map(str, p)),
            "right": " ".join(map(str, q)),
            "dual_weight": str(weight),
        }


def run(cache, out):
    rows = []
    schedules = []
    for name, names in PANELS.items():
        eligible = [
            ballot(y, v)[:4]
            for pilot, ok, _, y, v in source(cache, names)
            if not pilot and ok and y in ("model_a", "model_b")
        ]
        a = np.sum(eligible, axis=0)
        for label, (n, m, u, w) in zip(NAMES, a, strict=True):
            schedules.append(
                {
                    "panel": name,
                    "schedule": label,
                    "orientations": n,
                    "majority_correct": m,
                    "unanimous": u,
                    "unanimous_wrong": w,
                }
            )
        for eps in (F(0), F(1, 400), F(1)):
            for result in limits(a, eps):
                rows.append({"panel": name, "n": len(eligible), **result})
                print(
                    name,
                    eps,
                    result["objective"],
                    result["bound"],
                    f"{100 * float(F(result['bound'])):.5f} pp",
                )
    write(out / "schedules.csv", schedules)
    write(out / "limits.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.cache, args.out)
