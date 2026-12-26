"""Estimate or bound review utility using only aggregate decisions and hint accuracy.

Columns index the actual hint (NO then YES). Rows are the two answers
F(NO), F(YES), in lexicographic order. No model or label files are read.
"""

from itertools import product

import numpy as np
from scipy.optimize import linprog

TYPES = ("no", "follow", "reverse", "yes")
ANSWERS = np.array(list(product(range(2), repeat=2)))
OVERRIDE = (ANSWERS != np.arange(2)).astype(float)
CELLS = tuple(f"{t}_given_{h}" for t in TYPES for h in ("no", "yes"))
DEVIATIONS = (0.0, 0.05, 0.1, 0.25, 1.0)
KEY = ("advice", "calibration", "rule")
TOL = 1e-8


def distribution(table, q):
    p = np.asarray(table, dtype=float)
    if (
        p.shape != (4, 2)
        or not np.isfinite(p).all()
        or p.min() < 0
        or abs(p.sum() - 1) > 1e-10
        or not 0.5 < q <= 1
    ):
        raise ValueError("Expected probability table and reliability in (0.5, 1]")
    return p


def audit(table, q):
    p = distribution(table, q)
    d = (p * OVERRIDE).sum()
    c = (p * OVERRIDE[:, ::-1]).sum()
    estimate = (2 * q * (1 - q) * (d + c) - d) / (2 * q - 1)
    # At most 1-q overrides can be rescues. At most q can be harmful.
    lower = d - 2 * min(d, q)
    upper = 2 * min(d, 1 - q) - d
    return {
        "q": q,
        "actual_override": d,
        "opposite_override": c,
        "estimate_pp": 100 * estimate,
        "implied_accuracy_pct": 100 * (q + estimate),
        "lower_pp": 100 * lower,
        "upper_pp": 100 * upper,
    }


def homogeneous_possible(p, q, balanced):
    """Invert the two-by-two symmetric hint channel separately for each type."""
    total = p.sum(axis=1)
    yes_truth = (p[:, 1] - (1 - q) * total) / (2 * q - 1)
    return (
        yes_truth.min() >= -TOL
        and (total - yes_truth).min() >= -TOL
        and (not balanced or abs(yes_truth.sum() - 0.5) <= TOL)
    )


def witness(p, q, x, delta, balanced):
    """Verify a proposed distribution without calling an optimizer."""
    x = np.asarray(x, dtype=float)
    if x.shape != p.shape or not np.isfinite(x).all():
        raise ValueError("Invalid correct-hint masses")
    if x.min() < -TOL or (p - x).min() < -TOL or abs(x.sum() - q) > TOL:
        raise ValueError("Failed observable constraints")
    # Truth h occurs with H=h correct and H=1-h incorrect.
    truth = x + (p - x)[:, ::-1]
    if balanced and abs(truth[:, 1].sum() - 0.5) > TOL:
        raise ValueError("Wrong truth prior")
    if (np.abs(x - q * truth) > delta * truth + TOL).any():
        raise ValueError("Failed conditional accuracy constraints")
    return float(100 * ((p - 2 * x) * OVERRIDE).sum())


def verify_optimum(fit, cost, p, inequalities, limits, equalities, rhs):
    """Verify a dual lower bound matching the feasible primal objective."""
    u = fit.ineqlin.marginals
    v = fit.eqlin.marginals
    low, high = fit.lower.marginals, fit.upper.marginals
    if u.max() > TOL or low.min() < -TOL or high.max() > TOL:
        raise ValueError("Infeasible dual signs")
    implied = np.asarray(inequalities).T @ u + np.asarray(equalities).T @ v + low + high
    dual = np.dot(limits, u) + np.dot(rhs, v) + np.dot(p.ravel(), high)
    if not np.allclose(cost, implied, rtol=0, atol=TOL) or not np.isclose(
        cost @ fit.x, dual, rtol=0, atol=TOL
    ):
        raise ValueError("Endpoint lacks a matching dual bound")


def bounds(table, q, delta, balanced=False):
    """Return sharp limits and endpoint assignments, or None if infeasible."""
    p = distribution(table, q)
    if not 0 <= delta <= 1:
        raise ValueError("Expected deviation in [0, 1]")
    # x[t,h] = P(type=t, H=h, Y=h), bounded by the observed cell mass.
    equalities = [np.ones(8)]
    rhs = [q]
    if balanced:
        equalities.append(np.tile([-1.0, 1.0], 4))
        rhs.append(0.5 - p[:, 0].sum())
    inequalities, limits = [], []
    basis = np.eye(8)
    for k, other in enumerate(p[:, ::-1].ravel()):
        row = basis[k] - basis[k ^ 1]
        for sign, value in ((-1, max(0, q - delta)), (1, min(1, q + delta))):
            inequalities.append(sign * (basis[k] - value * row))
            limits.append(sign * value * other)
    endpoints = []
    for direction in (-1, 1):
        fit = linprog(
            direction * OVERRIDE.ravel(),
            A_ub=inequalities,
            b_ub=limits,
            A_eq=equalities,
            b_eq=rhs,
            bounds=[(0, x) for x in p.ravel()],
            method="highs",
            options={
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
        if fit.status == 2 and not endpoints:
            return None
        if not fit.success:
            raise ValueError(f"Bound optimization failure: {fit.message}")
        verify_optimum(
            fit, direction * OVERRIDE.ravel(), p, inequalities, limits, equalities, rhs
        )
        x = fit.x.reshape(4, 2)
        endpoints.append((witness(p, q, x, delta, balanced), x))
    if endpoints[0][0] > endpoints[1][0] + TOL:
        raise ValueError("Reversed limits")
    return endpoints


def summarize(observations):
    """Accept just the eight masses, an accuracy and the three design labels."""
    audits, regions, examples = [], [], []
    seen = set()
    for row in observations:
        if set(row) != {*KEY, *CELLS, "q"}:
            raise ValueError("Unexpected fields in unlabeled record")
        key = {k: row[k] for k in KEY}
        identity = tuple(key.values())
        if identity in seen:
            raise ValueError("Duplicate policy")
        seen.add(identity)
        q = float(row["q"])
        p = np.array([float(row[c]) for c in CELLS]).reshape(4, 2)
        stats = audit(p, q)
        record = {**key, **stats}
        for balanced in (False, True):
            previous = None
            for delta in DEVIATIONS:
                result = bounds(p, q, delta, balanced)
                label = {**key, "balanced": int(balanced), "delta": delta}
                low, high = "", ""
                if result is not None:
                    (low, _), (high, _) = result
                    if previous is not None and (
                        low > previous[0] + TOL or high < previous[1] - TOL
                    ):
                        raise ValueError("Interval should expand as assumptions weaken")
                    previous = low, high
                    if (
                        delta == 0
                        and max(abs(x - stats["estimate_pp"]) for x in previous) > TOL
                    ):
                        raise ValueError("Counterfactual inversion differs from bounds")
                    if (
                        delta == 1
                        and not balanced
                        and max(
                            abs(low - stats["lower_pp"]), abs(high - stats["upper_pp"])
                        )
                        > TOL
                    ):
                        raise ValueError("Unrestricted bounds differ from formula")
                    for name, (gain, x) in zip(("lower", "upper"), result, strict=True):
                        examples.append(
                            {
                                **label,
                                "side": name,
                                "gain_pp": gain,
                                **dict(zip(CELLS, x.ravel(), strict=True)),
                            }
                        )
                elif (delta == 1 and not balanced) or previous is not None:
                    raise ValueError("Unexpected empty identified set")
                if delta == 0:
                    if homogeneous_possible(p, q, balanced) != (result is not None):
                        raise ValueError(
                            "Inversion and optimization disagree on feasibility"
                        )
                    field = "balanced_compatible" if balanced else "compatible"
                    record[field] = int(result is not None)
                regions.append(
                    {
                        **label,
                        "feasible": int(result is not None),
                        "lower_pp": low,
                        "upper_pp": high,
                    }
                )
        audits.append(record)
    if not audits:
        raise ValueError("No observations")
    return audits, regions, examples


def unlabeled(source, destination):
    """Compute the three public tables without any import of the study or its labels."""
    import csv

    with source.open() as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise ValueError("Missing or duplicate column headers")
        tables = summarize(reader)
    destination.mkdir(parents=True)
    for name, rows in zip(("estimates", "bounds", "witnesses"), tables, strict=True):
        with (destination / (name + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return len(tables[0]), sum(r["compatible"] == 0 for r in tables[0])


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    total, rejected = unlabeled(args.observed, args.out)
    print(f"Checked {total} summaries. Homogeneous errors incompatible in {rejected}.")
    print("Compatibility does not validate the assumption. Inspect bounds.csv.")
