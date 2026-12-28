"""Illustration of fixed estimators under two development laws, no test fitting."""

import argparse
import csv

import numpy as np
from scipy.stats import norm

from .comparators import paired_data
from .design import COST_VOTE, plans
from .exact import exact_operating
from .planning import GATE_Z, config, development, tilt
from .run import RESULTS, save, verify_aggregate

DEST = RESULTS / "curves"
DISPLAY = ("bridge", "pairs_fit", "iid_lean", "iid_paired")


def loads(bank, cfg, key, weights):
    """Expected charges in the *tilted* population. No partial service is free."""
    method = key.removeprefix("iid_")
    if method == "paired":
        category = paired_data(bank)[-1]
        return 6.0, float(weights @ (category != 0)), float(weights @ (category == 3))
    plan = plans(cfg)[method]
    rates = [weights @ (bank.actions(roles) < 0) for roles in plan.arms]
    return plan.expected_calls, float(plan.p @ np.array(rates)), 0.0


def assess(r, n):
    """Exact iid or large-sample planning law at the original cutoffs."""
    key = r["design"]
    d = float(r["delta"])
    if key.startswith("iid_"):
        q = float(r["activity"])
        return exact_operating(n, d, q, key[4:])
    z = abs(d) * np.sqrt(n / float(r["coefficient"]))
    ok = float(norm.cdf(z - GATE_Z))
    err = float(norm.cdf(-z - GATE_Z))
    if d == 0:
        err += ok
        ok = 0.0
    return ok, err, max(0.0, 1 - ok - err)


def grids():
    lock = config()
    with (RESULTS / "simulations.csv").open() as f:
        sims = list(csv.DictReader(f))
    curves, observed = [], []
    for bank in development():
        for r in sims:
            if r["task"] != bank.task or r["design"] not in DISPLAY:
                continue
            d = float(r["delta"])
            if abs(d) not in (0.01, 0):
                continue
            method = r["design"]
            weights = tilt(bank.change(), d)
            v, h, extra = loads(bank, lock, method, weights)
            c = v * COST_VOTE + h
            kind = "exact" if method.startswith("iid_") else "normal"
            meta = {"task": bank.task, "design": method, "delta": d, "assumption": kind}
            n0 = int(r["n"])
            ok, err, undecided = assess(r, n0)
            if kind == "exact":
                np.testing.assert_allclose(
                    [ok, err, undecided],
                    [
                        float(r["exact_" + col])
                        for col in ("decisive", "wrong", "undecided")
                    ],
                    rtol=0,
                    atol=5e-10,
                )
            observed.append(
                dict(
                    **meta,
                    n=n0,
                    calls=v * n0,
                    labels=h * n0,
                    extra=extra * n0,
                    units=c * n0,
                    planned_ok=ok,
                    planned_wrong=err,
                    planned_inconclusive=undecided,
                    simulated_ok=float(r["decisive"]),
                    simulated_wrong=float(r["wrong"]),
                    simulated_inconclusive=float(r["undecided"]),
                )
            )
            for cost, unit, low, high in (
                ("calls", v, 4000, 700000),
                ("price", c, 500, 130000),
            ):
                for b in np.rint(np.geomspace(low, high, 41)).astype(int):
                    n = int(np.floor(b / unit))
                    ok, err, undecided = assess(r, n)
                    curves.append(
                        dict(
                            **meta,
                            basis=cost,
                            budget=int(b),
                            n=n,
                            calls=v * n,
                            labels=h * n,
                            extra=extra * n,
                            units=c * n,
                            correct=ok,
                            wrong=err,
                            inconclusive=undecided,
                        )
                    )
    if len(observed) != 24 or len(curves) != 24 * 82:
        raise ArithmeticError("missing law")
    return {"points": curves, "horizons": observed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--aggregates", action="store_true")
    args = parser.parse_args()
    if args.aggregates:
        verify_aggregate(DEST)
    else:
        save(grids(), DEST, args.check)
