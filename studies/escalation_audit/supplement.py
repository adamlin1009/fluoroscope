"""EA1 exploratory experiments. All pilot and turnover results already known."""

import argparse
import time
from collections import defaultdict

import numpy as np
from scipy.stats import binom

from .bank import OUT, archive, public
from .completion import compare_four, controls, exact_cost, exposure_bound, post
from .design import plans, split_integer
from .feedback import NEW, OLD
from .group_sign import SEED, anchor, calibrate, simulate, witness
from .outcomes import resample
from .planning import config, development
from .profiles import service
from .randomization import finite_variance
from .reviews.completion_referee import certificate
from .run import MAIN, RESULTS, save, verify_aggregate

DEST = RESULTS / "extension"
CAPS = (0.1, 1 / 3, 0.5, 0.75, 1.0)


def exposed(c):
    r = exposure_bound(c)
    m, a, b, w, v = certificate(c)
    return {
        **r,
        "m_complete": m,
        "endpoint_control": a,
        "mixed_control": b,
        "conflict_law": w,
        "complete": v,
        "best_amplitude": max(1 / c, 4 / 3),
    }


def dense(bank, cfg):
    p = plans(cfg)["eight"]
    scores = service(bank, p).value
    ns = split_integer(bank.g, np.array(p.p))
    centers = np.array([-1 / 6 if a[0] in OLD else 1 / 6 for a in p.arms])
    if abs(centers.sum()) > 1e-10:
        raise ValueError("uncancelled offset")

    def sd(v):
        return np.sqrt(finite_variance(bank.scaled(v.T).T, ns))

    return {
        "original": sd(scores),
        "remove_known": sd(scores - centers[:, None]),
        "max_group": int(np.bincount(bank.group).max()),
    }


def lower_tail(banks, cfg):
    """Pooled full-information estimate and quantile simulation error."""
    assert tuple(b.task for b in banks) == MAIN
    point = np.mean([b.change().mean() for b in banks])
    se = (
        np.sqrt(
            sum(
                b.scaled(b.change() - b.change().mean()).var(ddof=1) / b.g
                for b in banks
            )
        )
        / 3
    )
    for reps, seed in [
        (cfg["bootstrap_reps"], cfg["bootstrap_seed"] + 2),
        (50000, 732500),
    ]:
        r = np.mean(
            [
                resample(b, {"d": b.change()}, seed + i, reps)["d"][1]
                for i, b in enumerate(banks)
            ],
            axis=0,
        )
        lo, hi = np.quantile(r, [0.025, 0.975])
        # Order-statistic Monte Carlo interval for the bootstrap quantile.
        a, d = binom.ppf([0.025, 0.975], reps, 0.025).astype(int)
        x = np.sort(r)
        yield {
            "reps": reps,
            "seed": seed,
            "estimate": point,
            "analytic_se": se,
            "low": lo,
            "high": hi,
            "order_lower": a,
            "order_upper": d + 1,
            "mc_lower": x[a - 1],
            "mc_upper": x[d],
            "nonpositive": (r <= 0).mean(),
        }


def common(bank, seed):
    a, z = exact_cost(bank, shared=True)
    row = simulate(
        bank,
        a["policy"],
        bank.change(bank.shared_new),
        [0.5, 0.5],
        z,
        z,
        2,
        seed,
        calls=a["expected_calls"],
        labels=a["review"],
        conflict_buys=0.0,
    )
    return a, row


def comparisons(bank, cfg, seed):
    lottery = [exact_cost(bank, random=r) for r in (False, True)]
    records = [row for row, _ in lottery]
    for alpha in CAPS:
        for fixed in (True, False):
            records.append(post(bank, alpha, fixed=fixed))
    records.extend([controls(bank), compare_four(bank)])
    return records, calibrate(bank, cfg, seed, lottery)


def opportunity(bank):
    """Strict lower and upper numbers of exceptional labels to certify a sign on a census."""
    a, b = bank.actions(OLD), bank.actions(NEW)
    d = bank.change()
    conflicts = (a >= 0) & (b >= 0) & (a != b)
    values = d[conflicts]
    k = len(values)
    sign = int(np.sign(d.sum()))
    margin = int(d[~conflicts].sum())
    # Give the oracle the right direction solely for measuring the range of costs.
    best = worst = None
    if sign:
        gain = 1 + values * sign
        start = margin * sign - k
        counts = [
            int(
                np.flatnonzero(
                    start + np.r_[0, np.cumsum(np.sort(gain)[::direction])] > 0
                )[0]
            )
            for direction in (-1, 1)
        ]
        best, worst = counts
    return {
        "inputs": bank.n,
        "known": margin,
        "unknown": k,
        "truth_signed": int(d.sum()),
        "best_order": best,
        "worst_order": worst,
        "labels_changed": int((a != b).sum()),
        "union_handoffs": int(((a < 0) | (b < 0)).sum()),
    }


def extension(skip_archive=False):
    start = time.monotonic()
    cfg = config()
    out = defaultdict(list)
    out["exposure"] = [
        exposed(a) for a in sorted({*CAPS, 9 / 17, *[i / 200 for i in range(1, 201)]})
    ]
    out["cluster_null"] = [witness()]
    mains = []

    def banks():
        yield from development()
        for scenario in ("turnover", "composition"):
            for t in OUT:
                yield public(t, scenario)
        if not skip_archive:
            yield from archive()

    for idx, bank in enumerate(banks()):
        print(f"{bank.roster} {bank.task} ({bank.g} sources)", flush=True)
        key = {"task": bank.task, "roster": bank.roster}
        seed = SEED + 20 * idx
        costs, tests = common(bank, seed + 16)
        out["completion"].append({**key, **costs})
        out["group_sign"].append({**key, **tests})
        if bank.roster == "archive":
            continue
        if bank.roster == "turnover" and bank.task in MAIN:
            mains.append(bank)
        out["anchoring"].append({**key, **anchor(bank)})
        out["certify"].append({**key, **opportunity(bank)})
        out["centering"].append({**key, **dense(bank, cfg)})
        costs, tests = comparisons(bank, cfg, seed)
        out["completion"].extend({**key, **row} for row in costs)
        out["group_sign"].extend({**key, **row} for row in tests)
    out["precision"] = list(lower_tail(mains, cfg))
    print(f"Extension elapsed {time.monotonic() - start:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--check", action="store_true")
    opt.add_argument("--public", action="store_true")
    opt.add_argument("--aggregates", action="store_true")
    args = parser.parse_args()
    if args.aggregates:
        verify_aggregate(DEST)
    else:
        save(
            extension(skip_archive=args.public),
            DEST,
            args.check or args.public,
            args.public,
        )
