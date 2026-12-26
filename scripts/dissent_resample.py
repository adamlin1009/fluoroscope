"""Refit 25-label policies after paired group resampling of both item pools."""

import argparse
import math
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import read, write
from dissent_allocate import TASKS
from dissent_design import allocate, allocations, worst
from dissent_evaluate import differences
from dissent_source import DOC
from hh_evaluate import DRAWS
from hh_policy import PRIMARY, labels, panel
from hh_resample import blocks, resample
from hh_source import DOC as HH
from replay_vote_audit import agree
from reward_source import DOC as REWARD

SEEDS = dict(zip(TASKS, (95081, 95082, 95083), strict=True))
TAGS = (
    "eight_minus_four",
    "four_minus_single",
    "eight_minus_majority",
    "four_minus_majority",
    "single_minus_majority",
)


@cache
def risks(m, b):
    costs = [worst(m, n) for n in range(b + 1)]
    if any(costs[n + 1] >= costs[n] for n in range(0, b, 2)):
        raise ValueError("Expected improvement after each even count")
    return list(map(float, costs))


def budgets(m, b=PRIMARY):
    """Accelerated exact-design lookup for odd total budgets.

    If every group has room and adding a draw to an even count helps strictly,
    two even counts cannot minimize risk. Transfer a draw from a positive even
    count to the other. With two zeros, transfer two draws from the sole odd
    group only when the improvement is verified. Include those corners directly.
    Resolve near ties with rational arithmetic.
    """
    if b < 3 or b % 2 != 1 or m.ndim != 2 or m.shape[1] != 3 or (m < 0).any():
        raise ValueError("Need three sizes and an odd budget of at least 3")
    ids = np.flatnonzero((m > b).all(axis=1))
    result = np.zeros_like(m)
    exact = (m <= b).any(axis=1)
    if len(ids):
        sizes = m[ids]
        tbl = np.zeros((int(sizes.max()) + 1, b + 1))
        for k in np.unique(sizes).tolist():
            tbl[k] = risks(k, b)
        a, c, d = [tbl[x].T.copy() for x in sizes.T]
        plans = np.array(
            [
                t
                for t in allocations((b, b, b), b)
                if all(z % 2 for z in t) or t.count(0) == 2
            ]
        )
        best = np.full(len(ids), np.inf)
        chosen = np.zeros(len(ids), dtype=int)
        close = np.zeros(len(ids), dtype=bool)
        for k, (i, j, h) in enumerate(plans):
            cost = a[i] + c[j] + d[h]
            tie = np.abs(best - cost) < 1e-9
            better = cost < best
            close = np.where(better, tie, close | tie)
            best = np.minimum(cost, best)
            chosen[better] = k
        result[ids] = plans[chosen]
        exact[ids[close]] = True
    for j in np.flatnonzero(exact):
        result[j] = allocate(tuple(map(int, m[j])), b, "minimax")
    return result


def batch_choices(m, w, n):
    """Independent implementation with vectorized CDF cutoffs for many trios."""
    if (
        m.shape != w.shape
        or m.shape != n.shape
        or m.ndim != 2
        or m.shape[1] != 3
        or (w > m).any()
        or (n > m).any()
        or (w < 0).any()
        or (n < 0).any()
    ):
        raise ValueError("Invalid pilot")
    width = int(n.max()) + 1
    # Compute probabilities using a small table of binomial coefficients.
    choose = np.array(
        [[math.comb(r, k) for k in range(width)] for r in range(int(m.max()) + 1)],
        float,
    )
    x = np.arange(width)
    probs = []
    for j in range(3):
        h = n[:, j, None]
        u = w[:, j, None]
        k = m[:, j, None]
        p = choose[u, x] * choose[k - u, np.maximum(h - x, 0)] / choose[k, h]
        p[x > h] = 0
        probs.append(p)
    cdf = [np.hstack((np.zeros((len(m), 1)), p.cumsum(axis=1))) for p in probs]
    result = np.empty((len(m), 3, 3))
    for j in range(3):
        h = n[:, j, None]
        num = (2 * x - h) * m[:, j, None]
        num = np.where(h == 0, 0, num)
        den = np.maximum(h, 1)
        best = probs[j].copy()
        for k in range(3):
            if k == j:
                continue
            # Peer score <= score j for later seats. Strict < for earlier ones.
            nk, mk = n[:, k, None], m[:, k, None]
            upper = ((num + mk * den) * nk - int(k < j)) // (
                2 * np.maximum(mk, 1) * den
            ) + 1
            upper = np.where(nk == 0, (num >= int(k < j)).astype(int), upper)
            best *= np.take_along_axis(cdf[k], upper.clip(0, width), axis=1)
        result[:, j, 0] = ((probs[j] * ((num > 0) + 0.5 * (num == 0))).sum(axis=1)) * (
            m[:, j] > 0
        )
        result[:, j, 1] = (best * (num > 0)).sum(axis=1)
        result[:, j, 2] = best.sum(axis=1)
    agree(result[:, :, 2].sum(axis=1), 1)
    return result


def data(task):
    order = [r["model"] for r in read(REWARD / "selection/rank.csv")]
    path = DOC / "votes" if task == "summarize" else HH / "votes" / task
    names, pidx, x = panel(path, "pilot")
    y = labels(path, pidx, "pilot")
    ids = sorted(range(len(names)), key=lambda k: order.index(names[k]))
    cols = np.array(list(combinations(ids, 3)))
    other, eidx, v = panel(path, "evaluation")
    if names != other or not np.isin(x, [0, 1]).all():
        raise ValueError("Pilot data changed")
    z = labels(path, eidx, "evaluation")
    success = (x == y[:, None])[:, cols]
    dissent = success != (success.sum(axis=2, keepdims=True) >= 2)
    wins = dissent & success
    maj, gain = differences(v, z, cols)
    return {
        "pidx": pidx,
        "idx": eidx,
        "x": x,
        "y": y,
        "v": v,
        "z": z,
        "seats": cols,
        "order": order,
        "names": names,
        "m": dissent,
        "w": wins,
        "maj": maj,
        "gain": gain,
    }


def calc(counts, g):
    m, w = np.split(counts.astype(np.int64), 2, axis=1)
    m = m.reshape(-1, 3)
    w = w.reshape(-1, 3)
    n = budgets(m)
    actions = batch_choices(m, w, n)
    val = (
        (actions * g.reshape(-1, 3, 1)).sum(axis=1).reshape(len(g), -1, 3).mean(axis=1)
    )
    eight, four, single = val.T
    return np.column_stack((eight - four, four - single, eight, four, single))


def sample(task, draws=DRAWS):
    d = data(task)
    a = np.hstack([d[t].reshape(len(d["x"]), -1) for t in ("m", "w")]).astype(float)
    g = d["gain"].reshape(len(d["v"]), -1)
    point = calc(a.sum(axis=0, keepdims=True), g.mean(axis=0, keepdims=True))[0]
    ref = {
        r["contrast"]: float(r["estimate_pp"])
        for r in read(DOC / "results/intervals.csv")
        if r["task"] == task
    }
    agree(point, [ref[t] for t in TAGS])
    pg = blocks(a, [r["first_sha256"] for r in d["pidx"]], [0] * len(a))
    eg = blocks(g, [r["first_sha256"] for r in d["idx"]], [0] * len(g))
    rng = np.random.default_rng(SEEDS[task])
    results = []
    for i in range(0, draws, 50):
        b = min(draws - i, 50)
        p, _ = resample(pg, b, rng)
        e, n = resample(eg, b, rng)
        results.append(calc(p, e / n[:, None]))
    vals = np.vstack(results)
    lo, mid, hi = np.quantile(vals, [0.025, 0.5, 0.975], axis=0)
    print(task, draws, "joint resamples", flush=True)
    for k, tag in enumerate(TAGS):
        yield {
            "task": task,
            "contrast": tag,
            "observed_pp": point[k],
            "lower": lo[k],
            "median": mid[k],
            "upper": hi[k],
            "draws": draws,
            "seed": SEEDS[task],
        }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    write(args.out, (row for t in TASKS for row in sample(t)))
