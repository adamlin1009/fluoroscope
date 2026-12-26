"""Integrate label sampling for a panel of three, using only pilot answers.

The output contains marginal probabilities of using each dissenter. One and
only one can dissent on any binary prediction, so these suffice for accuracy.
"""

import argparse
import math
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import read, write
from dissent_allocate import BUDGETS, RULES, TASKS, patterns
from dissent_design import allocations
from hh_policy import PRIMARY, chance, labels, panel

METHODS = ("eight", "strict", "four", "single")


@lru_cache(maxsize=10000)
def mass(m, w, n):
    if not (0 <= w <= m and 0 <= n <= m):
        raise ValueError("Impossible pilot counts")
    den = math.comb(m, n)
    return np.array(
        [math.comb(w, x) * math.comb(m - w, n - x) / den for x in range(n + 1)]
    )


def clean(probs):
    if (
        probs.shape != (4, 3)
        or not np.isfinite(probs).all()
        or probs.min() < -1e-11
        or probs.max() > 1 + 1e-11
        or abs(probs[3].sum() - 1) > 1e-11
        or (probs[2] > probs[3] + 1e-11).any()
        or (probs[1] > probs[0] + 1e-11).any()
    ):
        raise ArithmeticError("Invalid action probabilities")
    return probs.clip(0, 1)


def fixed(sizes, wins, draws):
    """Integrate with fixed label counts. Use integer comparisons to preserve ties."""
    if len(sizes) != 3:
        raise ValueError("Expected a trio")
    scale = math.lcm(*(k or 1 for k in draws))
    scores, probs = [], []
    out = np.zeros((4, 3))
    for j, (m, w, n) in enumerate(zip(sizes, wins, draws, strict=True)):
        p = mass(m, w, n)
        s = (2 * np.arange(n + 1) - n) * (m * (scale // (n or 1)))
        scores.append(s)
        probs.append(p)
        out[0, j] = p[s > 0].sum() + 0.5 * p[s == 0].sum() if m else 0
        out[1, j] = p[s > 0].sum()
    for j, s in enumerate(scores):
        weights = probs[j].copy()
        for k, other in enumerate(scores):
            if k != j:
                ix = other.searchsorted(s, side="left" if k < j else "right")
                weights *= np.r_[0.0, probs[k].cumsum()][ix]
        out[2, j] = weights[s > 0].sum()
        out[3, j] = weights.sum()
    return clean(out)


def uniform(sizes, wins, cap=PRIMARY):
    """Mixture over the multivariate hypergeometric counts of sampled patterns."""
    if len(sizes) != 3 or cap < 0 or any(n < 0 for n in sizes):
        raise ValueError("Invalid sample")
    b = min(cap, sum(sizes))
    choices = list(allocations(sizes, b))
    den = math.comb(sum(sizes), b)
    weights = np.array(
        [
            math.prod(math.comb(m, k) for m, k in zip(sizes, row, strict=True)) / den
            for row in choices
        ]
    )
    if abs(weights.sum() - 1) > 1e-11:
        raise ArithmeticError("Incorrect mixture mass")
    counts = np.array(choices)
    tables = []
    for j, (m, w) in enumerate(zip(sizes, wins, strict=True)):
        # Common score grid [-b,...,+b]. No frequency weights under simple random sampling.
        tab = np.zeros((min(b, m) + 1, 2 * b + 1))
        for n in range(len(tab)):
            tab[n, b - n : b + n + 1 : 2] = mass(m, w, n)
        tables.append(tab[counts[:, j]])
    cdfs = [p.cumsum(axis=1) for p in tables]
    out = np.zeros((4, 3))
    for j, p in enumerate(tables):
        strict = p[:, b + 1 :].sum(axis=1)
        out[0, j] = weights @ (strict + 0.5 * p[:, b]) if sizes[j] else 0
        out[1, j] = weights @ strict
        match = p.copy()
        for k, cdf in enumerate(cdfs):
            if k != j:
                match *= (cdf - tables[k]) if k < j else cdf
        out[2, j] = weights @ match[:, b + 1 :].sum(axis=1)
        out[3, j] = weights @ match.sum(axis=1)
    return clean(out)


def incumbent(m, w, n):
    # Prior empirical policy starts with the top judge. Only switch to
    # majority when it wins strictly more than half of their disagreements.
    return 1 - chance(m, m - w, n, "empirical")


def record(task, j, ranks, sizes, wins, b, method, prob):
    return {
        "task": task,
        "trio": j,
        "ranks": ranks,
        "counts": " ".join(map(str, sizes)),
        "wins": " ".join(map(str, wins)),
        "budget": b,
        "allocation": method,
        **{
            f"{label}{k}": prob[i, k]
            for i, label in enumerate(METHODS)
            for k in range(3)
        },
        "incumbent": incumbent(sizes[0], wins[0], min(b, sizes[0])),
    }


def fit(root, task, order, planned):
    names, idx, x = panel(root / task, "pilot")
    y = labels(root / task, idx, "pilot")
    cols = sorted(order.index(m) for m in names)
    it = iter(planned)
    for j, seats in enumerate(combinations(cols, 3)):
        ranks = " ".join(str(i + 1) for i in seats)
        v = x[:, [names.index(order[i]) for i in seats]]
        diff = patterns(v)
        sizes = tuple(map(int, diff.sum(axis=0)))
        wins = tuple(map(int, (diff & (v == y[:, None])).sum(axis=0)))
        for b in BUDGETS:
            for rule in RULES:
                row = next(it, None)
                if not row or (
                    int(row["trio"]) != j
                    or row["ranks"] != ranks
                    or int(row["budget"]) != b
                    or row["allocation"] != rule
                    or tuple(map(int, row["counts"].split())) != sizes
                ):
                    raise ValueError("Allocations do not match the pilot")
                draws = tuple(map(int, row["draws"].split()))
                if sum(draws) != min(b, sum(sizes)):
                    raise ValueError("Wrong label budget")
                probs = fixed(sizes, wins, draws)
                yield record(task, j, ranks, sizes, wins, b, rule, probs)
        yield record(
            task, j, ranks, sizes, wins, PRIMARY, "uniform", uniform(sizes, wins)
        )
    if next(it, None) is not None:
        raise ValueError("Extra pilot policies")


def run(root, out):
    order = [r["model"] for r in read(root / "rank.csv")]
    planned = read(root / "allocations.csv")
    if len(order) != len(set(order)) or {r["task"] for r in planned} != set(TASKS):
        raise ValueError("Invalid inputs")
    rows = []
    for task in TASKS:
        rows.extend(fit(root, task, order, [r for r in planned if r["task"] == task]))
        print(task, "integrated", flush=True)
    write(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.packet, a.out)
