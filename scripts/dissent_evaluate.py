"""Evaluate the precommitted dissent choices on new groups of source texts."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import read, write
from dissent_allocate import BUDGETS, RULES, TASKS
from dissent_fit import METHODS
from dissent_source import DOC, sources
from hh_evaluate import DRAWS, bootstrap, fingerprint, verify
from hh_policy import PRIMARY, incumbent, labels, panel
from hh_source import DOC as HH
from replay_vote_audit import agree

SEEDS = dict(zip(TASKS, (95071, 95072, 95073), strict=True))


def differences(x, y, trios):
    """Gain from each possible exception with ties integrated analytically."""
    prob = 1 - np.abs(x - y[:, None])
    u, v, w = trios.T
    a, b, c = prob[:, u], prob[:, v], prob[:, w]
    majority = a * b + b * c + c * a - 2 * a * b * c
    g = np.empty((*a.shape, 3))
    for k, (j, r, s) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
        g[:, :, k] = 100 * (j - majority)
        agree(g[:, :, k], 100 * (j * (1 - r) * (1 - s) - (1 - j) * r * s))
    agree(g.mean(axis=(1, 2)), 100 * (prob.mean(axis=1) - majority.mean(axis=1)))
    return 100 * majority.mean(axis=1), g


def ceiling(gain):
    """Finite archive accuracy relative to majority, in points, by trio."""
    if gain.ndim != 2 or gain.shape[1] != 3 or not np.isfinite(gain).all():
        raise ValueError("Expected finite gain for each judge")
    single = gain.max(axis=1)
    four = single.clip(min=0)
    eight = gain.clip(min=0).sum(axis=1)
    positive = (gain > 0).sum(axis=1)
    if not np.array_equal(eight > four, positive >= 2):
        raise ArithmeticError("Ceiling identity violated")
    return positive, single, four, eight


def choices(rows, allocs, ranks):
    """Probabilities with which each dissenter determines the outcome."""
    n = len(ranks)
    zeros = np.zeros((n, 3))
    top = zeros.copy()
    top[:, 0] = 1
    methods = {
        ("always", 0, "majority"): (zeros, 0),
        ("always", 0, "ranked"): (top, 0),
        ("always", 0, "random"): (np.full((n, 3), 1 / 3), 0),
    }
    designs = {}
    risks = {}
    for row in rows:
        key = (row["allocation"], int(row["budget"]))
        designs.setdefault(key, []).append(row)
    for row in allocs:
        key = (row["allocation"], int(row["budget"]))
        risks.setdefault(key, []).append(float(row["worst_pilot_pp"]))
    if set(risks) != {(r, b) for r in RULES for b in BUDGETS} or set(designs) != set(
        risks
    ) | {("uniform", PRIMARY)}:
        raise ValueError("Unexpected budgets or allocations")
    for (rule, b), cells in designs.items():
        if [int(r["trio"]) for r in cells] != list(range(n)) or [
            r["ranks"] for r in cells
        ] != ranks:
            raise ValueError("Panel changed")
        counts = np.array([list(map(int, r["counts"].split())) for r in cells])
        cost = np.minimum(b, counts.sum(axis=1)).mean()
        if rule == "minimax" and b == PRIMARY:
            p = top.copy()
            p[:, 0] = [float(r["incumbent"]) for r in cells]
            methods["incumbent", b, "two"] = p, np.minimum(b, counts[:, 0]).mean()
        for method in METHODS:
            p = np.array([[float(r[f"{method}{j}"]) for j in range(3)] for r in cells])
            if not ((p >= 0) & (p <= 1)).all():
                raise ValueError("Invalid probability")
            methods[rule, b, method] = p, cost
    return methods, {key: np.mean(v) for key, v in risks.items()}


def contrast(values):
    main = {rule: values["minimax", PRIMARY, rule] for rule in METHODS}
    eight, strict, four, single = (main[r] for r in METHODS)
    tests = {
        "eight_minus_four": eight - four,
        "strict_minus_four": strict - four,
        "eight_minus_strict": eight - strict,
        "four_minus_single": four - single,
        "eight_minus_single": eight - single,
    }
    for alt in ("uniform", "proportional", "balanced"):
        tests[alt + "_eight_minus_four"] = (
            values[alt, PRIMARY, "eight"] - values[alt, PRIMARY, "four"]
        )
    for name in ("eight", "four", "single"):
        val = main[name]
        for always in ("majority", "ranked", "random"):
            tests[f"{name}_minus_{always}"] = val - values["always", 0, always]
        tests[name + "_minus_two"] = val - values["incumbent", PRIMARY, "two"]
        for rule in ("uniform", "balanced", "proportional"):
            tests[f"{name}_minimax_minus_{rule}"] = val - values[rule, PRIMARY, name]
    return tests


def evaluate(task, order):
    root = DOC / "votes" if task == "summarize" else HH / "votes" / task
    names, idx, x = panel(root, "evaluation")
    y = labels(root, idx, "evaluation")
    groups = [r["first_sha256"] for r in idx]
    pilot = read(root / "pilot_index.csv")
    if set(groups) & {r["first_sha256"] for r in pilot}:
        raise ValueError("Pilot leakage")
    seats = list(combinations(sorted(order.index(m) for m in names), 3))
    ranks = [" ".join(str(i + 1) for i in s) for s in seats]
    tri = np.array([[names.index(order[i]) for i in s] for s in seats])

    def rows(name):
        return [r for r in read(DOC / "decisions" / f"{name}.csv") if r["task"] == task]

    methods, risk = choices(rows("choices"), rows("allocations"), ranks)
    majority, diff = differences(x, y, tri)
    g = diff.mean(axis=0)
    positive, single, four, eight = ceiling(g)
    p = np.stack([s for s, _ in methods.values()], axis=-1)
    gain = (diff.reshape(len(y), -1) @ p.reshape(-1, p.shape[-1])) / len(tri)
    expected = (g[:, :, None] * p).sum(axis=1)
    agree(gain.mean(axis=0), expected.mean(axis=0))
    values = {key: gain[:, j] for j, key in enumerate(methods)}
    tests = contrast(values)
    samples = np.column_stack(list(tests.values()))
    lo, hi = bootstrap(samples, groups, SEEDS[task])
    intervals = [
        {
            "contrast": name,
            "estimate_pp": samples[:, j].mean(),
            "lower_pp": lo[j],
            "upper_pp": hi[j],
            "groups": len(set(groups)),
            "draws": DRAWS,
            "seed": SEEDS[task],
        }
        for j, name in enumerate(tests)
    ]
    summary = {
        "judges": len(names),
        "trios": len(tri),
        "pilot_items": len(pilot),
        "evaluation_items": len(y),
        "groups": len(set(groups)),
        "tied_votes": int((x == 0.5).sum()),
        "majority_pct": majority.mean(),
        "ranked_pct": majority.mean() + g[:, 0].mean(),
        "random_pct": majority.mean() + g.mean(),
        "oracle_single_pp": single.mean(),
        "oracle_four_pp": four.mean(),
        "oracle_eight_pp": eight.mean(),
        "headroom_pp": (eight - four).mean(),
        **{f"better_{i}": int((positive == i).sum()) for i in range(4)},
    }
    estimates = []
    for j, (key, (_, cost)) in enumerate(methods.items()):
        rule, b, method = key
        add = expected[:, j]
        best = {"single": single, "four": four}.get(method, eight)
        if (add > best + 1e-9).any():
            raise ArithmeticError("Impossible policy score")
        estimates.append(
            {
                "allocation": rule,
                "budget": b,
                "method": method,
                "avg_labels": cost,
                "worst_eight_pilot_pp": risk.get((rule, b), ""),
                "accuracy_pct": majority.mean() + add.mean(),
                "gain_pp": add.mean(),
                "regret_vs_eight_pp": (eight - add).mean(),
                "higher": int((add > 1e-10).sum()),
                "lower": int((add < -1e-10).sum()),
            }
        )
    trios = [
        {
            "trio": i,
            "ranks": rank,
            **{f"g{k}_pp": g[i, k] for k in range(3)},
            "positive": positive[i],
            "oracle_four_pp": four[i],
            "oracle_eight_pp": eight[i],
            **{
                m + "_pp": expected[i, list(methods).index(("minimax", PRIMARY, m))]
                for m in METHODS
            },
        }
        for i, rank in enumerate(ranks)
    ]
    return {
        "summary": [summary],
        "estimates": estimates,
        "intervals": intervals,
        "trios": trios,
    }


def run(out):
    sources()
    verify(HH)
    for row in read(DOC / "packet.csv"):
        if fingerprint(DOC / row["folder"]) != row["sha256"]:
            raise ValueError("Updated policy or references")
    order, _ = incumbent()
    out.mkdir(parents=True)
    results = {task: evaluate(task, order) for task in TASKS}
    for table in ("summary", "estimates", "intervals", "trios"):
        write(
            out / f"{table}.csv",
            ({"task": task, **r} for task, res in results.items() for r in res[table]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
