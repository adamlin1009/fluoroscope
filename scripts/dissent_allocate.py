"""Allocate labels given judge votes alone. Requires no pilot or evaluation answers."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import read, write
from dissent_design import allocate, loss
from hh_policy import panel

TASKS = ("summarize", "anthropic_harmless", "anthropic_helpful")
BUDGETS = (5, 10, 25, 50)
RULES = ("minimax", "balanced", "proportional")


def patterns(x):
    if x.ndim != 2 or x.shape[1] != 3 or not np.isin(x, [0, 1]).all():
        raise ValueError("Need binary decisions from three distinct judges")
    minority = x != (x.sum(axis=1, keepdims=True) >= 2)
    if (minority.sum(axis=1) > 1).any():
        raise ValueError("Ambiguous disagreement")
    return minority


def plan(root, task, order):
    names, items, x = panel(root / task, "pilot")
    if not set(names) <= set(order):
        raise ValueError("Unknown judge")
    indices = sorted(order.index(m) for m in names)
    for j, ids in enumerate(combinations(indices, 3)):
        votes = x[:, [names.index(order[k]) for k in ids]]
        sizes = tuple(map(int, patterns(votes).sum(axis=0)))
        for b in BUDGETS:
            for rule in RULES:
                action = allocate(sizes, b, rule)
                if sum(action) != min(b, sum(sizes)):
                    raise ValueError("Wrong allocation total")
                yield {
                    "task": task,
                    "trio": j,
                    "ranks": " ".join(str(k + 1) for k in ids),
                    "budget": b,
                    "allocation": rule,
                    "counts": " ".join(map(str, sizes)),
                    "draws": " ".join(map(str, action)),
                    "worst_pilot_pp": 100 * float(loss(sizes, action)) / len(items),
                }


def run(root, out):
    order = [v["model"] for v in read(root / "rank.csv")]
    rows = []
    for task in TASKS:
        rows.extend(plan(root, task, order))
        print(task, "allocated", flush=True)
    write(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    opt = parser.parse_args()
    run(opt.folder, opt.out)
