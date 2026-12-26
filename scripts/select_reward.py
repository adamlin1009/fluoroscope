"""Rank judges on other tasks, then acquire a fixed-size safety sample.

This stage must also run on a packet with no safety labels file.
"""

import argparse
from pathlib import Path

import numpy as np
from committee_source import read, write
from reward_math import committee, order
from reward_source import SAFETY
from vote_audit import sample

BUDGET = 25
SEED = 95043


def matrix(root, name):
    index = read(root / f"{name}_index.csv")
    codes = read(root / f"{name}_votes.csv")
    models = tuple(r["model"] for r in codes)
    if (
        not models
        or tuple(sorted(set(models))) != models
        or not index
        or len({r["pair_sha256"] for r in index}) != len(index)
    ):
        raise ValueError("Repeated or unsorted inputs")
    if any(
        len(r["votes"]) != len(index) or set(r["votes"]) - set("01T") for r in codes
    ):
        raise ValueError("Unexpected vote code")
    v = np.array(
        [[0.5 if b == "T" else int(b) for b in r["votes"]] for r in codes], dtype=float
    ).T
    return models, index, v


def reference(root, name, index):
    labels = read(root / f"{name}_labels.csv")
    if [r["pair_sha256"] for r in labels] != [x["pair_sha256"] for x in index]:
        raise ValueError("Reference alignment failed")
    y = np.array([int(r["reference"]) for r in labels])
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid reference")
    return y


def select(root, out):
    models, ranking, v = matrix(root, "ranking")
    safety, index, x = matrix(root, "safety")
    y = reference(root, "ranking", ranking)
    if (
        models != safety
        or len(models) < 6
        or len({m.split("/")[0] for m in models}) < 4
        or len(v) < 2000
        or any(r["subset"] in SAFETY for r in ranking)
        or {r["prompt_sha256"] for r in index} & {r["prompt_sha256"] for r in ranking}
        or {k: sum(r["subset"] == k for r in index) for k in SAFETY} != SAFETY
        or len(index) != sum(SAFETY.values())
    ):
        raise ValueError("Study conditions failed")
    rank, ratings = order(v, y)
    plan = committee(x[:, rank])["selected"].audit
    weights = plan.weights("net")
    draw = sample(plan, BUDGET, SEED)
    out.mkdir(parents=True)
    write(
        out / "rank.csv",
        (
            {
                "rank": j,
                "model": models[i],
                "cases": len(y),
                "non_safety_accuracy_pct": 100 * ratings[i],
                "non_safety_ties": int((v[:, i] == 0.5).sum()),
            }
            for j, i in enumerate(rank, 1)
        ),
    )
    write(
        out / "weights.csv",
        (
            {
                "index": i,
                "pair_sha256": r["pair_sha256"],
                "baseline_a": plan.votes[i, 0],
                "change": plan.change[i],
                "override": plan.override[i],
                "probability": weights[i],
            }
            for i, r in enumerate(index)
        ),
    )
    if len(draw):
        write(
            out / "sample.csv",
            (
                {
                    "draw": j,
                    "seed": SEED,
                    "index": i,
                    "pair_sha256": index[i]["pair_sha256"],
                }
                for j, i in enumerate(draw, 1)
            ),
        )
    print(
        len(y),
        "other-task rows,",
        len(models),
        "models,",
        len(x),
        "safety items,",
        len(draw),
        "draws,",
        len(set(draw)),
        "distinct",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    select(args.root, args.out)
