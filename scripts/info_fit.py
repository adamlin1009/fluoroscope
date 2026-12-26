"""Train on the isolated pilot and seal mean actions before evaluation."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from committee_source import read, write
from info_math import (
    BUDGET,
    OBS,
    POSITIVE,
    design,
    law,
    local_actions,
    same,
    teams,
    totals,
)
from mono_query import BIT, orders
from mono_query import counts as frequencies
from mono_rules import IDENTITY, MONOTONE, counts, indicators, ridge, samples

DRAWS = 16384
SEED = 97101
B = indicators(MONOTONE).astype(float)
K = B.sum(axis=1)
MEMBER = indicators(IDENTITY).astype(float)
FITS = ("weighted", "single", "single_rank", "rank_tiebreak", "ridge")
LOCAL = ("unrestricted", "transfer_counts", "transfer_rank")
FIXED = ("majority", "historical", "non_safety", "random")
METHODS = (*FITS, *LOCAL, *FIXED)


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def frame(root, phase):
    idx = read(root / f"{phase}_index.csv")
    labels = read(root / f"{phase}_labels.csv")
    votes = read(root / f"{phase}_votes.csv")
    names = [r["model"] for r in votes]
    keys = [r["id"] for r in idx]
    if (
        phase not in ("pilot", "evaluation")
        or names != sorted(set(names))
        or keys != [r["id"] for r in labels]
        or len(idx) != len(set(keys))
        or len({r["first_sha256"] for r in idx}) != len(keys)
    ):
        raise ValueError("Bad SHP packet")
    for r in idx:
        key = ("fluoroscope-hh-v1/" + r["first_sha256"]).encode()
        if (int(hashlib.sha256(key).hexdigest(), 16) % 3 == 0) != (phase == "pilot"):
            raise ValueError("Mismatch in prompt allocation")
    x = np.array([[0.5 if v == "T" else int(v) for v in r["votes"]] for r in votes]).T
    y = np.array([int(r["reference"]) for r in labels])
    if (
        x.shape != (len(idx), len(names))
        or not np.isin(y, [0, 1]).all()
        or not np.isin(x, [0, 1] if phase == "pilot" else [0, 0.5, 1]).all()
    ):
        raise ValueError("Invalid ballots")
    return idx, names, x, y


def frozen(prior, names):
    order = read(prior / "order.csv")
    hist = [r["model"] for r in order]
    panels = teams(names, hist)
    lookup = read(prior / "actions.csv")
    matrices = []
    for kind, length in (("rank", 15), ("size", 2)):
        section = [r for r in lookup if r["key"] == kind]
        if [
            (int(r["position"]), int(r["labels"]), int(r["wins"])) for r in section
        ] != [(k, n, w) for k in range(length) for n, w in OBS]:
            raise ValueError("Unexpected lookups")
        matrices.append(
            np.array([int(r["accept"]) for r in section]).reshape(length, -1)
        )
    ranks = {r["model"]: int(r["non_safety_rank"]) for r in order}
    if len(panels) != 89:
        raise ValueError("Incorrect panel count")
    return panels, matrices, np.array([ranks[name] for name in names])


def distribution(d):
    """Uniform over the least number of exceptions among all empirical maximizers."""
    score = d @ B.T
    eligible = score == score.max(axis=1, keepdims=True)
    smallest = np.where(eligible, K, 16).min(axis=1, keepdims=True)
    keep = eligible & (K == smallest)
    return keep / keep.sum(axis=1, keepdims=True)


def trained(d, m):
    weights = distribution(d)
    a = weights @ B
    best_single = d @ MEMBER.T
    chosen = best_single == best_single.max(axis=1, keepdims=True)
    one = (chosen @ MEMBER) / chosen.sum(axis=1, keepdims=True)
    averages = np.stack(
        [
            a.mean(axis=0),
            one.mean(axis=0),
            MEMBER[chosen.argmax(axis=1)].mean(axis=0),
            B[weights.argmax(axis=1)].mean(axis=0),
            indicators(ridge(m, d)).mean(axis=0),
        ]
    )
    # Independent uniform tie resolution between the two fitted options,
    # conditional on using the exact same labeled items.
    changes = np.stack([(a * (1 - one)).mean(axis=0), (one * (1 - a)).mean(axis=0)])
    same(changes[0] - changes[1], averages[0] - averages[1])
    return averages, weights.mean(axis=0), changes


def sample(code, sign, seed):
    ix = code > 0
    pat = code[ix] - 1
    labels = sign[ix]
    ids = samples(len(pat), BUDGET, DRAWS, np.random.default_rng([SEED, seed]))
    m = counts(pat, np.ones_like(labels), ids).astype(int)
    d = counts(pat, labels, ids).astype(int)
    w = (m + d) // 2
    local = m * (m + 1) // 2 + w
    observations = np.stack([np.bincount(row, minlength=len(OBS)) for row in local.T])
    same(observations @ POSITIVE, (d > 0).sum(axis=0))
    return ids.astype("<u2"), observations.astype("<u2"), trained(d, m)


def build(root, out, files):
    _, names, x, y = frame(root, "pilot")
    panels, prior, ranks = frozen(root / "prior", names)
    code, sign = design(x, y, panels)
    size, win = totals(code, sign)
    q = law(size, win, len(y))
    transfer = local_actions(q, *prior)
    hist = frequencies(((x[:, panels] > 0) @ BIT).T)
    _, tables, _ = orders(hist)
    calls = tables["adaptive"]
    arrays = {
        "pilot_ids": np.empty((len(panels), DRAWS, BUDGET), dtype="<u2"),
        "cell_counts": np.empty((len(panels), 15, len(OBS)), dtype="<u2"),
    }
    rows = []
    policy = []
    for j, team in enumerate(panels):
        ids, cells, (averages, weights, changes) = sample(code[j], sign[j], j)
        arrays["pilot_ids"][j] = ids
        arrays["cell_counts"][j] = cells
        fixed = np.stack(
            [np.zeros(15), MEMBER[0], MEMBER[ranks[team].argmin()], MEMBER.mean(axis=0)]
        )
        comparisons = np.vstack(
            [averages, *[transfer[name][j] for name in LOCAL], fixed]
        )
        same(weights @ B, averages[0])
        same(weights.sum(), 1)
        if (comparisons < -1e-10).any() or (comparisons > 1 + 1e-10).any():
            raise ValueError("Invalid marginal decisions")
        rows.append(
            {
                "team": j,
                "non_safety_ranks": " ".join(map(str, ranks[team])),
                "disagreements": size[j].sum(),
                "draws": DRAWS,
                "seed": SEED,
                "maj_calls": " ".join(map(str, calls[j, 0])),
                "weighted_calls": " ".join(map(str, weights @ calls[j])),
                "weights": " ".join(map(str, weights)),
                "minority_only_weighted": " ".join(map(str, changes[0])),
                "minority_only_single": " ".join(map(str, changes[1])),
                "audit_hash": sha(ids),
                "cells_hash": sha(cells),
            }
        )
        for k in range(15):
            policy.append(
                {
                    "team": j,
                    "pattern": k,
                    "available": size[j, k],
                    "wins": win[j, k],
                    **dict(zip(METHODS, comparisons[:, k], strict=True)),
                }
            )
        if (j + 1) % 20 == 0:
            print("Fitted", j + 1, "of", len(panels), flush=True)
    out.mkdir(parents=True)
    files.mkdir(parents=True)
    for name, a in arrays.items():
        np.save(files / f"{name}.npy", a, allow_pickle=False)
    write(out / "teams.csv", rows)
    write(out / "action.csv", policy)
    write(
        out / "arrays.csv",
        (
            {
                "file": name,
                "shape": " ".join(map(str, a.shape)),
                "dtype": a.dtype.str,
                "sha256": sha(a),
            }
            for name, a in arrays.items()
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "files"):
        cli.add_argument(name, type=Path)
    opts = cli.parse_args()
    build(opts.root, opts.out, opts.files)
