"""Sensitivity to jointly redrawing pilot groups and evaluation groups."""

import argparse
from pathlib import Path

import numpy as np
from committee_source import read, write
from mono_evaluate import decompose, paired_votes, source
from mono_fit import METHODS, load
from mono_rules import indicators, patterns, placebos, train
from mono_source import DOC
from replay_vote_audit import agree

SEED = 96103
DRAWS = 500
REPS = 16
CAP = 25
NAMES = (*METHODS, "majority")


def sample_positions(sizes, rng, k=CAP, reps=REPS):
    """Floyd's simple random subsets of different-sized rows, in parallel.

    On an index collision select the new, previously unavailable last slot.
    The order within a chosen subset is irrelevant to every fitted method.
    """
    if sizes.ndim != 1 or (sizes < 0).any() or k < 1 or reps < 1:
        raise ValueError("Invalid frame")
    ids = np.empty((len(sizes), reps, k), dtype=np.int32)
    top = np.maximum(sizes, k)[:, None] - k
    for j in range(k):
        u = rng.integers(top + j + 1, size=ids.shape[:2], dtype=np.int32)
        collision = (ids[:, :, :j] == u[:, :, None]).any(axis=2)
        ids[:, :, j] = np.where(collision, top + j, u)
    return ids


def pilot_votes(teams):
    _, _, v, y = load(DOC / "votes", "pilot")
    votes = (v[:, :, 1] - v[:, :, 0])[:, np.asarray(teams)]
    code, maj = patterns(votes)
    sign = -maj * (2 * y[:, None] - 1)
    return code.T, sign.T


def refit(code, sign, rng, shuffle, cap=CAP, reps=REPS):
    # The team-level pool contains one copy per resampled eligible position.
    t, n = code.shape
    members = code > 0
    sizes = members.sum(axis=1)
    slots = sample_positions(sizes, rng, k=cap, reps=reps)
    frame = np.zeros((t, max(n, cap)), dtype=int)
    row, col = np.nonzero(members)
    frame[row, np.arange(len(col)) - (sizes.cumsum() - sizes)[row]] = col
    r = np.arange(t)[:, None, None]
    take = frame[r, slots]
    x = code[r, take]
    y = sign[r, take]
    x = np.where(slots >= sizes[:, None, None], 0, x)
    # bin 0 contains unused slots only for very small frames.
    index = x + np.arange(t * reps).reshape(t, reps, 1) * 16
    m = np.bincount(index.ravel(), minlength=16 * t * reps).reshape(-1, 16)[:, 1:]
    w = np.bincount(index.ravel(), weights=y.ravel(), minlength=16 * t * reps).reshape(
        -1, 16
    )[:, 1:]
    agree(m.sum(axis=1).reshape(t, reps), np.minimum(cap, sizes)[:, None])
    policies = train(w, m, shuffle)
    return np.stack(
        [
            indicators(policies[method]).reshape(t, reps, 15).mean(axis=1)
            for method in METHODS
        ],
        axis=1,
    )


def evaluation(idx, gains, count, rng):
    groups, tag = np.unique([r["group"] for r in idx], return_inverse=True)
    n = len(groups)
    # Each group's multiplicity applies to all its items and every team.
    picks = rng.integers(n, size=(count, n))
    selected = np.stack([np.bincount(v, minlength=n) for v in picks])[:, tag]
    vals = selected @ gains.reshape(len(idx), -1)
    return (vals / selected.sum(axis=1, keepdims=True)).reshape(count, *gains.shape[1:])


def run(out):
    idx, _, v, y, _, teams, _ = source()
    code, sign = pilot_votes(teams)
    votes = paired_votes(v, y)
    g = np.stack([decompose(votes[:, :, team])[1] for team in teams], axis=1)
    _, shuffles = placebos()
    rng = np.random.default_rng(SEED)
    gains = evaluation(idx, g, DRAWS, rng)
    pilot = rng.integers(code.shape[1], size=(DRAWS, code.shape[1]))
    vals = []
    for j, ids in enumerate(pilot):
        perms = shuffles[(np.arange(REPS) + j * REPS) % len(shuffles)]
        p = refit(code[:, ids], sign[:, ids], rng, perms)
        gap = (p * gains[j, :, None, :]).sum(axis=2).mean(axis=0)
        vals.append(gap[0] - np.r_[gap[1:], 0.0])
        if (j + 1) % 100 == 0:
            print("Joint resamples", j + 1, flush=True)
    vals = np.array(vals)
    low, median, high = np.quantile(vals, [0.025, 0.5, 0.975], axis=0)
    obs = {
        r["reference"]: r["estimate_pp"] for r in read(DOC / "results/intervals.csv")
    }
    out.mkdir(parents=True)
    write(
        out / "joint.csv",
        (
            {
                "reference": key,
                "estimate_pp": obs[key],
                "lower": low[i],
                "median": median[i],
                "upper": high[i],
                "draws": DRAWS,
                "replicates": REPS,
                "seed": SEED,
            }
            for i, key in enumerate(NAMES[1:])
        ),
    )
    write(
        out / "draws.csv",
        (
            {"replicate": j, **dict(zip(NAMES[1:], v, strict=True))}
            for j, v in enumerate(vals)
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
