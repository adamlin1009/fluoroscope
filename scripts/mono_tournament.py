"""Return to best-of-four after learning on a sample of pairwise votes."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import write
from mono_evaluate import (
    LABELS,
    SEED,
    combined,
    intervals,
    normalize,
    packet,
    source,
)
from mono_fit import METHODS
from mono_rules import IDENTITY, patterns
from mono_source import DOMAINS
from replay_vote_audit import agree

PAIRS = tuple(combinations(range(4), 2))


def lookup():
    # The six bits encode wins of the earlier candidate on the six edges.
    wins = np.zeros((64, 4), dtype=int)
    for k, (i, j) in enumerate(PAIRS):
        first = (np.arange(64) >> k) & 1
        wins[:, i] += first
        wins[:, j] += 1 - first
    top = wins == wins.max(axis=1, keepdims=True)
    return 100 * top / top.sum(axis=1, keepdims=True), 100 * (top.sum(axis=1) > 1)


PROB, TIE = lookup()


def edge_patterns(v):
    a, b = zip(*PAIRS, strict=True)
    ballots = np.sign(v[:, :, a] - v[:, :, b]).transpose(0, 2, 1)
    code, side = patterns(ballots)
    majority = np.sum((side > 0) * (1 << np.arange(6)), axis=1, dtype=np.int32).astype(
        np.uint8
    )
    tests = np.where(code == 0, 0, 1 << np.maximum(code - 1, 0)).astype(np.uint16)
    return majority, tests


def outcomes(masks, majority, tests):
    # Broadcast every distinct fitted rule over the six paired comparisons.
    code = np.broadcast_to(majority, (len(masks), len(majority))).copy()
    for k in range(6):
        flips = (masks[:, None] & tests[:, k]) != 0
        code ^= flips.astype(np.uint8) << k
    return code


def score_team(v, y, z, maps):
    majority, tests = edge_patterns(v)
    # A single draw uses ONE fitted mask on all six matchups. Retain that
    # dependence by grouping whole rules, never independently averaging edges.
    masks, inverse = np.unique(
        np.r_[maps.ravel(), 0, IDENTITY].astype(np.uint16), return_inverse=True
    )
    freq = (
        np.vstack(
            [
                np.bincount(row, minlength=len(masks))
                for row in inverse[:-6].reshape(maps.shape)
            ]
        )
        / maps.shape[1]
    )
    agree(freq.sum(axis=1), 1)
    code = outcomes(masks, majority, tests)
    scores = PROB[code, y[None, :]]
    tied = TIE[code].astype(float)
    judges = scores[inverse[-5:]].T
    agree(judges, 100 * (v.argmax(axis=2) == y[:, None]))
    agree(tied[inverse[-5:]], 0)
    top = (combined(z).argmax(axis=1) == y) * 100
    base = scores[inverse[-6]]
    hits = np.column_stack(
        [(freq @ scores).T, base, judges[:, 0], judges.mean(axis=1), top]
    )
    ties = np.column_stack([(freq @ tied).T, tied[inverse[-6]], np.zeros((len(y), 3))])
    agree(ties[:, METHODS.index("single")], 0)
    if (
        hits.shape != (len(y), len(LABELS))
        or (hits < -1e-8).any()
        or (hits > 100 + 1e-8).any()
    ):
        raise ValueError("Bad tournament outcomes")
    return hits, ties


def run(raw, out):
    masks = packet(raw, only=25)[25]
    idx, _, v, y, a, teams, plans = source()
    z = normalize(a)
    groups = [r["group"] for r in idx]
    task = np.array([r["task"] for r in idx])
    scores = np.zeros((len(idx), len(LABELS)))
    ties = np.zeros_like(scores)
    per_team = []
    for i, team in enumerate(teams):
        s, t = score_team(v[:, team], y, z[:, team], masks[i])
        scores += s
        ties += t
        per_team.append(
            {
                "team": i,
                "ranks": plans[i]["ranks"],
                **dict(zip(LABELS, s.mean(axis=0), strict=True)),
            }
        )
        if (i + 1) % 100 == 0:
            print(i + 1, "of", len(teams), "teams evaluated", flush=True)
    scores /= len(teams)
    ties /= len(teams)
    results = []
    for domain in ("all", *DOMAINS):
        keep = task == domain if domain != "all" else np.ones(len(idx), dtype=bool)
        for j, label in enumerate(LABELS):
            results.append(
                {
                    "task": domain,
                    "method": label,
                    "prompts": int(keep.sum()),
                    "agreement_pct": scores[keep, j].mean(),
                    "leader_tie_pct": ties[keep, j].mean(),
                    "vs_majority_pp": (
                        scores[keep, j] - scores[keep, LABELS.index("majority")]
                    ).mean(),
                }
            )
    out.mkdir(parents=True)
    write(out / "summary.csv", results)
    write(out / "teams.csv", per_team)
    write(out / "intervals.csv", intervals(scores, groups, SEED))
    write(
        out / "cases.csv",
        (
            {**r, **dict(zip(LABELS, s, strict=True))}
            for r, s in zip(idx, scores, strict=True)
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("masks", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.masks, a.out)
