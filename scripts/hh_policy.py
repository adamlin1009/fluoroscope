"""Freeze transfer decisions using source and local pilot labels only."""

import argparse
import math
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import read, write
from hh_source import SIZES, pilot
from reward_source import DOC as REWARD
from select_reward import matrix, reference

BUDGETS = (10, 25, 50, 100)
PRIMARY = 25


@cache
def cutoff(m, n):
    """Smallest k with tail <= 1/40, using integer arithmetic even on ties."""
    if not 0 <= n <= m:
        raise ValueError("Invalid finite population")
    total = math.comb(m, n)
    tail = 0
    for k in range(n, -1, -1):
        tail += math.comb(m // 2, k) * math.comb(m - m // 2, n - k)
        if tail * 40 > total:
            return k + 1
    raise ArithmeticError("Missing tail")


@cache
def chance(m, w, n, rule):
    """Probability of a switch on n sampled disagreements, including n=0."""
    if not (0 <= w <= m and 0 <= n <= m and rule in ("guarded", "empirical")):
        raise ValueError("Invalid counts or policy")
    k = cutoff(m, n) if rule == "guarded" else n // 2 + 1
    total = sum(math.comb(w, x) * math.comb(m - w, n - x) for x in range(k, n + 1))
    return total / math.comb(m, n)


@cache
def uniform(total, m, w, n):
    """Average the exact guarded switch probability over sampled disagreement counts."""
    if not (0 <= n <= total and 0 <= w <= m <= total):
        raise ValueError("Invalid uniform population")
    return math.fsum(
        math.comb(m, h)
        * math.comb(total - m, n - h)
        / math.comb(total, n)
        * chance(m, w, h, "guarded")
        for h in range(min(n, m) + 1)
    )


def panel(root, part):
    seq = read(root / f"{part}_index.csv")
    responses = read(root / f"{part}_votes.csv")
    keys = [r["model"] for r in responses]
    if (
        not seq
        or keys != sorted(set(keys))
        or len({r["id"] for r in seq}) != len(seq)
        or any(pilot(r["first_sha256"]) != (part == "pilot") for r in seq)
    ):
        raise ValueError("Input or split error")
    if any(
        len(r["votes"]) != len(seq) or set(r["votes"]) - set("01T") for r in responses
    ):
        raise ValueError("Incomplete comparison votes")
    x = np.array(
        [[0.5 if b == "T" else int(b) for b in r["votes"]] for r in responses]
    ).T
    return keys, seq, x


def labels(root, seq, part):
    target = read(root / f"{part}_labels.csv")
    if [r["id"] for r in seq] != [r["id"] for r in target]:
        raise ValueError("Target labels not aligned")
    y = np.array([int(r["reference"]) for r in target])
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Bad label")
    return y


def incumbent():
    from replay_reward import SELECTION_PIN, VOTE_PIN, verify

    verify(REWARD / "votes", VOTE_PIN)
    verify(REWARD / "selection", SELECTION_PIN)
    roster, rows, v = matrix(REWARD / "votes", "safety")
    y = reference(REWARD / "votes", "safety", rows)
    keep = (v != 0.5).all(axis=1)
    if keep.sum() != 731:
        raise ValueError("Source sensitivity panel changed")
    ordered = [r["model"] for r in read(REWARD / "selection/rank.csv")]
    return ordered, (v[keep][:, [roster.index(m) for m in ordered]] == y[keep, None])


def events(x):
    if x.shape[1] != 3 or x.dtype != bool:
        raise ValueError("Three binary votes expected")
    a, b, c = x.T
    override = (a != b) & (b == c)
    return int(override.sum()), int((override & ~a).sum())


def policies(source, target):
    ns, ms, ws = source
    nl, ml, wl = target
    for name, n, m, w in (("source", ns, ms, ws), ("local", nl, ml, wl)):
        for limit in BUDGETS:
            b = min(m, limit)
            for kind in ("guarded", "empirical"):
                yield name, kind, limit, b, chance(m, w, b, kind)
        b = min(ms, ml, PRIMARY)
        yield name, "matched", PRIMARY, b, chance(m, w, b, "guarded")
        yield name, "uniform", PRIMARY, PRIMARY, uniform(n, m, w, PRIMARY)


def build(raw, out):
    ranks, source = incumbent()
    counts, rows = [], []
    prior = set()
    summary = read(raw / "coverage.csv")
    if [r["task"] for r in summary] != list(SIZES):
        raise ValueError("Unexpected target labels")
    for status in summary:
        task = status["task"]
        if status["passed"] != "1":
            print(task, "failed coverage gate")
            continue
        root = raw / task
        names, idx, x = panel(root, "pilot")
        other, ev, _ = panel(root, "evaluation")
        seen = {r["first_sha256"] for r in idx}
        future = {r["first_sha256"] for r in ev}
        if (
            names != other
            or not np.isin(x, [0, 1]).all()
            or seen & future
            or (seen | future) & prior
            or len(names) != int(status["models"])
            or len(idx) != int(status["pilot"])
            or len(ev) != int(status["evaluation"])
        ):
            raise ValueError("Overlapping groups, tie or inconsistent models")
        prior |= seen | future
        y = labels(root, idx, "pilot")
        cols = sorted(ranks.index(m) for m in names)
        local = x[:, [names.index(ranks[i]) for i in cols]] == y[:, None]
        for j, t in enumerate(combinations(range(len(cols)), 3)):
            seats = [cols[i] for i in t]
            a = (len(source), *events(source[:, seats]))
            b = (len(local), *events(local[:, t]))
            counts.append(
                {
                    "task": task,
                    "trio": j,
                    "first": seats[0] + 1,
                    "second": seats[1] + 1,
                    "third": seats[2] + 1,
                    "source_cases": a[0],
                    "source_disagreements": a[1],
                    "source_wins": a[2],
                    "local_cases": b[0],
                    "local_disagreements": b[1],
                    "local_wins": b[2],
                }
            )
            for pool, rule, cap, cost, prob in policies(a, b):
                rows.append(
                    {
                        "task": task,
                        "trio": j,
                        "labels_from": pool,
                        "rule": rule,
                        "budget": cap,
                        "labels": cost,
                        "switch_probability": prob,
                    }
                )
        print(
            task,
            len(names),
            "judges",
            math.comb(len(names), 3),
            "trios",
            len(idx),
            "pilot",
            len(ev),
            "evaluation",
        )
    if counts:
        out.mkdir(parents=True)
        write(out / "counts.csv", counts)
        write(out / "policies.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    opts = p.parse_args()
    build(opts.root, opts.out)
