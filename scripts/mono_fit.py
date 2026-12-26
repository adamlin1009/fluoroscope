"""Freeze voting decisions in a packet with no evaluation data."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import read, write
from mono_rules import counts, design, indicators, placebos, samples, train
from mono_source import pilot

DRAWS = 4096
BUDGETS = (10, 25, 50, 100, "all")
METHODS = ("monotone", "unrestricted", "scrambled", "six", "single", "ridge")
SEED = 96101


def load(packet, stage):
    rows = read(packet / f"{stage}_index.csv")
    refs = read(packet / f"{stage}_labels.csv")
    votes = read(packet / f"{stage}_votes.csv")
    masks = [r["id"] for r in rows]
    roster = [int(r["rank"]) for r in votes]
    if (
        stage not in ("pilot", "evaluation")
        or masks != [r["id"] for r in refs]
        or len(masks) != len(set(masks))
        or roster != sorted(set(roster))
        or any(pilot(r["group"]) != (stage == "pilot") for r in rows)
    ):
        raise ValueError("Bad packet")
    if stage == "pilot" and len(rows) != len({r["group"] for r in rows}):
        raise ValueError("Repeated pilot")
    width = 2 if stage == "pilot" else 4
    v = (
        np.array([list(map(int, r["ordering"])) for r in votes], dtype=np.int16)
        .reshape(len(votes), len(rows), width)
        .transpose(1, 0, 2)
    )
    y = np.array([int(r["reference"]) for r in refs])
    if (
        not np.all(np.sort(v, axis=-1) == np.arange(width))
        or not np.isin(y, np.arange(width)).all()
    ):
        raise ValueError("Bad ballot encoding")
    return rows, roster, v, y


def trial(pat, sign, ids, placebo):
    sizes = counts(pat, np.ones_like(sign), ids)
    sampled = counts(pat, sign, ids)
    methods = train(sampled, sizes, placebo)
    if tuple(methods) != METHODS:
        raise ValueError("Unexpected decision")
    return np.stack(list(methods.values())).astype("<u2")


def fingerprint(matrix):
    return hashlib.sha256(
        np.ascontiguousarray(matrix, dtype="<u2").tobytes()
    ).hexdigest()


def build(packet, out, raw):
    _, ranking, v, y = load(packet, "pilot")
    signed = v[:, :, 1] - v[:, :, 0]
    truth = 2 * y - 1
    teams = list(combinations(range(len(ranking)), 5))
    perm, placebo = placebos()
    rows = []
    groups = []
    tables = {}
    for b in BUDGETS:
        tables[b] = np.empty(
            (len(teams), len(METHODS), DRAWS if b != "all" else len(perm)), dtype="<u2"
        )
    for j, team in enumerate(teams):
        pat, sign = design(signed[:, team], truth)
        k = len(pat)
        if not k:
            raise ValueError("No usable observations")
        identity = " ".join(str(ranking[c]) for c in team)
        rng = np.random.default_rng([SEED, j])
        drawn = samples(k, 100, DRAWS, rng)
        counts_by_pattern = np.bincount(pat, minlength=15)
        wins = np.bincount(pat[sign > 0], minlength=15)
        groups.append(
            {
                "team": j,
                "ranks": identity,
                "split": k,
                "counts": " ".join(map(str, counts_by_pattern)),
                "wins": " ".join(map(str, wins)),
            }
        )
        for b in BUDGETS:
            ids = (
                drawn[:, :b]
                if b != "all"
                else np.broadcast_to(np.arange(k), (len(perm), k))
            )
            actions = trial(pat, sign, ids, placebo)
            tables[b][j] = actions
            margins = indicators(actions).sum(axis=1)
            for i, label in enumerate(METHODS):
                rows.append(
                    {
                        "team": j,
                        "budget": b,
                        "method": label,
                        "draws": len(ids),
                        "spent": ids.shape[1],
                        "majority_draws": int((actions[i] == 0).sum()),
                        "pattern_counts": " ".join(map(str, margins[i])),
                    }
                )
        if (j + 1) % 100 == 0:
            print("Fitted", j + 1, "of", len(teams), flush=True)
    out.mkdir(parents=True)
    raw.mkdir(parents=True)
    write(out / "teams.csv", groups)
    write(out / "choices.csv", rows)
    write(
        out / "scrambles.csv",
        ({"index": j, "pairs": " ".join(map(str, p))} for j, p in enumerate(perm)),
    )
    write(
        out / "masks.csv",
        (
            {
                "budget": b,
                "teams": len(v),
                "methods": " ".join(METHODS),
                "draws": v.shape[-1],
                "sha256": fingerprint(v),
            }
            for b, v in tables.items()
        ),
    )
    for b, array in tables.items():
        np.save(raw / f"{b}.npy", array, allow_pickle=False)
    print(
        "Fitted",
        len(teams),
        "teams. Disagreement sample frames from",
        min(r["split"] for r in groups),
        "to",
        max(r["split"] for r in groups),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "out", "archive"):
        p.add_argument(name, type=Path)
    opts = p.parse_args()
    build(opts.input, opts.out, opts.archive)
