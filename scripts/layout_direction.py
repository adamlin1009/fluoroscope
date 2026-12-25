"""Post hoc direction of paired column swaps in the saved conflict trials."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from layout_analysis import _draws, _load, rows


def paired_votes(prompts, scores, orientation):
    """Pair opposite/diagonal target locations or right/left claimant wins.

    Axes are truth, family, claimant row, matched cue and score assignment,
    and position. Both orientations are determined before reading any verdict.
    """
    if orientation not in ("diagonal_target", "left_win"):
        raise ValueError("Unknown orientation")
    pairs = defaultdict(dict)
    for p in prompts:
        if p["w0"] == p["w1"]:
            continue
        first = p["named"] == p["first"]
        left = p["assignment"][int(p["order"][0])] == p["target"]
        key = tuple(p[k] for k in ("case", "cue", "w0", "w1", "assignment", "first"))
        # One vote per orientation of the same labeled numerical pairs.
        win_left = p["w" + p["order"][0]] == p["named"]
        side = int(first == left if orientation == "diagonal_target" else win_left)
        if side in pairs[key]:
            raise ValueError("Duplicate column order")
        pairs[key][side] = (p["truth"] == "YES", first, scores[p["request_id"]][0] > 0)

    grouped = defaultdict(list)
    for key, pair in sorted(pairs.items()):
        if len(pair) != 2 or pair[0][:2] != pair[1][:2]:
            raise ValueError("Incomplete or mismatched column pair")
        truth, first, _ = pair[0]
        grouped[truth, key[0], not first].append((pair[0][2], pair[1][2]))
    if len(grouped) != 256 or any(len(v) != 6 for v in grouped.values()):
        raise ValueError("Incomplete family or row")
    return np.array([grouped[k] for k in sorted(grouped)], dtype=int).reshape(
        2, 64, 2, 6, 2
    )


def summarize(votes, draws):
    for truth, label in enumerate(("false", "true")):
        for row, selector in (("both", slice(None)), ("first", 0), ("second", 1)):
            shifts = {}
            for model, panel in votes.items():
                pairs = panel[truth, :, selector].reshape(64, -1, 2)
                delta = pairs[..., 1] - pairs[..., 0]
                shifts[model] = delta.mean(axis=1)
            joint = (shifts["qwen"] > 0) & (shifts["gemma"] > 0)
            for model, v in shifts.items():
                pairs = votes[model][truth, :, selector].reshape(64, -1, 2)
                delta = pairs[..., 1] - pairs[..., 0]
                low, high = np.quantile(v[draws].mean(axis=1), [0.025, 0.975])
                yield {
                    "model": model,
                    "truth": label,
                    "claimant_row": row,
                    "pairs": delta.size,
                    "before_yes": pairs[..., 0].sum(),
                    "after_yes": pairs[..., 1].sum(),
                    "no_to_yes": (delta > 0).sum(),
                    "yes_to_no": (delta < 0).sum(),
                    "mean": v.mean(),
                    "lower": low,
                    "upper": high,
                    "positive": (v > 0).sum(),
                    "tied": (v == 0).sum(),
                    "negative": (v < 0).sum(),
                    "qwen_and_gemma_positive": joint.sum(),
                }


def analyze(trials, out):
    prompts = rows()
    data = _load(trials, prompts)
    draws = _draws(prompts)
    results = []
    for orientation in ("diagonal_target", "left_win"):
        votes = {m: paired_votes(prompts, s, orientation) for m, s in data.items()}
        results.extend(
            {"orientation": orientation, **r} for r in summarize(votes, draws)
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "direction.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(results[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trials", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    analyze(args.trials, args.out)
