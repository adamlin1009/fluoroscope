"""Post hoc replay of decision patterns on the completed layout panel."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from layout_analysis import LAYOUTS, _draws, _load, rows
from layout_inputs import CUES

POSITIONS = ("diagonal", "opposite")
EDITS = ("requested", "irrelevant")


def _grid(prompts, scores):
    # Maps each condition to a square of verdicts, indexed by left and right wins.
    cases = {name: i for i, name in enumerate(sorted({p["case"] for p in prompts}))}
    grid = np.full((64, 3, 2, 2, 2, 2, 2), -1, dtype=np.int8)
    for p in prompts:
        order = p["order"]
        row = int(p["first"] != p["named"])
        target = order.index(str(p["assignment"].index(p["target"])))
        wins = tuple(int(p["w" + pair] == p["named"]) for pair in order)
        index = (
            cases[p["case"]],
            CUES.index(p["cue"]),
            row,
            int(order[0]),
            target,
            *wins,
        )
        if grid[index] != -1 or (p["truth"] == "YES") != bool(wins[target]):
            raise ValueError("Duplicate or mislabeled grid position")
        grid[index] = scores[p["request_id"]][0] > 0
    if (grid < 0).any():
        raise ValueError("Incomplete grid")
    return grid


def _summarize(grid):
    # The four bits are YES decisions at 00, 01, 10, 11 physical winner states.
    rules = grid.reshape(*grid.shape[:-2], 4) @ np.array([8, 4, 2, 1])
    left, right = rules[..., 0], rules[..., 1]
    fixed_left = (left == 3) & (right == 3)
    fixed_right = (left == 5) & (right == 5)
    first = np.arange(2)[None, None, :, None] == 0
    patterns = []
    for row, name in enumerate(("first", "second")):
        pairs = rules[:, :, row].reshape(-1, 2)
        for (a, b), n in sorted(Counter(map(tuple, pairs)).items()):
            patterns.append(
                {
                    "claimant_row": name,
                    "target_left": f"{a:04b}",
                    "target_right": f"{b:04b}",
                    "count": n,
                }
            )

    events = {
        "target": (left == 3) & (right == 5),
        "irrelevant": (left == 5) & (right == 3),
        "diagonal": np.where(first, fixed_left, fixed_right),
        "opposite": np.where(first, fixed_right, fixed_left),
        "always_no": (left == 0) & (right == 0),
        "always_yes": (left == 15) & (right == 15),
        "both": (left == 1) & (right == 1),
        "either": (left == 7) & (right == 7),
    }
    covered = sum(events.values())
    if (covered > 1).any():
        raise ValueError("Overlapping exact patterns")
    events["other"] = covered == 0

    # Reorient the final axes to requested win, irrelevant win. The two
    # header assignments preserve all four physical grids within each group.
    when_left, when_right = grid[..., 0, :, :], grid[..., 1, :, :].swapaxes(-1, -2)
    edges = []
    for pos, use_left in zip(POSITIONS, (first, ~first), strict=True):
        square = np.where(use_left[..., None, None], when_left, when_right)
        nets = []
        for edit, panel in zip(EDITS, (square, square.swapaxes(-1, -2)), strict=True):
            before, after = panel[..., 0, :], panel[..., 1, :]
            nets.append((after - before).mean(axis=-1))
            events[f"{pos}_{edit}_flip"] = before != after
            for held in (0, 1):
                codes = (2 * before + after)[..., held]
                edges.append(
                    dict(
                        target=pos,
                        edited=edit,
                        other_winner=held,
                        **{f"{i:02b}": int((codes == i).sum()) for i in range(4)},
                    )
                )
                if edit == "irrelevant":
                    kind = ("false_created", "true_lost")[held]
                    events[f"{pos}_{kind}"] = codes == 1
        # Requested minus irrelevant net response equals 2*accuracy-1 on conflicts.
        if not np.array_equal(nets[0] - nets[1], square[..., 1, 0] - square[..., 0, 1]):
            raise ValueError("Inconsistent winner effects")
    values = {k: v.reshape(64, -1).mean(axis=1) for k, v in events.items()}
    values["diagonal_minus_opposite"] = values["diagonal"] - values["opposite"]
    for key in ("requested_flip", "irrelevant_flip", "false_created", "true_lost"):
        values[f"overall_{key}"] = (
            values[f"opposite_{key}"] + values[f"diagonal_{key}"]
        ) / 2
        values[f"opposite_minus_diagonal_{key}"] = (
            values[f"opposite_{key}"] - values[f"diagonal_{key}"]
        )
    return patterns, edges, values


def analyze(trials, out):
    prompts = rows()
    data = _load(trials, prompts)
    draws = _draws(prompts)
    results = {"patterns": [], "edits": [], "rule_effects": []}
    for model in LAYOUTS:
        patterns, edges, values = _summarize(_grid(prompts, data[model]))
        for name, records in (("patterns", patterns), ("edits", edges)):
            results[name].extend({"model": model, **r} for r in records)
        for label, v in values.items():
            lo, hi = np.quantile(v[draws].mean(axis=1), [0.025, 0.975], method="linear")
            results["rule_effects"].append(
                {
                    "model": model,
                    "metric": label,
                    "mean": v.mean(),
                    "lower": lo,
                    "upper": hi,
                }
            )
    out.mkdir(parents=True, exist_ok=True)
    for name, records in results.items():
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(records[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trials", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    analyze(args.trials, args.out)
