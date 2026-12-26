"""Training-only precision and maximum-of-30 diagnostics. Never loads a test ballot."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm

from .release import ROOT, STUDY, prepare
from .resample import JOINT, METRICS
from .settings import ALPHA, MARGIN, OPTIMISM_DRAWS, OPTIMISM_SEED, PRIMARY
from .study import BUDGETS, JUDGES, eligible, library, target


def layout(available, inventory):
    """One different training source per row, using only pre-outcome size metadata."""
    candidates = available.sort_values(["source", "task"]).reset_index(drop=True)
    factors = np.log(candidates[["n", "clusters"]].to_numpy())
    desired = np.log(inventory[["items", "clusters"]].to_numpy())
    squared = np.square(desired[:, None] - factors[None]).sum(-1)
    groups = [g.index.to_numpy() for _, g in candidates.groupby("source", sort=True)]
    choices = np.column_stack([ix[squared[:, ix].argmin(1)] for ix in groups])
    cost = np.take_along_axis(squared, choices, axis=1)
    row, col = linear_sum_assignment(cost)
    chosen = candidates.iloc[choices[row, col]].reset_index(drop=True)
    if not chosen.source.is_unique or len(row) != len(inventory):
        raise ValueError("Not enough distinct training sources")
    return pd.concat(
        [
            inventory.iloc[row][["task", "items", "clusters"]]
            .reset_index(drop=True)
            .add_prefix("target_"),
            chosen[["task", "source", "n", "clusters"]],
        ],
        axis=1,
    )


def gap(samples, population):
    """Separate convexity of max from ratio bias due to unequal cluster sizes."""
    center = samples.mean(0)
    h = samples.max(1)
    chosen = samples.argmax(1)
    max_gap = h.mean() - center.max()
    regret = center.max() - center[chosen].mean()
    return {
        "observed": h.mean(),
        "max_of_means": center.max(),
        "optimism": max_gap,
        "selection_regret": regret,
        "winner_excess": max_gap + regret,
        "ratio_and_mc": center.max() - population.max(),
        "sd": h.std(ddof=1),
        "tied": ((samples == h[:, None]).sum(1) > 1).mean(),
    }


def optimism(task, inventory, seed):
    """A pseudo-population of whole clusters with the empirical item composition."""
    rng = np.random.default_rng([OPTIMISM_SEED, seed])
    correct = task.V == task.y[:, None]
    _, tag, sizes = np.unique(task.cluster, return_inverse=True, return_counts=True)
    matched = np.zeros((len(sizes), JUDGES), np.int64)
    np.add.at(matched, tag, correct)
    largest = int(inventory.clusters.max()) // 2
    copies = rng.integers(len(sizes), size=(OPTIMISM_DRAWS, largest))
    rows = []
    for n in sorted(set(inventory.clusters // 2)):
        ix = copies[:, :n]
        empirical = matched[ix].sum(1) / sizes[ix].sum(1)[:, None]
        rows.append(
            dict(
                task=task.name,
                source=task.source_unit,
                eval_clusters=n,
                **gap(empirical, correct.mean(0)),
            )
        )
    return rows


def contrast(arr, labels):
    return arr[..., labels.index("v")] - arr[..., labels.index("h")]


def precision(case, raw, samples):
    """Local constant-shift planning approximation, before robustness vetoes."""
    se = samples.std(ddof=1)
    delta = samples - raw
    needed = max(MARGIN, -np.quantile(delta, ALPHA))
    return {
        "case": case,
        "draws": len(samples),
        "raw": raw,
        "sd": se,
        "shift": samples.mean() - raw,
        "q025_delta": np.quantile(delta, ALPHA),
        "q975_delta": np.quantile(delta, 1 - ALPHA),
        "observed_required": needed,
        "true_for_80pct": needed + norm.ppf(0.8) * se,
        "chance_if_1pp": norm.sf((needed - 0.01) / se),
        "chance_if_2pp": norm.sf((needed - 0.02) / se),
    }


def summary(data, inventory, out):
    table = pd.DataFrame(
        [json.loads(f.read_text()) for f in sorted(data.glob("*/inventory.json"))]
    )
    if len(table) != 75 or table.source.nunique() != 56:
        raise ValueError("Only the complete training rehearsal may be used")
    analogues = layout(table, inventory)
    rows = []
    fixed = []
    joint = []
    for name in analogues.task:
        folder = data / name
        k = BUDGETS.index(PRIMARY)
        values = pd.read_csv(folder / "point.csv")
        selected = values[values.budget == PRIMARY]
        with np.load(folder / "fixed.npz") as f, np.load(folder / "refit.npz") as j:
            fgap = contrast(f["mean"][:, k], METRICS)
            jgap = contrast(j["score"].mean(1), JOINT)
            fixed.append(fgap)
            joint.append(jgap)
            rows.append(
                {
                    "task": name,
                    "point": selected.v_h.mean(),
                    "sd_fixed": fgap.std(ddof=1),
                    "sd_joint": jgap.std(ddof=1),
                    "joint_shift": jgap.mean() - selected.v_h.mean(),
                    "extra_max": (j["score"][:, :, 2] - j["score"][:, :, 3]).mean(),
                }
            )
    frame = analogues.merge(pd.DataFrame(rows), on="task", validate="one_to_one")
    frame.to_csv(out / "matches.csv", index=False)
    p = [
        precision(mode, frame.point.mean(), np.mean(t, 0))
        for mode, t in (("fixed", fixed), ("joint", joint))
    ]
    pd.DataFrame(p).to_csv(out / "resolution.csv", index=False)


def run(data, out, root=ROOT):
    prepare("train", root)
    out.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(STUDY.parent / "judge-selection/inventory.csv")
    api = library(root)
    meta = api.data.read_tasks(root / "data")
    seeds = json.loads((root / "code/protocol.json").read_text())["seeds"]
    rows = []
    for r in eligible(meta, "train"):
        rows.extend(optimism(target(root, api, r), inv, seeds[r["task"]]["split"]))
    draws = pd.DataFrame(rows)
    draws.to_csv(out / "maximum.csv", index=False)
    macro = (
        draws.groupby(["eval_clusters", "source"])
        .mean(numeric_only=True)
        .groupby("eval_clusters")
        .mean()
    )
    size = inv[["task", "clusters"]].copy()
    size["eval_clusters"] = size.clusters // 2
    size.join(macro, on="eval_clusters").to_csv(out / "sizes.csv", index=False)
    summary(data, inv, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
