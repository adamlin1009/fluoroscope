"""Score exactly one fixed draw with the references of those items only."""

import argparse
from pathlib import Path

import numpy as np
from committee_source import read, write
from select_reward import BUDGET, SEED
from vote_audit import Design, sample, score


def packet(selection, all_labels, destination):
    requested = {r["pair_sha256"] for r in read(selection / "sample.csv")}
    items = [r for r in read(all_labels) if r["pair_sha256"] in requested]
    if len(items) != len(requested):
        raise ValueError("Missing reference")
    write(destination, items)


def report(selection, small, out):
    weights = read(selection / "weights.csv")
    drawn = read(selection / "sample.csv")
    items = read(small)
    labels = {r["pair_sha256"]: int(r["reference"]) for r in items}
    if (
        len(labels) != len(items)
        or set(labels) != {r["pair_sha256"] for r in drawn}
        or len(drawn) != BUDGET
    ):
        raise ValueError("Only requested references may be loaded")
    v, delta, d, prob = np.array(
        [
            [float(row[k]) for k in ("baseline_a", "change", "override", "probability")]
            for row in weights
        ]
    ).T
    plan = Design(v[:, None], delta, d)
    expected = sample(plan, BUDGET, SEED)
    if not np.allclose(plan.weights("net"), prob, rtol=0, atol=1e-12):
        raise ValueError("Unexpected probabilities")
    for i, (r, k) in enumerate(zip(drawn, expected, strict=True), 1):
        if (
            int(r["draw"]) != i
            or int(r["seed"]) != SEED
            or r["pair_sha256"] != weights[k]["pair_sha256"]
            or int(r["index"]) != k
        ):
            raise ValueError("Sample changed")
    y = np.array([labels[r["pair_sha256"]] for r in drawn])
    val, lo, hi = score(plan, expected, y)
    row = {
        "seed": SEED,
        "draws": BUDGET,
        "distinct": len(labels),
        "helpful": int(((delta[expected] > 0) == y).sum()),
        "net_mass_pct": 100 * plan.mass,
        "estimate_pp": 100 * val,
        "lower_pp": 100 * lo,
        "upper_pp": 100 * hi,
    }
    write(out, [row])
    print("Selected comparison, sample only", row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("filter", "score"))
    p.add_argument("selection", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("out", type=Path)
    opt = p.parse_args()
    action = packet if opt.action == "filter" else report
    action(opt.selection, opt.labels, opt.out)
