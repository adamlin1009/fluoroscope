"""Report deterministic limitations of the fitted rules from the saved tables."""

import argparse
from pathlib import Path

import numpy as np
from committee_source import read, write


def bounds(rows):
    """Any pilot maximizer requires a second call on every panel-strict draw."""
    v = rows["all"]
    p = rows["panel_strict"]["fraction"]
    minimum = 1 + p
    lower = v["worst_erm"] - v["single"]
    upper = v["best_erm"] - v["single"]
    for key in ("weighted", "delegate", "cheap"):
        gap = v[key] - v["single"]
        if not (
            lower - 1e-9 <= gap <= upper + 1e-9 and v[key + "_calls"] >= minimum - 1e-9
        ):
            raise ArithmeticError("Outside the necessary bounds")
    if not 0 <= p <= 1:
        raise ValueError("Invalid share")
    return {
        "calls_at_least": minimum,
        "cheap_calls_above_minimum": v["cheap_calls"] - minimum,
        "lowest_vs_single": lower,
        "highest_vs_single": upper,
    }


def numeric(row):
    return {
        k: float(v)
        for k, v in row.items()
        if k
        in (
            "fraction",
            "weighted",
            "delegate",
            "cheap",
            "single",
            "worst_erm",
            "best_erm",
            "weighted_calls",
            "delegate_calls",
            "cheap_calls",
        )
        and v
    }


def run(root, out):
    point = {}
    for r in read(root / "results/summary.csv"):
        if r["group"] in ("panel_strict", "all"):
            point.setdefault((r["source"], r["budget"]), {})[r["group"]] = numeric(r)
    samples = {}
    for src in ("rb2", "shp"):
        for r in read(root / f"sensitivity/{src}/draws.csv"):
            if r["source"] != src:
                raise ValueError("Wrong source")
            if r["group"] in ("panel_strict", "all"):
                samples.setdefault((src, r["budget"]), {}).setdefault(
                    int(r["rep"]), {}
                )[r["group"]] = numeric(r)
    records = []
    for (src, budget), v in point.items():
        sample = samples.get((src, budget), {})
        if budget in ("25", "all") and sorted(sample) != list(range(500)):
            raise ValueError("Missing refits")
        draws = [bounds(x) for x in sample.values()]
        for k, estimate in bounds(v).items():
            q = (
                np.quantile([row[k] for row in draws], [0.025, 0.5, 0.975])
                if draws
                else [""] * 3
            )
            records.append(
                {
                    "source": src,
                    "budget": budget,
                    "bound": k,
                    "point": estimate,
                    "low": q[0],
                    "median": q[1],
                    "high": q[2],
                    "refits": len(draws),
                }
            )
    out.mkdir(parents=True)
    write(out / "constraints.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    run(a.root, a.out)
