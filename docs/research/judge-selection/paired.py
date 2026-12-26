"""Check a reviewer objection using saved aggregate refits, with no item data."""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "judge-ties"


def aggregates(path, source):
    with path.open() as stream:
        out = {}
        for row in csv.DictReader(stream):
            if row["source"] != source or row["group"] != "all":
                continue
            key = row["budget"], int(row.get("rep", 0))
            if key in out:
                raise ValueError(f"Duplicate {key}")
            out[key] = np.array([float(row[x]) for x in ("ridge", "single", "cheap")])
    if not np.isfinite(list(out.values())).all():
        raise ValueError("Non-finite aggregate")
    return out


def compare(source):
    base = ROOT / "sensitivity" / source
    fixed = aggregates(ROOT / "results/summary.csv", source)
    boot = aggregates(base / "draws.csv", source)
    if set(boot) != {(b, i) for b in ("25", "all") for i in range(500)}:
        raise ValueError("Expected 500 matched refits at both budgets")
    tables = {b: np.array([boot[b, i] for i in range(500)]) for b in ("25", "all")}
    tables["all_minus_25"] = tables["all"] - tables["25"]
    with (base / "joint.csv").open() as stream:
        released = {
            (r["budget"], r["metric"]): r
            for r in csv.DictReader(stream)
            if r["source"] == source and r["group"] == "all"
        }
    draws = {}
    for b, values in tables.items():
        # Checking the saved changes too catches misalignment of the refit IDs.
        for j, label in enumerate(("ridge", "single")):
            row = released[b, "cheap_vs_" + label]
            np.testing.assert_allclose(
                np.percentile(values[:, 2] - values[:, j], [2.5, 97.5]),
                [float(row["low"]), float(row["high"])],
                rtol=0,
                atol=1e-10,
            )
        draws[b.replace("_", "-")] = values[:, 0] - values[:, 1]
    point = {b: r - s for (b, _), (r, s, _) in fixed.items()}
    point["all-minus-25"] = point["all"] - point["25"]
    for b in ("25", "50", "100", "all", "all-minus-25"):
        bounds = ["", ""]
        if b in draws:
            bounds = [f"{x:.6f}" for x in np.percentile(draws[b], [2.5, 97.5])]
        yield source, b, f"{point[b]:.6f}", *bounds


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["source", "budget", "ridge_minus_single_pp", "low_pp", "high_pp"])
    for name in ("rb2", "shp"):
        w.writerows(compare(name))
