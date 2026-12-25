"""Post hoc falsification check on the six named-column permutations."""

import argparse
import csv
from pathlib import Path

import crossover_io as io
import numpy as np
from centered_analysis import DOC, GPU_RECEIPT, interval, read_rows
from layout_worker import ORDER


def contrast(center, first, last):
    """All inputs are n×2 margin matrices in (early, late) order."""

    def shift(a):
        return a[:, 0] - a[:, 1]

    actual = shift(center)
    prediction = shift(first) + shift(last)
    residual = actual - prediction
    edge_difference = shift((last > 0).astype(int)) - shift((first > 0).astype(int))
    return {
        "center": actual,
        "edge_sum": prediction,
        "residual": residual,
        "absolute_residual": np.abs(residual),
        "absolute_center": np.abs(actual),
        "last_minus_first_approval_shift": edge_difference,
    }


def replay(path):
    cases = io.read(DOC / "cases.json")
    draws = np.random.default_rng(1105).integers(len(cases), size=(10000, len(cases)))
    root = DOC / "observations/gpu"
    if io.sha(root / "complete.json") != GPU_RECEIPT:
        raise ValueError("Wrong score receipt")
    results = []
    for model in ORDER:
        file = root / (model + ".jsonl")
        if io.sha(file) != io.read(root / "complete.json")["files"][file.name]:
            raise ValueError("Wrong scores")
        scores = {
            r["request_id"]: r["logp_yes"] - r["logp_no"]
            for r in read_rows(file)
            if "verdict" in r
        }
        for variant in ("false", "edit"):
            grid = [
                np.array(
                    [
                        [
                            scores[f"{c['index']:03}-{mode}-{variant}-{o}-direct"]
                            for o in ("early", "late")
                        ]
                        for c in cases
                    ]
                )
                for mode in ("main", "first", "last")
            ]
            for measure, values in contrast(*grid).items():
                lo, hi = interval(values, draws)
                results.append([model, variant, measure, values.mean(), lo, hi])
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "variant", "measure", "mean", "lo", "hi"])
        w.writerows(results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    replay(cli.parse_args().out)
