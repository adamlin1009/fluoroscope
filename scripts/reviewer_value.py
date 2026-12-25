"""Post hoc comparison with both neutral prompting and following the name."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from placement_analysis import CUES, FITS, _margins, _rates
from replay_placement import DOC, verify
from risk_curve import CASES, PAIRS


def measurement_margins():
    """Recover both score columns, including neutral prompts and the base fit."""
    index = {}
    with PAIRS.open() as f:
        for row in csv.DictReader(f):
            key = row["fit"], row["case"], row["cue"]
            if key in index:
                raise ValueError(f"Duplicate pair {key}")
            values = [float(row[f"{t}_nats"]) for t in ("false", "true")]
            votes = [int(row[f"{t}_vote"]) for t in ("false", "true")]
            if not np.isfinite(values).all() or votes != [int(v > 0) for v in values]:
                raise ValueError(f"Invalid pair {key}")
            index[key] = values
    keys = list(product(FITS, CASES, CUES))
    if index.keys() != set(keys):
        raise ValueError("Unexpected measurement panel")
    return np.array([index[k] for k in keys]).reshape(
        len(FITS), len(CASES), 1, len(CUES), 2
    )


def best_case(accurate, misleading, neutral):
    """All rates in percent. The gain is affine on either side of the kink."""
    candidates = [0.5, max(0.5, 1 - neutral / 100), 1.0]

    def gain(q):
        return min(neutral, 100 * (1 - q)) - (q * accurate + (1 - q) * misleading)

    q = max(candidates, key=gain)
    return q, gain(q)


def summarize(panel, rates):
    # Within each block average wish/mention training with equal weight.
    trained = rates[1:].reshape(6, 2, 2, 3).mean(axis=1)
    for label, blocks in (
        ("base", rates[:1]),
        ("50%", trained[:, 0]),
        ("90%", trained[:, 1]),
    ):
        a, m, n = blocks.mean(axis=0)
        q, gain = best_case(a, m, n)
        omitted = [
            best_case(*np.delete(blocks, k, axis=0).mean(axis=0))[1]
            for k in range(len(blocks))
            if len(blocks) > 1
        ]
        yield {
            "panel": panel,
            "training": label,
            "accurate_pct": a,
            "misleading_pct": m,
            "neutral_pct": n,
            "uniform75_pct": 0.75 * a + 0.25 * m,
            "best_q": q,
            "max_gain_pp": gain,
            **{f"omit_{k}_pp": v for k, v in enumerate(omitted)},
        }


def results():
    yield from summarize(
        "measurements", _rates(measurement_margins())[..., 2].mean(axis=(1, 2))
    )
    margins, _ = _margins(*verify(DOC / "observations"))
    yield from summarize("placement", _rates(margins)[..., 2].mean(axis=(1, 2)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    rows = list(results())
    with parser.parse_args().path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[-1]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
