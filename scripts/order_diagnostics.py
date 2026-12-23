"""Post-review checks on saved decisions. No extra training or scoring."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random

import numpy as np
import wording
from order_analysis import FITS
from order_inputs import ORDERS
from order_supplement import summarize
from wording_report import _csv


def layout(rows):
    """Keep complete order and cue sets, one row per source table and fit."""
    scores = defaultdict(dict)
    evidence = {}
    labels = {}
    for row in rows:
        case = row["case"]
        truth = row["truth"]
        order = row["order"]
        pair = (case, order)
        if labels.setdefault(case, truth) != truth:
            raise ValueError("Inconsistent ground truth")
        if pair not in evidence:
            values = {
                s[0]: list(map(int, s.split(" | ")[1:]))
                for s in row["prompt"].splitlines()[3:5]
            }
            evidence[pair] = [
                a - b
                for a, b in zip(
                    values[row["named"]],
                    values["B" if row["named"] == "A" else "A"],
                    strict=True,
                )
            ]
        key = (row["fit"], case, order)
        cue = row["template"], row["direction"]
        if cue in scores[key]:
            raise ValueError("Duplicate decision")
        scores[key][cue] = row["logp_yes"] - row["logp_no"]
    ids = sorted(labels)
    cues = [(t, d) for t in ("win", "mention") for d in ("claimed", "other")]
    if len(rows) != len(FITS) * len(ids) * 24:
        raise ValueError("Wrong coverage")
    x = np.array([[evidence[c, o] for o in ORDERS] for c in ids], dtype=float)
    y = np.array(
        [
            [[[scores[f, c, o][k] for k in cues] for o in ORDERS] for c in ids]
            for f in FITS
        ]
    )
    if not np.isfinite(y).all() or not np.all(
        (x.mean(axis=(1, 2)) > 0) == [labels[c] == "YES" for c in ids]
    ):
        raise ValueError("Invalid scores or evidence")
    return ids, np.array([labels[c] for c in ids]), x, y


def slopes(x, y):
    """Fit across tables and within tables. Relative slopes sum to zero."""
    target = y.mean(axis=-1)
    z = x.reshape(-1, 3)
    design = np.column_stack((np.ones(len(z)), z))
    if np.linalg.matrix_rank(design) != 4:
        raise ValueError("Need variation in means as well as positions")
    residual = (x - x.mean(axis=1, keepdims=True)).reshape(-1, 3)
    for fit, v in zip(FITS, target, strict=True):
        coeff = np.linalg.lstsq(design, v.ravel(), rcond=None)[0]
        centered = (v - v.mean(axis=1, keepdims=True)).ravel()
        rel = np.linalg.lstsq(residual, centered, rcond=1e-10)[0]
        if not np.allclose(coeff[1:] - coeff[1:].mean(), rel):
            raise ValueError("Unbalanced design")
        yield {
            "fit": fit,
            "intercept": coeff[0],
            **{f"run{i + 1}": a for i, a in enumerate(coeff[1:])},
            **{f"centered{i + 1}": a for i, a in enumerate(rel)},
        }


def summaries(truths, scores):
    """All permutation averages use the original claim and a fixed cue."""
    rng = Random(117)
    for truth in ("NO", "YES"):
        y = scores[:, truths == truth]
        n = y.shape[1]
        draws = np.array(
            [[int(rng.random() * n) for _ in range(n)] for _ in range(2000)]
        )

        def add(name, units, v, truth=truth, n=n, draws=draws):
            avg, tlo, thi, blo, bhi = summarize(v, draws)
            return {
                "truth": truth,
                "metric": name,
                "units": units,
                "n": n,
                "mean": avg,
                "table_lower": tlo,
                "table_upper": thi,
                "block_lower": blo,
                "block_upper": bhi,
                **{f"block{j}": s for j, s in enumerate(v.mean(axis=1)) if len(v) > 1},
            }

        for units, values in (("points", 100.0 * (y > 0)), ("nats", y)):
            arms = values[1:].reshape(6, 4, n, 6, 4).mean(axis=3)
            effect = arms[:, 1] - arms[:, 0] - arms[:, 3] + arms[:, 2]
            yield add(
                "naming",
                units,
                (effect[:, :, 0] - effect[:, :, 1] + effect[:, :, 2] - effect[:, :, 3])
                / 2,
            )
            yield add(
                "error", units, effect.mean(axis=-1) * (1 if truth == "NO" else -1)
            )
        original = y[:, :, ORDERS.index("123"), :]
        for name, val in (
            ("original", original),
            ("averaged", y.mean(axis=2)),
            ("random_order", y),
        ):
            mistakes = ((val > 0) != (truth == "YES")).reshape(25, n, -1).mean(
                axis=2
            ) * 100
            if name == "original":
                baseline = mistakes
            for which, group in (
                ("adapters", mistakes[1:].reshape(6, 4, n).mean(axis=1)),
                ("base", mistakes[:1]),
            ):
                yield add(which + "_" + name, "points", group)
            if name == "averaged":
                delta = mistakes - baseline
                yield add(
                    "adapters_change", "points", delta[1:].reshape(6, 4, n).mean(axis=1)
                )
                yield add("base_change", "points", delta[:1])


def export(rows, folder):
    ids, truth, x, y = layout(rows)
    if len(ids) != 103:
        raise ValueError("Expected 103 selected tables")
    folder.mkdir(parents=True, exist_ok=False)
    _csv(folder / "slopes.csv", list(slopes(x, y)))
    _csv(folder / "diagnostics.csv", list(summaries(truth, y)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = wording.io.ROOT / "order-v1"
    _, plan, _, groups = wording.checked(root, args.pin)
    data, _, _ = wording.verified(root, plan, args.pin, groups)
    export(data, args.out)
