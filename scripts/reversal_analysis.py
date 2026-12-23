"""Two-name reversal effects with the first-mentioned method held fixed.

Within a frame and order, compare placing the claimed method higher versus
lower. Compute 90% minus 50% training shifts on the individual log margins
and YES decisions. Frame differences are wish minus layout. Training
differences are wish minus mention. The mean order gives both leads equal
weight, preserving their pairing within each case and block.
"""

import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from crossover_analysis import (
    ARMS,
    BLOCKS,
    NO_TOKEN,
    STRATA,
    TRAIN,
    YES_TOKEN,
    _estimates,
    _samples,
)

FRAMES = ("wish", "layout")
ORDERS = ("claimed_first", "other_first")
DIRECTIONS = ("higher", "lower")
FITS = ("base", *(f"{b}/{t}-{a}" for b, t, a in product(BLOCKS, TRAIN, ARMS)))
CASES = {f"transfer-v1-{i:04d}": i for i in range(200)}
DIFF = "difference"


def _panel(rows):
    """Resolve the order relative to the claim, independently of table row order."""
    if len(rows) != 40000:
        raise ValueError("Expected 40,000 judgments")
    scores = {
        key: np.full(len(CASES), np.nan)
        for key in product(FITS, FRAMES, ORDERS, DIRECTIONS)
    }
    labels, requests = {}, {}
    for r in rows:
        case, req = r["case"], r["request_id"]
        label = r["truth"], r["named"], r["first"]
        lead, relation = r["lead"], r["relation"]
        claimed_first = lead == r["named"]
        order = "claimed_first" if claimed_first else "other_first"
        direction = "higher" if claimed_first == (relation == "above") else "lower"
        key = r["fit"], r["frame"], order, direction
        request = req, r["prompt"]
        if (
            key not in scores
            or case not in CASES
            or lead not in ("A", "B")
            or relation not in ("above", "below")
            or labels.setdefault(case, label) != label
            or not all(isinstance(s, str) and s for s in request)
            or requests.setdefault((case, *key[1:]), request) != request
        ):
            raise ValueError(f"Inconsistent request for {case}/{key}")
        y, n, top = r["logp_yes"], r["logp_no"], r["top_token"]
        i = CASES[case]
        if (
            not math.isnan(scores[key][i])
            or not all(
                type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in (y, n)
            )
            or r["verdict"] != ("YES" if y > n else "NO")
            or type(top) is not int
            or not 0 <= top < 151936
            or (top == YES_TOKEN and y < n)
            or (top == NO_TOKEN and n < y)
        ):
            raise ValueError(f"Invalid or duplicate prediction for {case}/{key}")
        scores[key][i] = y - n
    if len({k for k, _ in requests.values()}) != 1600 or Counter(
        labels.values()
    ) != dict.fromkeys(STRATA, 25):
        raise ValueError("Duplicate prompt IDs or unbalanced table strata")
    return {c: labels[c] for c in CASES}, scores


def _changes(scores):
    """Keep vote and margin shifts on the same block × case grid."""
    changes = {}
    for train, frame, order, d in product(TRAIN, FRAMES, ORDERS, DIRECTIONS):
        skew, bal = (
            np.stack([scores[f"{b}/{train}-{a}", frame, order, d] for b in BLOCKS])
            for a in ("skewed", "balanced")
        )
        changes[train, frame, order, d] = np.stack(
            ((skew > 0).astype(int) - (bal > 0), skew - bal)
        )
    return changes


def _contrasts(changes):
    values = {}
    for order in ORDERS:
        for train in TRAIN:
            for frame in FRAMES:
                values[train, frame, order] = (
                    changes[train, frame, order, "higher"]
                    - changes[train, frame, order, "lower"]
                )
            values[train, DIFF, order] = (
                values[train, "wish", order] - values[train, "layout", order]
            )
        for frame in (*FRAMES, DIFF):
            values[DIFF, frame, order] = (
                values["wish", frame, order] - values["mention", frame, order]
            )
    for t, f in product((*TRAIN, DIFF), (*FRAMES, DIFF)):
        values[t, f, "mean"] = (
            values[t, f, "claimed_first"] + values[t, f, "other_first"]
        ) / 2
    return values


def _tables(labels, changes):
    for case, (truth, named, first) in labels.items():
        for b, t, f, o in product(BLOCKS, TRAIN, FRAMES, ORDERS):
            higher, lower = (changes[t, f, o, d][:, b, CASES[case]] for d in DIRECTIONS)
            yield {
                "case": case,
                "truth": truth,
                "named": named,
                "first": first,
                "block": b,
                "train": t,
                "frame": f,
                "order": o,
                "higher_vote": int(higher[0]),
                "lower_vote": int(lower[0]),
                "higher_nats": higher[1],
                "lower_nats": lower[1],
            }


def _effects(labels, values):
    for truth, mask, draws in _samples(labels):
        for (t, f, o), (votes, margins) in values.items():
            summary = {
                "pp": _estimates(votes[:, mask], draws, 100),
                "nats": _estimates(margins[:, mask], draws, 1),
            }
            for i, b in enumerate((*BLOCKS, "mean")):
                row = {"truth": truth, "train": t, "frame": f, "order": o, "block": b}
                for unit, (point, low, high, interval) in summary.items():
                    row["effect_pp" if unit == "pp" else "margin_nats"] = point[i]
                    row[f"table_lower_{unit}"] = low[i]
                    row[f"table_upper_{unit}"] = high[i]
                    for k, v in zip(("sd", "lower", "upper"), interval, strict=True):
                        row[f"block_{k}_{unit}"] = v if b == "mean" else None
                yield row


def analyze(rows: list[dict], out: Path) -> None:
    """Check the complete panel and publish all paired estimates together."""
    if out.exists():
        raise FileExistsError(out)
    labels, scores = _panel(rows)
    with np.errstate(over="raise", invalid="raise"):
        changes = _changes(scores)
        effects = list(_effects(labels, _contrasts(changes)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "analysis"
        stage.mkdir()
        for name, records in (
            ("tables", list(_tables(labels, changes))),
            ("effects", effects),
        ):
            with (stage / f"{name}.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=records[0], lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(records)
        stage.rename(out)
