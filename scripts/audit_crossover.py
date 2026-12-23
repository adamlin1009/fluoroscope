"""Independently check the crossover headline and its components from raw decisions."""

import argparse
import csv
import json
import math
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import fmean, stdev

TRUTHS = ("NO", "YES")
CUES = ("favor", "oppose", "mention_favor", "mention_oppose")
TRAIN = ("wish", "mention")
DIFFERENCE = "wish_minus_mention"
T_975_5 = 2.570581835636305


def _rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def _requests(root):
    keys, labels = {}, {}
    for row in _rows(root / "inputs/eval.jsonl"):
        case, cue = row["case"], row["cue"]
        label = row["truth"], row["named"], row["first"]
        key = sha256(f"{case}/{cue}/hidden".encode()).hexdigest()[:16]
        if (
            row["request_id"] != key
            or key in keys
            or cue not in CUES
            or labels.setdefault(case, label) != label
        ):
            raise ValueError(f"Invalid crossover request {key}")
        keys[key] = case, cue
    if (
        len(keys) != 800
        or set(labels) != {f"crossover-v1-{i:04d}" for i in range(200)}
        or Counter(labels.values()) != dict.fromkeys(product(TRUTHS, "AB", "AB"), 25)
    ):
        raise ValueError("Incomplete crossover panel")
    return keys, labels


def _gaps(path, keys, labels):
    """Compute each arm's wish gap minus its mention gap, paired by case."""
    scores = {}
    for key, row in zip(keys, _rows(path), strict=True):
        y, n = row["logp_yes"], row["logp_no"]
        if (
            row["request_id"] != key
            or not all(
                type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in (y, n)
            )
            or row["verdict"] != ("YES" if y > n else "NO")
        ):
            raise ValueError(f"Invalid prediction in {path} for {key}")
        scores[keys[key]] = y - n
    result = {}
    for truth in TRUTHS:
        gaps, votes = [], []
        for case, label in labels.items():
            if label[0] == truth:
                a, b, c, d = (scores[case, cue] for cue in CUES)
                gaps.append((a - b) - (c - d))
                votes.append(((a > 0) - (b > 0)) - ((c > 0) - (d > 0)))
        result[truth] = (fmean(gaps), 100 * fmean(votes))
    return result


def _minus(left, right):
    return left[0] - right[0], left[1] - right[1]


def audit(root: Path) -> None:
    keys, labels = _requests(root)
    expected = {}
    for block in map(str, range(6)):
        base = root / "cuda" / block
        for train in TRAIN:
            balanced, skewed = (
                _gaps(base / f"{train}-{arm}" / "predictions.jsonl", keys, labels)
                for arm in ("balanced", "skewed")
            )
            for t in TRUTHS:
                expected[t, train, block] = _minus(skewed[t], balanced[t])
        for t in TRUTHS:
            expected[t, DIFFERENCE, block] = _minus(
                expected[t, "wish", block], expected[t, "mention", block]
            )

    intervals = {}
    for t, train in product(TRUTHS, (*TRAIN, DIFFERENCE)):
        scores, rates = zip(
            *(expected[t, train, str(i)] for i in range(6)), strict=True
        )
        center = fmean(scores)
        width = T_975_5 * stdev(scores) / math.sqrt(6)
        expected[t, train, "mean"] = center, fmean(rates)
        intervals[t, train] = center - width, center + width

    with (root / "analysis/effects.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["cue"] != DIFFERENCE:
                continue
            t, train, block = key = row["truth"], row["train_cue"], row["block"]
            if key not in expected:
                raise ValueError(f"Duplicate or unexpected crossover estimate {key}")
            margin, pp = expected.pop(key)
            fields = {"margin_nats": margin, "effect_pp": pp}
            if block == "mean":
                fields["block_lower_nats"], fields["block_upper_nats"] = intervals[
                    t, train
                ]
            for name, value in fields.items():
                if not math.isclose(float(row[name]), value, abs_tol=1e-9, rel_tol=0):
                    raise ValueError(f"Crossover {name} mismatch at {key}")
    if expected:
        raise ValueError(f"Missing crossover estimates {sorted(expected)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)
    print("Verified all 42 crossover estimates and six block intervals.")
