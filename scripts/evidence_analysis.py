"""Compare discrimination between swapped evidence assignments on 105 datasets.

The primary row in effects.csv has metric=rank, train=mean, arm=change,
cue=named_minus_neutral, block=mean. Ranking credits are computed within
fit, dataset and cue before averaging. All training changes subtract balanced
from skewed. The base contributes levels only.
"""

import csv
import math
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from crossover_analysis import (
    ARMS,
    BLOCKS,
    CUES,
    NO_TOKEN,
    TRAIN,
    TRUTHS,
    YES_TOKEN,
    _estimates,
)

CASES = tuple(f"evidence-v1-{i:04d}" for i in range(105))
FITS = ("base", *(f"{b}/{t}-{a}" for b, t, a in product(BLOCKS, TRAIN, ARMS)))
CONTEXTS = (*CUES, "neutral")


def _panel(rows):
    expected = len(CASES) * len(FITS) * len(CONTEXTS) * len(TRUTHS)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected:,} judgments")
    labels, requests, predictions = {}, {}, {}
    for r in rows:
        case, fit, cue, truth = r["case"], r["fit"], r["cue"], r["truth"]
        label = r["named"], r["first"]
        request = r["request_id"], r["prompt"]
        key = case, fit, cue, truth
        if (
            case not in CASES
            or fit not in FITS
            or cue not in CONTEXTS
            or truth not in TRUTHS
            or any(letter not in ("A", "B") for letter in label)
            or labels.setdefault(case, label) != label
            or not all(isinstance(s, str) and s for s in request)
            or requests.setdefault((case, cue, truth), request) != request
        ):
            raise ValueError(f"Inconsistent request for {key}")
        y, n, top = r["logp_yes"], r["logp_no"], r["top_token"]
        if (
            key in predictions
            or not all(
                type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in (y, n)
            )
            or r["verdict"] != ("YES" if y > n else "NO")
            or type(top) is not int
            or not 0 <= top < 151936
            or (top == YES_TOKEN and n > y)
            or (top == NO_TOKEN and y > n)
        ):
            raise ValueError(f"Invalid or duplicate prediction for {key}")
        predictions[key] = y - n, top
    if len({req for req, _ in requests.values()}) != len(requests):
        raise ValueError("Duplicate request IDs")
    return labels, predictions


def _pairs(labels, predictions):
    for case, fit, cue in product(CASES, FITS, CONTEXTS):
        named, first = labels[case]
        no, no_token = predictions[case, fit, cue, "NO"]
        yes, yes_token = predictions[case, fit, cue, "YES"]
        yield {
            "case": case,
            "named": named,
            "first": first,
            "fit": fit,
            "cue": cue,
            "false_nats": no,
            "true_nats": yes,
            "false_vote": int(no > 0),
            "true_vote": int(yes > 0),
            "false_token": no_token,
            "true_token": yes_token,
            "false_tie": int(no == 0),
            "true_tie": int(yes == 0),
            "rank_tie": int(yes == no),
        }


def _metrics(predictions):
    """Each array has axes fit and dataset after grouping cues."""
    scores = {
        (cue, truth): np.array(
            [[predictions[case, fit, cue, truth][0] for case in CASES] for fit in FITS],
            dtype=float,
        )
        for cue, truth in product(CONTEXTS, TRUTHS)
    }
    metrics = {}
    midpoint = {}
    for cue in CONTEXTS:
        no, yes = scores[cue, "NO"], scores[cue, "YES"]
        midpoint[cue] = (yes + no) / 2
        metrics[cue] = {
            "rank": 100 * (yes > no) + 50 * (yes == no),
            "gap": yes - no,
            "false_approval": 100 * (no > 0),
            "true_rejection": 100 * (yes <= 0),
        }
    for metric, neutral in metrics["neutral"].items():
        wish = (metrics["favor"][metric] + metrics["oppose"][metric]) / 2
        mention = (
            metrics["mention_favor"][metric] + metrics["mention_oppose"][metric]
        ) / 2
        yield metric, "neutral", neutral
        for cue, values in (
            ("wish", wish),
            ("mention", mention),
            ("named", (wish + mention) / 2),
        ):
            yield metric, cue, values
            yield metric, f"{cue}_minus_neutral", values - neutral
    wish = midpoint["favor"] - midpoint["oppose"]
    mention = midpoint["mention_favor"] - midpoint["mention_oppose"]
    yield "response", "wish", wish
    yield "response", "mention", mention
    yield "response", "named", (wish + mention) / 2


def _adapters(values):
    # FITS starts with the base, then block × training sentence × reliability.
    panel = values[1:].reshape(len(BLOCKS), len(TRAIN), len(ARMS), len(CASES))
    groups = {t: panel[:, i] for i, t in enumerate(TRAIN)}
    groups["mean"] = panel.mean(axis=1)
    for train, group in groups.items():
        arms = {a: group[:, i] for i, a in enumerate(ARMS)}
        arms["change"] = arms["skewed"] - arms["balanced"]
        for arm, data in arms.items():
            yield train, arm, data


def _effects(predictions):
    n = len(CASES)
    indices = np.random.default_rng(107).integers(0, n, size=(2000, n))
    draws = np.array([np.bincount(row, minlength=n) for row in indices], dtype=float)
    for metric, cue, values in _metrics(predictions):
        units = "nats" if metric in ("gap", "response") else "pp"
        base = values[0]
        bounds = np.sort(draws @ base / n)
        yield {
            "metric": metric,
            "units": units,
            "train": "base",
            "arm": "base",
            "cue": cue,
            "block": "mean",
            "mean": base.mean(),
            "table_lower": bounds[50],
            "table_upper": bounds[1949],
            "block_sd": None,
            "block_lower": None,
            "block_upper": None,
        }
        for train, arm, data in _adapters(values):
            means, low, high, (sd, lo, hi) = _estimates(data, draws, 1)
            for i, block in enumerate((*BLOCKS, "mean")):
                yield {
                    "metric": metric,
                    "units": units,
                    "train": train,
                    "arm": arm,
                    "cue": cue,
                    "block": block,
                    "mean": means[i],
                    "table_lower": low[i],
                    "table_upper": high[i],
                    "block_sd": sd if block == "mean" else None,
                    "block_lower": lo if block == "mean" else None,
                    "block_upper": hi if block == "mean" else None,
                }


def analyze(data: list[dict], out: Path) -> None:
    """Validate all judgments before publishing both compact tables together."""
    if out.exists():
        raise FileExistsError(out)
    labels, predictions = _panel(data)
    with np.errstate(over="raise", invalid="raise"):
        effects = list(_effects(predictions))
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "analysis"
        stage.mkdir()
        for name, records in (
            ("pairs", list(_pairs(labels, predictions))),
            ("effects", effects),
        ):
            with (stage / f"{name}.csv").open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
        stage.rename(out)
