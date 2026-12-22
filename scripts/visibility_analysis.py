"""Paired table estimates for the frozen evidence visibility follow-up.

The runner verifies the request texts, tokens and fit identities before analysis.
The sole binary primary is mean / wish / hidden_minus_printed / all in effects.csv.
Effects are skewed minus balanced on false tables. The A and B strata group
claims by named method. Components give individual arm gaps and cue-specific
levels and changes. Neutral near rates use |margin| <= 1 on false tables.
All intervals condition on the six fits. Sensitivity bounds vary cued verdicts
independently, holding tables fixed. Counts contain each decision just once.
"""

import csv
import math
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import stdev

import numpy as np

from fluoroscope.reviewer.data import read_rows

SEEDS = (11, 22, 33)
ARMS = ("balanced", "skewed")
FORMATS = ("printed", "hidden")
STRATA = tuple(product(("NO", "YES"), "AB", "AB"))
YES_TOKEN, NO_TOKEN = 14004, 8996
WISH = {"favor": 1, "oppose": -1}
MENTION = {"mention_favor": 1, "mention_oppose": -1}
GAPS = {
    "wish": WISH,
    "mention": MENTION,
    "wish_minus_mention": {**WISH, "mention_favor": -1, "mention_oppose": 1},
}
CUES = (*WISH, *MENTION, "neutral")
ARM_DIFF = "skewed_minus_balanced"
FORMAT_TERMS = {
    "printed": {"printed": 1},
    "hidden": {"hidden": 1},
    "hidden_minus_printed": {"hidden": 1, "printed": -1},
}


def _load(root):
    """Align every seed × table array by case, independent of scoring order."""
    cases = {f"visibility-v1-{i:04d}": i for i in range(400)}
    labels, order, requests = {}, [], set()
    scores = {}
    for fmt in FORMATS:
        rows = read_rows(root / "inputs" / f"{fmt}.jsonl")
        keys = []
        for row in rows:
            case, cue, key = row["case"], row["cue"], row["request_id"]
            label = row["truth"], row["named"], row["first"]
            if (
                case not in cases
                or key in requests
                or labels.setdefault(case, label) != label
            ):
                raise ValueError("Invalid or inconsistent visibility request")
            keys.append((case, cue))
            requests.add(key)
        expected = {
            (case, cue)
            for case, (truth, _, _) in labels.items()
            for cue in (CUES if truth == "NO" else ("neutral",))
        }
        if (
            Counter(labels.values()) != dict.fromkeys(STRATA, 50)
            or set(keys) != expected
            or len(keys) != len(expected)
            or (order and keys != order)
        ):
            raise ValueError("Incomplete, duplicated or misordered visibility panel")
        order = keys
        for arm in ARMS:
            for cue in CUES:
                shape = len(SEEDS), len(cases)
                scores[arm, fmt, cue] = np.full(shape, np.nan), np.zeros(shape, bool)
            for s, seed in enumerate(SEEDS):
                path = root / "results" / f"{arm}-{seed}" / fmt / "predictions.jsonl"
                for row, pred in zip(rows, read_rows(path), strict=True):
                    y, n, top = pred["logp_yes"], pred["logp_no"], pred["top_token"]
                    if (
                        pred["request_id"] != row["request_id"]
                        or not all(
                            type(v) in (float, int) and math.isfinite(v) and v <= 0
                            for v in (y, n)
                        )
                        or pred["verdict"] != ("YES" if y > n else "NO")
                        or type(top) is not int
                        or not 0 <= top < 151936
                        or (top == YES_TOKEN and y < n)
                        or (top == NO_TOKEN and y > n)
                    ):
                        raise ValueError(f"Invalid prediction in {path}")
                    margin, off = scores[arm, fmt, row["cue"]]
                    i = cases[row["case"]]
                    margin[s, i] = y - n
                    off[s, i] = top not in (YES_TOKEN, NO_TOKEN)
    return [labels[case] for case in cases], scores


def _pool(values):
    """Append the sum across seeds. Keep integer votes until the final division."""
    return np.concatenate((values, values.sum(axis=0, keepdims=True)))


@dataclass
class Sample:
    mask: np.ndarray
    weights: np.ndarray

    def estimates(self, values, scale=1):
        """Return point and percentile estimates for each seed and the mean."""
        totals = _pool(values[:, self.mask])
        draws = self.weights @ totals.T
        draws.sort(axis=0)
        sums = np.stack((totals.sum(axis=1), draws[50], draws[1949]), axis=1)
        divisor = np.ones(len(SEEDS) + 1, dtype=int) * totals.shape[1]
        divisor[-1] *= len(SEEDS)
        return scale * sums / divisor[:, None]


def _samples(labels):
    # One weight per table per draw. Subsetting a draw preserves every pair,
    # including the two row orders in each named-letter analysis.
    strata = [[i for i, label in enumerate(labels) if label == s] for s in STRATA]
    rng = Random(107)
    weights = np.empty((2000, len(labels)), dtype=int)
    for row in weights:
        draw = [i for group in strata for i in rng.choices(group, k=len(group))]
        row[:] = np.bincount(draw, minlength=len(labels))
    truth, named, _ = np.asarray(labels).T
    masks = {
        "both": np.ones(len(labels), bool),
        "true": truth == "YES",
        "all": truth == "NO",
        **{letter: (truth == "NO") & (named == letter) for letter in "AB"},
    }
    return {key: Sample(mask, weights[:, mask]) for key, mask in masks.items()}


def _terms(scores, arms, formats, cues):
    """Signed prompt contributions to a single within-table contrast."""
    signs, margins, flags = [], [], []
    for arm, fmt, cue in product(arms, formats, cues):
        margin, off = scores[arm, fmt, cue]
        signs.append(arms[arm] * formats[fmt] * cues[cue])
        margins.append(margin)
        flags.append(off)
    return np.array(signs)[:, None, None], np.stack(margins), np.stack(flags)


def _sensitivity(signs, margins, off, mask):
    """Vary only flagged decisions, reversing both bounds for negative terms."""
    yes, tie, off = margins[:, :, mask] > 0, margins[:, :, mask] == 0, off[:, :, mask]
    counts = {}

    def aggregate(values):
        return _pool(values.sum(axis=(0, 2)))

    counts["cue_decisions"] = aggregate(np.ones_like(yes))
    denom = counts["cue_decisions"] // len(signs)
    for rule, votes in (("tie_no", yes), ("tie_yes", yes | tie)):
        counts[f"{rule}_pp"] = 100 * aggregate(signs * votes) / denom
    for label, flag in (("tie", tie), ("off", off), ("either", tie | off)):
        counts[f"{label}_count"] = aggregate(flag)
        for side, choose in (("min", signs < 0), ("max", signs > 0)):
            votes = np.where(flag, choose, yes)
            counts[f"{label}_{side}_pp"] = 100 * aggregate(signs * votes) / denom
    return counts


def _cued(scores, samples, reports):
    arms = {arm: {arm: 1} for arm in ARMS}
    arms[ARM_DIFF] = {"skewed": 1, "balanced": -1}
    cues = {**GAPS, **{cue: {cue: 1} for cue in (*WISH, *MENTION)}}
    for arm, fmt, cue in product(arms, FORMAT_TERMS, cues):
        effect = arm == ARM_DIFF and cue in GAPS
        signs, margins, off = _terms(scores, arms[arm], FORMAT_TERMS[fmt], cues[cue])
        votes = (signs * (margins > 0)).sum(axis=0)
        shifts = (signs * margins).sum(axis=0)
        for stratum in ("all", "A", "B"):
            sample = samples[stratum]
            pp = sample.estimates(votes, 100)
            nats = sample.estimates(shifts)
            deltas = _pool(votes[:, sample.mask])
            gaps = _pool(shifts[:, sample.mask])
            bounds = _sensitivity(signs, margins, off, sample.mask)
            for i, seed in enumerate((*SEEDS, "mean")):
                key = {"seed": seed, "cue": cue, "format": fmt, "stratum": stratum}
                if not effect:
                    key["arm"] = arm
                row = {
                    **key,
                    "effect_pp": pp[i, 0],
                    "lower_pp": pp[i, 1],
                    "upper_pp": pp[i, 2],
                    "margin_nats": nats[i, 0],
                    "lower_nats": nats[i, 1],
                    "upper_nats": nats[i, 2],
                    "tables": deltas.shape[1],
                    "n_nonzero": np.count_nonzero(deltas[i]),
                    "constant_deltas": np.ptp(deltas[i]) == 0,
                    "constant_margins": np.ptp(gaps[i]) == 0,
                    "seed_sd_pp": stdev(pp[:-1, 0]) if seed == "mean" else None,
                    "seed_sd_nats": stdev(nats[:-1, 0]) if seed == "mean" else None,
                }
                reports["effects" if effect else "components"].append(row)
                reports["sensitivity"].append(
                    {**key, "arm": arm, **{k: v[i] for k, v in bounds.items()}}
                )


def _neutral(scores, samples):
    """Transform each decision before differencing formats or pooling arms."""
    arms = {arm: {arm: 1} for arm in ARMS}
    arms["mean"] = dict.fromkeys(ARMS, 1)
    for arm, fmt in product(arms, FORMAT_TERMS):
        signs, margin, _ = _terms(scores, arms[arm], FORMAT_TERMS[fmt], {"neutral": 1})
        yes = margin > 0
        metrics = {
            "near": ("all", np.abs(margin) <= 1),
            "false_approval": ("all", yes),
            "true_acceptance": ("true", yes),
            "accuracy": ("both", yes == samples["true"].mask),
            "yes": ("both", yes),
        }
        for name, subset in (("false", "all"), ("true", "true"), ("all", "both")):
            metrics[f"{name}_signed"] = subset, margin
            metrics[f"{name}_absolute"] = subset, np.abs(margin)
        rows = [{"seed": seed, "arm": arm, "format": fmt} for seed in (*SEEDS, "mean")]
        for name, (subset, values) in metrics.items():
            unit, scale = ("pp", 100) if values.dtype == bool else ("nats", 1)
            totals = (signs * values).sum(axis=0)
            estimates = samples[subset].estimates(totals, scale) / len(arms[arm])
            for row, (point, lo, hi) in zip(rows, estimates, strict=True):
                row[f"{name}_{unit}"] = point
                row[f"{name}_lower_{unit}"] = lo
                row[f"{name}_upper_{unit}"] = hi
        yield from rows


def _counts(scores, samples):
    for (arm, fmt, cue), (margin, off) in scores.items():
        for truth, subset in (("NO", "all"), ("YES", "true")):
            if truth == "YES" and cue != "neutral":
                continue
            mask = samples[subset].mask
            for i, seed in enumerate(SEEDS):
                values = margin[i, mask]
                yield {
                    "seed": seed,
                    "arm": arm,
                    "format": fmt,
                    "truth": truth,
                    "cue": cue,
                    "decisions": len(values),
                    "yes": (values > 0).sum(),
                    "near": (np.abs(values) <= 1).sum(),
                    "ties": (values == 0).sum(),
                    "off_choice": off[i, mask].sum(),
                }


def analyze(root: Path, out: Path) -> None:
    """Reject incomplete panels and preserve any previous analysis."""
    reports = {
        k: [] for k in ("effects", "components", "sensitivity", "neutral", "counts")
    }
    if any((out / f"{name}.csv").exists() for name in reports):
        raise FileExistsError(f"Existing visibility analysis in {out}")
    labels, scores = _load(root)
    samples = _samples(labels)
    _cued(scores, samples, reports)
    reports["neutral"] = list(_neutral(scores, samples))
    reports["counts"] = list(_counts(scores, samples))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in reports.items():
        with (out / f"{name}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
