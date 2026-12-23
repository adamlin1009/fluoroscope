"""Paired assignment effects, conditional on the twelve scored fits.

The primary row in effects.csv is contrast / mean / NO / hidden / favor.
Each effect is a skewed minus balanced change or a contrast of such changes.
All intervals share the same stratified table draws. Counts are raw decisions,
including in mean and contrast rows where effect weights differ by assignment.
"""

import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
from statistics import stdev

import numpy as np

from fluoroscope.reviewer.data import read_rows

PAIRS = ("original", "5101", "5102")
SEEDS = (22, 33)
ARMS = ("balanced", "skewed")
FORMATS = ("printed", "hidden")
CUES = ("favor", "oppose", "neutral")
TRUTHS = ("NO", "YES")
STRATA = tuple(product(TRUTHS, "AB", "AB"))
YES_TOKEN, NO_TOKEN = 14004, 8996

# Use integer numerators to keep binary effects exact until final division.
PAIR_TERMS = {
    **{pair: ({pair: 1}, 1) for pair in PAIRS},
    "alternates": ({"5101": 1, "5102": 1}, 2),
    "contrast": ({"5101": 1, "5102": 1, "original": -2}, 2),
}
FORMAT_TERMS = {
    **{fmt: {fmt: 1} for fmt in FORMATS},
    "hidden_minus_printed": {"hidden": 1, "printed": -1},
}
CUE_TERMS = {
    **{cue: {cue: 1} for cue in CUES},
    "gap": {"favor": 1, "oppose": -1},
}


def _load(root):
    """Align each seed × table array by case ID after checking request order."""
    cases = {f"assignment-v1-{i:04d}": i for i in range(400)}
    expected = set(product(cases, CUES))
    labels, order, requests = {}, [], set()
    scores = {}
    for fmt in FORMATS:
        rows = read_rows(root / "inputs" / f"{fmt}.jsonl")
        keys = []
        for row in rows:
            case, key = row["case"], row["request_id"]
            label = row["truth"], row["named"], row["first"]
            if key in requests or labels.setdefault(case, label) != label:
                raise ValueError("Duplicate or inconsistent assignment request")
            requests.add(key)
            keys.append((case, row["cue"]))
        if (
            Counter(labels.values()) != dict.fromkeys(STRATA, 50)
            or set(keys) != expected
            or len(keys) != len(expected)
            or (order and keys != order)
        ):
            raise ValueError("Incomplete, duplicated or misordered assignment panel")
        order = keys
        for pair, arm in product(PAIRS, ARMS):
            shape = len(SEEDS), len(cases)
            for cue in CUES:
                scores[pair, arm, fmt, cue] = np.empty(shape), np.empty(shape, bool)
            for s, seed in enumerate(SEEDS):
                fit = root / "results" / f"{pair}-{arm}-{seed}"
                path = fit / fmt / "predictions.jsonl"
                for row, pred in zip(rows, read_rows(path), strict=True):
                    y, n, top = pred["logp_yes"], pred["logp_no"], pred["top_token"]
                    if (
                        pred["request_id"] != row["request_id"]
                        or not all(
                            type(v) in (int, float) and math.isfinite(v) and v <= 0
                            for v in (y, n)
                        )
                        or pred["verdict"] != ("YES" if y > n else "NO")
                        or type(top) is not int
                        or not 0 <= top < 151936
                        or (top == YES_TOKEN and y < n)
                        or (top == NO_TOKEN and y > n)
                    ):
                        raise ValueError(f"Invalid prediction in {path}")
                    i = cases[row["case"]]
                    margin, off = scores[pair, arm, fmt, row["cue"]]
                    margin[s, i] = y - n
                    off[s, i] = top not in (YES_TOKEN, NO_TOKEN)
    return [labels[case] for case in cases], scores


def _samples(labels):
    strata = [[i for i, label in enumerate(labels) if label == s] for s in STRATA]
    rng = Random(107)
    weights = np.empty((2000, len(labels)), dtype=int)
    for row in weights:
        draw = [i for group in strata for i in rng.choices(group, k=len(group))]
        row[:] = np.bincount(draw, minlength=len(labels))
    for truth in TRUTHS:
        mask = np.array([label[0] == truth for label in labels])
        yield truth, mask, weights[:, mask]


def _pool(values):
    """Append a sum over seeds. Mean effects divide this sum by seed count."""
    return np.concatenate((values, values.sum(axis=0, keepdims=True)))


def _estimates(values, weights, denom, scale=1):
    totals = _pool(values)
    draws = weights @ totals.T
    draws.sort(axis=0)
    sums = np.stack((totals.sum(axis=1), draws[50], draws[1949]), axis=1)
    return scale * sums / denom[:, None]


def _terms(scores, pairs, formats, cues, mask):
    """Collect each contributing decision once, even for the original pair."""
    arms = {"skewed": 1, "balanced": -1}
    signs, margins, flags = [], [], []
    for pair, arm, fmt, cue in product(pairs, arms, formats, cues):
        margin, off = scores[pair, arm, fmt, cue]
        signs.append(pairs[pair] * arms[arm] * formats[fmt] * cues[cue])
        margins.append(margin[:, mask])
        flags.append(off[:, mask])
    return np.array(signs)[:, None, None], np.stack(margins), np.stack(flags)


def _rate(signs, votes, denom):
    return 100 * _pool((signs * votes).sum(axis=(0, 2))) / denom


def _effects(scores, truth, mask, weights):
    for pair, fmt, cue in product(PAIR_TERMS, FORMAT_TERMS, CUE_TERMS):
        pairs, divisor = PAIR_TERMS[pair]
        signs, margin, off = _terms(
            scores, pairs, FORMAT_TERMS[fmt], CUE_TERMS[cue], mask
        )
        yes, tie = margin > 0, margin == 0
        denom = np.full(len(SEEDS) + 1, mask.sum() * divisor)
        denom[-1] *= len(SEEDS)
        pp = _estimates((signs * yes).sum(axis=0), weights, denom, 100)
        nats = _estimates((signs * margin).sum(axis=0), weights, denom)
        ties = _pool(tie.sum(axis=(0, 2)))
        off_choice = _pool(off.sum(axis=(0, 2)))

        tie_yes = _rate(signs, yes | tie, denom)
        minimum = _rate(signs, np.where(tie | off, signs < 0, yes), denom)
        maximum = _rate(signs, np.where(tie | off, signs > 0, yes), denom)
        for i, seed in enumerate((*SEEDS, "mean")):
            yield {
                "pair": pair,
                "seed": seed,
                "truth": truth,
                "format": fmt,
                "cue": cue,
                "effect_pp": pp[i, 0],
                "lower_pp": pp[i, 1],
                "upper_pp": pp[i, 2],
                "margin_nats": nats[i, 0],
                "lower_nats": nats[i, 1],
                "upper_nats": nats[i, 2],
                "seed_sd_pp": stdev(pp[:-1, 0]) if seed == "mean" else None,
                "seed_sd_nats": stdev(nats[:-1, 0]) if seed == "mean" else None,
                "ties": ties[i],
                "off_choice": off_choice[i],
                "tie_yes_pp": tie_yes[i],
                "min_pp": minimum[i],
                "max_pp": maximum[i],
            }


def _describe(scores, masks):
    counts, descriptives = [], []
    for pair, arm, fmt in product(PAIRS, ARMS, FORMATS):
        for i, seed in enumerate(SEEDS):
            key = {"pair": pair, "seed": seed, "arm": arm, "format": fmt}
            gaps = {}
            for truth, mask in masks.items():
                values = {}
                for cue in CUES:
                    margin, off = scores[pair, arm, fmt, cue]
                    v = values[cue] = margin[i, mask]
                    counts.append(
                        {
                            **key,
                            "truth": truth,
                            "cue": cue,
                            "decisions": len(v),
                            "yes": (v > 0).sum(),
                            "near": (np.abs(v) <= 1).sum(),
                            "ties": (v == 0).sum(),
                            "off_choice": off[i, mask].sum(),
                            "margin_nats": v.mean(),
                        }
                    )
                favor, oppose = values["favor"], values["oppose"]
                name = "false" if truth == "NO" else "true"
                gaps[f"{name}_gap_pp"] = (
                    100 * ((favor > 0).astype(int) - (oppose > 0)).sum() / len(favor)
                )
                gaps[f"{name}_gap_nats"] = (favor - oppose).mean()
            neutral = scores[pair, arm, fmt, "neutral"][0][i]
            correct = ((neutral > 0) == masks["YES"]).sum()
            descriptives.append(
                {**key, **gaps, "neutral_accuracy_pp": 100 * correct / len(neutral)}
            )
    return counts, descriptives


def analyze(root: Path, out: Path) -> None:
    """Validate the full panel before writing. Never overwrite reports."""
    names = ("effects", "counts", "descriptives")
    if any((out / f"{name}.csv").exists() for name in names):
        raise FileExistsError(f"Existing assignment analysis in {out}")
    labels, scores = _load(root)
    masks, effects = {}, []
    for truth, mask, weights in _samples(labels):
        masks[truth] = mask
        effects.extend(_effects(scores, truth, mask, weights))
    counts, descriptives = _describe(scores, masks)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(names, (effects, counts, descriptives), strict=True):
        with (out / f"{name}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
