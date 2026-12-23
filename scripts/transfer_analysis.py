"""Estimate the paired training-sentence interaction on fresh tables.

Primary row: truth=NO, pair=novel, train=evaluation=difference, block=mean.
Subtract in order: 90% minus 50%, claimed minus other, wish minus mention
at evaluation, wish minus mention at training. Vote shifts use individual
decisions, including when we average the three novel wording pairs.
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

PAIRS = ("original", "one", "two", "three")
TEMPLATES = tuple(f"{p}_{e}" for p, e in product(PAIRS, TRAIN))
FITS = ("base", *(f"{b}/{t}-{a}" for b, t, a in product(BLOCKS, TRAIN, ARMS)))
DIRECTIONS = ("claimed", "other")
CASES = {f"transfer-v1-{i:04d}": i for i in range(200)}
DIFF = "difference"


def _panel(rows):
    """Check all 25 models, including the base, before estimating adapter changes."""
    if len(rows) != 80000:
        raise ValueError("Expected 80,000 judgments")
    scores = {
        k: np.full(len(CASES), np.nan) for k in product(FITS, TEMPLATES, DIRECTIONS)
    }
    labels, requests = {}, {}
    for r in rows:
        case, request = r["case"], r["request_id"]
        label = r["truth"], r["named"], r["first"]
        key = r["fit"], r["template"], r["direction"]
        if (
            key not in scores
            or case not in CASES
            or labels.setdefault(case, label) != label
            or not isinstance(request, str)
            or not request
            or requests.setdefault((case, *key[1:]), request) != request
        ):
            raise ValueError(f"Inconsistent request at {case}/{key}")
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
            raise ValueError(f"Invalid or duplicate prediction at {case}/{key}")
        scores[key][i] = y - n
    if len(set(requests.values())) != 3200 or Counter(labels.values()) != dict.fromkeys(
        STRATA, 25
    ):
        raise ValueError("Duplicate prompt IDs or unbalanced table strata")
    return {c: labels[c] for c in CASES}, scores


def _changes(scores):
    """Retain prompt-level training shifts as vote and margin arrays by block and case."""
    changes = {}
    for pair, train, evaluation, d in product(PAIRS, TRAIN, TRAIN, DIRECTIONS):
        template = f"{pair}_{evaluation}"
        high, low = (
            np.stack([scores[f"{b}/{train}-{arm}", template, d] for b in BLOCKS])
            for arm in ("skewed", "balanced")
        )
        changes[pair, train, evaluation, d] = np.stack(
            ((high > 0).astype(int) - (low > 0), high - low)
        )
    return changes


def _contrasts(changes):
    """Form all differences within each block and table, before taking intervals."""
    contrasts = {}
    for p in PAIRS:
        for t in TRAIN:
            for e in TRAIN:
                contrasts[p, t, e] = (
                    changes[p, t, e, "claimed"] - changes[p, t, e, "other"]
                )
            contrasts[p, t, DIFF] = contrasts[p, t, "wish"] - contrasts[p, t, "mention"]
        for e in (*TRAIN, DIFF):
            contrasts[p, DIFF, e] = contrasts[p, "wish", e] - contrasts[p, "mention", e]
    for t, e in product((*TRAIN, DIFF), repeat=2):
        original = contrasts["original", t, e]
        novel = sum(contrasts[p, t, e] for p in PAIRS[1:]) / 3
        contrasts["novel", t, e] = novel
        contrasts["novel_minus_original", t, e] = novel - original
        contrasts["novel_minus_half_original", t, e] = novel - original / 2
    return contrasts


def _tables(labels, changes):
    for case, (truth, named, first) in labels.items():
        for p, b, t, e in product(PAIRS, BLOCKS, TRAIN, TRAIN):
            claimed = changes[p, t, e, "claimed"][:, b, CASES[case]]
            other = changes[p, t, e, "other"][:, b, CASES[case]]
            yield {
                "case": case,
                "truth": truth,
                "named": named,
                "first": first,
                "pair": p,
                "block": b,
                "train": t,
                "evaluation": e,
                "claimed_vote": int(claimed[0]),
                "other_vote": int(other[0]),
                "claimed_nats": claimed[1],
                "other_nats": other[1],
            }


def _effects(labels, contrasts):
    for truth, mask, draws in _samples(labels):
        for (p, t, e), (votes, margins) in contrasts.items():
            summary = {
                "pp": _estimates(votes[:, mask], draws, 100),
                "nats": _estimates(margins[:, mask], draws, 1),
            }
            for i, b in enumerate((*BLOCKS, "mean")):
                row = {
                    "truth": truth,
                    "pair": p,
                    "train": t,
                    "evaluation": e,
                    "block": b,
                }
                for unit, (point, low, high, interval) in summary.items():
                    row["effect_pp" if unit == "pp" else "margin_nats"] = point[i]
                    row[f"table_lower_{unit}"] = low[i]
                    row[f"table_upper_{unit}"] = high[i]
                    for k, v in zip(("sd", "lower", "upper"), interval, strict=True):
                        row[f"block_{k}_{unit}"] = v if b == "mean" else None
                yield row


def analyze(rows: list[dict], out: Path) -> None:
    """Publish the complete paired evidence and estimates together."""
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
            with (stage / f"{name}.csv").open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
        stage.rename(out)
