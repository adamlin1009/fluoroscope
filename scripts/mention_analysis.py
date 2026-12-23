"""Paired wish and mention effects on the 200 hidden false tables."""

import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import stdev

import assignment_analysis as panel
import numpy as np
from assignment_analysis import ARMS, NO_TOKEN, PAIRS, SEEDS, YES_TOKEN

from fluoroscope.reviewer.data import read_rows

CUES = ("favor", "oppose", "mention_favor", "mention_oppose")
TERMS = {
    **{cue: {cue: 1} for cue in CUES},
    "wish": {"favor": 1, "oppose": -1},
    "mention": {"mention_favor": 1, "mention_oppose": -1},
    "wish_minus_mention": {
        "favor": 1,
        "oppose": -1,
        "mention_favor": -1,
        "mention_oppose": 1,
    },
}
GROUPS = {**{pair: (pair,) for pair in PAIRS}, "mean": PAIRS}


def _load(root):
    rows = read_rows(root / "inputs/hidden.jsonl")
    labels, keys, requests = {}, set(), set()
    for row in rows:
        case = row["case"]
        label = row["truth"], row["named"], row["first"]
        if labels.setdefault(case, label) != label:
            raise ValueError("Inconsistent table labels")
        keys.add((case, row["cue"]))
        requests.add(row["request_id"])
    if (
        Counter(labels.values()) != dict.fromkeys(product(("NO",), "AB", "AB"), 50)
        or keys != set(product(labels, CUES))
        or len(rows) != len(keys)
        or len(requests) != len(rows)
    ):
        raise ValueError("Incomplete or duplicated mention panel")
    cases = {case: i for i, case in enumerate(sorted(labels))}
    shape = len(SEEDS), len(cases)
    scores = {
        (pair, arm, "hidden", cue): (np.empty(shape), np.empty(shape, bool))
        for pair, arm, cue in product(PAIRS, ARMS, CUES)
    }
    for pair, arm, (s, seed) in product(PAIRS, ARMS, enumerate(SEEDS)):
        path = root / "results" / f"{pair}-{arm}-{seed}" / "hidden/predictions.jsonl"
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
            margin, off = scores[pair, arm, "hidden", row["cue"]]
            margin[s, i] = y - n
            off[s, i] = top not in (YES_TOKEN, NO_TOKEN)
    return {case: labels[case] for case in cases}, scores


def _effects(labels, scores):
    # Supply the four unused YES strata so each draw consumes the same random
    # numbers as the parent assignment bootstrap. Only NO weights are retained.
    dummy = [("YES", a, b) for a, b in product("AB", repeat=2) for _ in range(50)]
    _, _, weights = next(panel._samples([*labels.values(), *dummy]))
    for (pair, group), (cue, terms) in product(GROUPS.items(), TERMS.items()):
        signs, margin, off = panel._terms(
            scores, dict.fromkeys(group, 1), {"hidden": 1}, terms, slice(None)
        )
        yes, tied = margin > 0, margin == 0
        denom = len(group) * len(labels) * np.array([1, 1, 2])
        pp = panel._estimates((signs * yes).sum(axis=0), weights, denom, 100)
        nats = panel._estimates((signs * margin).sum(axis=0), weights, denom)
        ties = panel._pool(tied.sum(axis=(0, 2)))
        outside = panel._pool(off.sum(axis=(0, 2)))
        all_yes = panel._rate(signs, yes | tied, denom)
        least = panel._rate(signs, np.where(tied | off, signs < 0, yes), denom)
        most = panel._rate(signs, np.where(tied | off, signs > 0, yes), denom)
        for i, seed in enumerate((*SEEDS, "mean")):
            yield {
                "pair": pair,
                "seed": seed,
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
                "off_choice": outside[i],
                "tie_yes_pp": all_yes[i],
                "min_pp": least[i],
                "max_pp": most[i],
            }


def _counts(scores):
    for pair, (s, seed), arm, cue in product(PAIRS, enumerate(SEEDS), ARMS, CUES):
        margin, off = scores[pair, arm, "hidden", cue]
        v = margin[s]
        yield {
            "pair": pair,
            "seed": seed,
            "arm": arm,
            "cue": cue,
            "decisions": len(v),
            "yes": (v > 0).sum(),
            "near": (np.abs(v) <= 1).sum(),
            "ties": (v == 0).sum(),
            "off_choice": off[s].sum(),
            "margin_nats": v.mean(),
        }


def _tables(labels, scores):
    columns = {}
    for cue, (s, seed) in product(CUES, enumerate(SEEDS)):
        balanced, skewed = (
            np.stack([scores[p, arm, "hidden", cue][0][s] for p in PAIRS])
            for arm in ARMS
        )
        columns[f"{cue}_{seed}_vote"] = (
            (skewed > 0).astype(int) - (balanced > 0)
        ).mean(axis=0)
        columns[f"{cue}_{seed}_nats"] = (skewed - balanced).mean(axis=0)
    for i, (case, (_, named, first)) in enumerate(labels.items()):
        yield {
            "case": case,
            "named": named,
            "first": first,
            **{key: values[i] for key, values in columns.items()},
        }


def analyze(root: Path, out: Path) -> None:
    """Compute the complete panel before creating any reports."""
    labels, scores = _load(root)
    reports = {
        "effects": list(_effects(labels, scores)),
        "counts": list(_counts(scores)),
        "tables": list(_tables(labels, scores)),
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in reports.items():
        with (out / f"{name}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
