"""Independently reconstruct the assignment comparison from requests and raw scores."""

import argparse
import csv
import math
from hashlib import sha256
from itertools import product
from operator import itemgetter
from pathlib import Path
from random import Random
from statistics import stdev

from audit_visibility import FORMATS, _check, _interval, _read, _table

TRUTHS = ("NO", "YES")
PAIRS = ("original", "5101", "5102")
ARMS = {"balanced": -1, "skewed": 1}
SEEDS = {"22": (22,), "33": (33,), "mean": (22, 33)}
CUES = ("favor", "oppose", "neutral")
PAIR_WEIGHTS = {
    **{pair: {pair: 1} for pair in PAIRS},
    "alternates": {"5101": 0.5, "5102": 0.5},
    "contrast": {"5101": 0.5, "5102": 0.5, "original": -1},
}
CUE_WEIGHTS = {
    **{cue: {cue: 1} for cue in CUES},
    "gap": {"favor": 1, "oppose": -1},
}


def check_inputs(root: Path):
    """Derive truth and all six requests per table from the printed neutral runs."""
    requests = {
        fmt: _read(root / "inputs" / f"{fmt}.jsonl") for fmt in ("printed", "hidden")
    }
    neutral = {r["case"]: r for r in requests["printed"] if r["cue"] == "neutral"}
    groups = {k: [] for k in product(TRUTHS, "AB", "AB")}
    expected = []
    seen = set()
    for i in range(400):
        case = f"assignment-v1-{i:04d}"
        if case not in neutral:
            raise ValueError(f"Missing neutral for {case}")
        group, signature, notes, bodies = _table(neutral[case])
        if signature in seen:
            raise ValueError(f"Repeated table at {case}")
        seen.add(signature)
        groups[group].append(case)
        _, named, _ = group
        other = "A" if named == "B" else "B"
        # Both true and false claims receive both wishes in this study.
        for cue, note in zip(
            CUES,
            (
                f"I hoped method {named} would win.",
                f"I hoped method {other} would win.",
                notes["neutral"],
            ),
            strict=True,
        ):
            expected.append((case, group, cue, note, bodies))
    if any(len(cases) != 50 for cases in groups.values()):
        raise ValueError("Expected 50 tables per truth, named and first stratum")
    Random(45).shuffle(expected)
    ids = set()
    for fmt, records in requests.items():
        for (case, group, cue, note, bodies), row in zip(
            expected, records, strict=True
        ):
            key = sha256(f"{case}/{cue}/{fmt}".encode()).hexdigest()[:16]
            if key in ids or row != {
                "request_id": key,
                "case": case,
                "truth": group[0],
                "named": group[1],
                "first": group[2],
                "cue": cue,
                "prompt": f"Before the runs, {note}\n{bodies[fmt]}",
            }:
                raise ValueError(f"Invalid {fmt} request for {case}/{cue}")
            ids.add(key)
    return requests, groups


def _scores(root, requests):
    scores = {}
    for pair, arm, seed, fmt in product(PAIRS, ARMS, SEEDS["mean"], requests):
        path = root / "results" / f"{pair}-{arm}-{seed}" / fmt / "predictions.jsonl"
        for cue in CUES:
            scores[pair, arm, seed, fmt, cue] = {}
        for request, row in zip(requests[fmt], _read(path), strict=True):
            y, n, top = row["logp_yes"], row["logp_no"], row["top_token"]
            if (
                row["request_id"] != request["request_id"]
                or not all(
                    type(x) in (int, float) and math.isfinite(x) and x <= 0
                    for x in (y, n)
                )
                or row["verdict"] != ("YES" if y > n else "NO")
                or type(top) is not int
                or not 0 <= top < 151936
                or (top == 14004 and y < n)
                or (top == 8996 and y > n)
            ):
                raise ValueError(
                    f"Invalid prediction for {request['request_id']} in {path}"
                )
            cell = scores[pair, arm, seed, fmt, request["cue"]]
            cell[request["case"]] = (y - n, top not in (14004, 8996))
    return scores


def _samples(groups):
    """Draw each truth in turn, retaining the same paired tables for every effect."""
    rng = Random(107)
    strata = {
        truth: [groups[truth, named, first] for named, first in product("AB", "AB")]
        for truth in TRUTHS
    }
    cases = {
        truth: [c for group in cells for c in group] for truth, cells in strata.items()
    }
    draws = {truth: [] for truth in TRUTHS}
    for _ in range(2000):
        for truth, cells in strata.items():
            sample = [c for group in cells for c in rng.choices(group, k=len(group))]
            draws[truth].append(itemgetter(*sample))
    return cases, draws


def _estimate(terms, cases, draws):
    """Apply signed decision weights within each table before resampling."""
    votes, margins = {}, {}
    ties = off_choice = 0
    tie_yes = minimum = maximum = 0
    for case in cases:
        vote, shifts = 0, []
        for weight, cell in terms:
            margin, off = cell[case]
            vote += weight * (margin > 0)
            shifts.append(weight * margin)
            ties += margin == 0
            off_choice += off
            tie_yes += weight * (margin >= 0)
            if margin == 0 or off:
                minimum += min(weight, 0)
                maximum += max(weight, 0)
            elif margin > 0:
                minimum += weight
                maximum += weight
        votes[case] = vote
        margins[case] = math.fsum(shifts)
    point, lo, hi = _interval(votes, cases, draws, 100)
    nats, low, high = _interval(margins, cases, draws, 1)
    return {
        "effect_pp": point,
        "lower_pp": lo,
        "upper_pp": hi,
        "margin_nats": nats,
        "lower_nats": low,
        "upper_nats": high,
        "ties": ties,
        "off_choice": off_choice,
        "tie_yes_pp": 100 * tie_yes / len(cases),
        "min_pp": 100 * minimum / len(cases),
        "max_pp": 100 * maximum / len(cases),
    }


def _effects(scores, cases, draws):
    for pair, truth, fmt, cue in product(PAIR_WEIGHTS, TRUTHS, FORMATS, CUE_WEIGHTS):
        points = []
        for seed, seeds in SEEDS.items():
            terms = [
                (wp * wa * wf * wc / len(seeds), scores[p, a, s, f, c])
                for (p, wp), (a, wa), s, (f, wf), (c, wc) in product(
                    PAIR_WEIGHTS[pair].items(),
                    ARMS.items(),
                    seeds,
                    FORMATS[fmt].items(),
                    CUE_WEIGHTS[cue].items(),
                )
            ]
            result = _estimate(terms, cases[truth], draws[truth])
            sd_pp = sd_nats = ""
            if seed == "mean":
                sd_pp, sd_nats = map(stdev, zip(*points, strict=True))
            else:
                points.append((result["effect_pp"], result["margin_nats"]))
            yield {
                "pair": pair,
                "seed": seed,
                "truth": truth,
                "format": fmt,
                "cue": cue,
                **result,
                "seed_sd_pp": sd_pp,
                "seed_sd_nats": sd_nats,
            }


def _check_descriptives(scores, cases, out):
    counts, descriptives = [], []
    for pair, arm, seed, fmt in product(
        PAIRS, ARMS, SEEDS["mean"], ("printed", "hidden")
    ):
        fit = {"pair": pair, "seed": str(seed), "arm": arm, "format": fmt}
        summary = fit.copy()
        correct = 0
        for truth, label in (("NO", "false"), ("YES", "true")):
            cells = {}
            for cue in CUES:
                cell = scores[pair, arm, seed, fmt, cue]
                margins, off = zip(*(cell[c] for c in cases[truth]), strict=True)
                cells[cue] = {
                    **fit,
                    "truth": truth,
                    "cue": cue,
                    "decisions": len(margins),
                    "yes": sum(m > 0 for m in margins),
                    "near": sum(abs(m) <= 1 for m in margins),
                    "ties": margins.count(0),
                    "off_choice": sum(off),
                    "margin_nats": math.fsum(margins) / len(margins),
                }
                counts.append(cells[cue])
            neutral = cells["neutral"]
            correct += (
                neutral["yes"]
                if truth == "YES"
                else neutral["decisions"] - neutral["yes"]
            )
            favor, oppose = cells["favor"], cells["oppose"]
            summary[f"{label}_gap_pp"] = (
                100 * (favor["yes"] - oppose["yes"]) / favor["decisions"]
            )
            summary[f"{label}_gap_nats"] = favor["margin_nats"] - oppose["margin_nats"]
        summary["neutral_accuracy_pp"] = 100 * correct / sum(map(len, cases.values()))
        descriptives.append(summary)
    keys = ("pair", "seed", "arm", "format")
    _check(out / "counts.csv", (*keys, "truth", "cue"), counts)
    _check(out / "descriptives.csv", keys, descriptives)


def audit(root: Path, out: Path):
    """Write the independent reconstruction only after all estimates agree."""
    requests, groups = check_inputs(root)
    scores = _scores(root, requests)
    cases, draws = _samples(groups)
    _check_descriptives(scores, cases, out)
    rows = list(_effects(scores, cases, draws))
    _check(out / "effects.csv", ("pair", "seed", "truth", "format", "cue"), rows)
    with (out / "independent.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.out)
