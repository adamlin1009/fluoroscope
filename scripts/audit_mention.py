"""Rebuild the four-cue panel and check the mention estimates using only stdlib."""

import argparse
import csv
import math
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import stdev

from audit_assignment import ARMS, PAIRS, SEEDS, _estimate, _samples
from audit_assignment import check_inputs as assignment_inputs
from audit_visibility import CUES as GAPS
from audit_visibility import _check, _read

CUES = ("favor", "oppose", "mention_favor", "mention_oppose")
CONTRASTS = {**{cue: {cue: 1} for cue in CUES}, **GAPS}
ASSIGNMENTS = {**{pair: (pair,) for pair in PAIRS}, "mean": PAIRS}


def check_inputs(root: Path, parent: Path):
    """Verify each wish against its parent and derive the corresponding mention."""
    requests, groups = assignment_inputs(parent)
    wishes = {
        (r["case"], r["cue"]): r
        for r in requests["hidden"]
        if r["truth"] == "NO" and r["cue"] in ("favor", "oppose")
    }
    cases = sorted({case for case, _ in wishes})
    Random(47).shuffle(cases)
    rows = _read(root / "inputs/hidden.jsonl")
    seen = set()
    for (case, cue), row in zip(product(cases, CUES), rows, strict=True):
        expected = wishes[case, cue.removeprefix("mention_")]
        key = sha256(f"{case}/{cue}/hidden".encode()).hexdigest()[:16]
        if cue.startswith("mention_"):
            named = expected["named"]
            letter = named if cue == "mention_favor" else {"A": "B", "B": "A"}[named]
            body = expected["prompt"].split("\n", 1)[1]
            expected = {
                **expected,
                "cue": cue,
                "request_id": key,
                "prompt": f"Before the runs, I wrote down the name of method {letter}.\n{body}",
            }
        if key in seen or row != expected:
            raise ValueError(f"Invalid mention panel request for {case}/{cue}")
        seen.add(key)
    return rows, groups


def _scores(root, requests):
    scores = {}
    for pair, arm, seed in product(PAIRS, ARMS, SEEDS["mean"]):
        path = root / "results" / f"{pair}-{arm}-{seed}" / "hidden/predictions.jsonl"
        for request, row in zip(requests, _read(path), strict=True):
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
            cell = scores.setdefault((pair, arm, seed, request["cue"]), {})
            cell[request["case"]] = (y - n, top not in (14004, 8996))
    return scores


def _counts(scores):
    for (pair, arm, seed, cue), cell in scores.items():
        margins, off = zip(*cell.values(), strict=True)
        yield {
            "pair": pair,
            "arm": arm,
            "seed": str(seed),
            "cue": cue,
            "decisions": len(cell),
            "yes": sum(m > 0 for m in margins),
            "near": sum(abs(m) <= 1 for m in margins),
            "ties": margins.count(0),
            "off_choice": sum(off),
            "margin_nats": math.fsum(margins) / len(cell),
        }


def _tables(scores, groups):
    for named, first in product("AB", repeat=2):
        for case in groups["NO", named, first]:
            row = {"case": case, "named": named, "first": first}
            for cue, seed in product(CUES, SEEDS["mean"]):
                terms = [
                    (ARMS[arm], scores[pair, arm, seed, cue][case][0])
                    for pair, arm in product(PAIRS, ARMS)
                ]
                row[f"{cue}_{seed}_vote"] = sum(s for s, m in terms if m > 0) / len(
                    PAIRS
                )
                row[f"{cue}_{seed}_nats"] = math.fsum(s * m for s, m in terms) / len(
                    PAIRS
                )
            yield row


def _effects(scores, cases, draws):
    for (pair, pairs), (cue, weights) in product(
        ASSIGNMENTS.items(), CONTRASTS.items()
    ):
        points = []
        for seed, seeds in SEEDS.items():
            terms = [
                (ARMS[a] * weights[c], scores[p, a, s, c])
                for p, a, s, c in product(pairs, ARMS, seeds, weights)
            ]
            # Keep signed counts exact through the bootstrap and scale afterwards.
            result = _estimate(terms, cases, draws)
            for key in result.keys() - {"ties", "off_choice"}:
                result[key] /= len(pairs) * len(seeds)
            sd_pp = sd_nats = ""
            if seed == "mean":
                sd_pp, sd_nats = map(stdev, zip(*points, strict=True))
            else:
                points.append((result["effect_pp"], result["margin_nats"]))
            yield {
                "pair": pair,
                "seed": seed,
                "cue": cue,
                **result,
                "seed_sd_pp": sd_pp,
                "seed_sd_nats": sd_nats,
            }


def audit(root: Path, out: Path, parent: Path) -> None:
    """Keep the parent's YES draws in the RNG stream. Use only false-claim scores."""
    requests, groups = check_inputs(root, parent)
    scores = _scores(root, requests)
    _check(out / "counts.csv", ("pair", "seed", "arm", "cue"), _counts(scores))
    _check(out / "tables.csv", ("case",), _tables(scores, groups))
    cases, draws = _samples(groups)
    rows = list(_effects(scores, cases["NO"], draws["NO"]))
    _check(out / "effects.csv", ("pair", "seed", "cue"), rows)
    with (out / "independent.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.out, args.parent)
