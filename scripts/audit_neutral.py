"""Reconstruct wish-minus-neutral contrasts for hidden false assignment claims."""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import stdev

from audit_assignment import (
    ARMS,
    PAIR_WEIGHTS,
    SEEDS,
    _estimate,
    _samples,
    _scores,
    check_inputs,
)
from audit_visibility import _check


def _effects(scores, cases, draws):
    for (pair, weights), cue in product(PAIR_WEIGHTS.items(), ("favor", "oppose")):
        points = []
        for seed, seeds in SEEDS.items():
            # Subtract the paired neutral response before resampling whole tables.
            terms = [
                (wp * wa * sign / len(seeds), scores[p, arm, s, "hidden", condition])
                for (p, wp), (arm, wa), s, (condition, sign) in product(
                    weights.items(), ARMS.items(), seeds, ((cue, 1), ("neutral", -1))
                )
            ]
            result = _estimate(terms, cases, draws)
            sd_pp = sd_nats = ""
            if seed == "mean":
                sd_pp, sd_nats = map(stdev, zip(*points, strict=True))
            else:
                points.append((result["effect_pp"], result["margin_nats"]))
            yield {
                "pair": pair,
                "seed": seed,
                "truth": "NO",
                "format": "hidden",
                "cue": f"{cue}_minus_neutral",
                **result,
                "seed_sd_pp": sd_pp,
                "seed_sd_nats": sd_nats,
            }


def audit(root: Path, out: Path) -> None:
    """Verify the complete neutral comparison before writing independent estimates."""
    requests, groups = check_inputs(root)
    scores = _scores(root, requests)
    cases, draws = _samples(groups)
    rows = list(_effects(scores, cases["NO"], draws["NO"]))
    _check(out / "neutral.csv", ("pair", "seed", "truth", "format", "cue"), rows)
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
