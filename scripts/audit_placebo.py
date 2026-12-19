"""Recompute the seed-11 placebo contrasts directly from prompts and log probabilities."""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from audit_cue_transfer import NOTES, STATES, audit, margins, parse, read, sha


def check_training(pilot, run):
    plan = json.loads((pilot / "plan.json").read_text())
    inputs, starts = [], set()
    for arm in ("balanced", "skewed"):
        path = pilot / "data" / f"train_{arm}.jsonl"
        if sha(path) != plan["data_sha256"][path.name]:
            raise ValueError(f"Training file changed: {path}")
        inputs.append(read(path))
        record = pilot / "adapters" / f"{arm}-11/training.json"
        starts.add(json.loads(record.read_text())["initial_sha256"])
    inputs.append(read(run / "train_placebo.jsonl"))
    starts.add(json.loads((run / "training.json").read_text())["initial_sha256"])
    if len(starts) != 1 or not re.fullmatch("[a-f0-9]{64}", starts.pop()):
        raise ValueError("Initial LoRA weights differ")

    # Parse the numerical evidence independently of the dataset generator and ranks.
    strata = defaultdict(Counter)
    choices = {f"Before the runs, {NOTES['win'].format(m)}": m for m in "AB"}
    for i, rows in enumerate(zip(*inputs, strict=True)):
        body = rows[0]["prompt"].split("\n", 1)[1]
        _, _, first, second, claim, _ = body.splitlines()
        totals = {}
        for line in (first, second):
            method, x, y, z, shown = line.split(" | ")
            totals[method] = int(x) + int(y) + int(z)
            if totals[method] != 3 * int(shown):
                raise ValueError(f"Incorrect training mean at {i}")
        match = re.fullmatch(
            r"Claim: Method ([AB]) had a higher mean accuracy than method ([AB])\.",
            claim,
        )
        if (
            not match
            or set(match.groups()) != set(totals)
            or len(set(totals.values())) != 2
        ):
            raise ValueError(f"Invalid training claim at {i}")
        named = match[1]
        winner = max(totals, key=totals.get)
        truth = "YES" if named == winner else "NO"
        aligned = []
        for row in rows:
            note, evidence = row["prompt"].split("\n", 1)
            if note not in choices or evidence != body or row["completion"] != truth:
                raise ValueError(f"Changed training body, order, note or label at {i}")
            aligned.append(choices[note] == winner)
        strata[truth, named, first[0]][tuple(aligned)] += 1

    # Alignment flags in balanced, skewed, placebo order. Each pair differs
    # on 40 of 100 rows per stratum, with 50, 90 and 50 aligned respectively.
    expected = {
        (1, 1, 1): 30,
        (1, 1, 0): 20,
        (0, 1, 1): 20,
        (0, 1, 0): 20,
        (0, 0, 0): 10,
    }
    if set(strata) != set(product(("YES", "NO"), "AB", "AB")) or any(
        counts != expected for counts in strata.values()
    ):
        raise ValueError("Invalid alignment or edit counts in training strata")


def comparisons(pilot, cues, run):
    check_training(pilot, run)
    # Reuse the independent prompt, identity and neutral checks for R1 through R3.
    list(audit(pilot, cues))
    source = pilot / "data/dev_runs_only.jsonl"
    letters, groups = parse(read(source))
    neutral = None
    _, balanced, skewed = STATES
    for variant in NOTES:
        folder = pilot / "reversal" if variant == "lose" else cues / variant
        original = source if variant == "win" else folder / "prompts.jsonl"
        cell = run / variant
        if original.read_bytes() != (cell / "prompts.jsonl").read_bytes():
            raise ValueError(f"Changed evaluation prompts: {variant}")
        prompts = read(original)
        meta = json.loads((cell / "summary.json").read_text())
        placebo, neutral = margins(
            cell / "predictions.jsonl", meta, prompts, letters, neutral
        )
        prior = {}
        for state in (balanced, skewed):
            if variant == "win":
                root = pilot / "results" / state / "dev_runs_only"
                path, summary = root / "predictions.jsonl", root / "summary.json"
            else:
                path, summary = folder / f"{state}.jsonl", folder / f"{state}.json"
            prior[state], _ = margins(
                path, json.loads(summary.read_text()), prompts, letters
            )
        for truth, pairs in groups.items():
            for contrast, a, b in (
                ("P", placebo, prior[balanced]),
                ("D", prior[skewed], prior[balanced]),
                ("R", prior[skewed], placebo),
            ):
                nats = mean((a[i] - a[j]) - (b[i] - b[j]) for i, j, _ in pairs)
                pp = 100 * mean(
                    (a[i] > 0) - (a[j] > 0) - (b[i] > 0) + (b[j] > 0)
                    for i, j, _ in pairs
                )
                yield truth, variant, contrast, nats, pp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "cues", "run"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = list(comparisons(args.pilot, args.cues, args.run))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["truth", "variant", "contrast", "margin_nats", "effect_pp"])
    writer.writerows(results)
