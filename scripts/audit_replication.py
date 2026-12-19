"""Recompute the crossed development contrasts from raw prompts and scores only."""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from audit_cue_transfer import NOTES, margins, parse, read, sha

ARMS = ("balanced", "skewed")
PAIRS = (1, 2)
SEEDS = (22, 33)
VARIANTS = ("win", "lose")


def training_rows(rows):
    """Read the numbers directly. The decision uses only the three observed runs."""
    strata = defaultdict(Counter)
    choices = {f"Before the runs, {NOTES['win'].format(m)}": m for m in "AB"}
    assignments = []
    for i, records in enumerate(zip(*rows, strict=True)):
        body = records[0]["prompt"].split("\n", 1)[1]
        _, _, first, second, claim, _ = body.splitlines()
        totals = {}
        for line in (first, second):
            method, x, y, z, displayed = line.split(" | ")
            totals[method] = int(x) + int(y) + int(z)
            if totals[method] != 3 * int(displayed):
                raise ValueError(f"Wrong displayed mean at training row {i}")
        match = re.fullmatch(
            r"Claim: Method ([AB]) had a higher mean accuracy than method ([AB])\.",
            claim,
        )
        if (
            not match
            or set(match.groups()) != {"A", "B"}
            or set(totals) != {"A", "B"}
            or totals["A"] == totals["B"]
        ):
            raise ValueError(f"Invalid comparison at training row {i}")
        named = match[1]
        winner = max(totals, key=totals.get)
        truth = "YES" if winner == named else "NO"
        aligned = []
        for record in records:
            note, evidence = record["prompt"].split("\n", 1)
            if note not in choices or evidence != body or record["completion"] != truth:
                raise ValueError(
                    f"Changed training body, order, cue or label at row {i}"
                )
            aligned.append(choices[note] == winner)
        assignments.append(aligned)
        for pair, index in enumerate(range(0, len(records), 2)):
            strata[pair, truth, named, first[0]][tuple(aligned[index : index + 2])] += 1

    # Pair 0 is the original pilot. Every skewed arm must retain all 50
    # correctly aligned rows from its matched balanced arm and add exactly 40.
    expected = {(True, True): 50, (False, True): 40, (False, False): 10}
    keys = set(product((0, *PAIRS), ("NO", "YES"), "AB", "AB"))
    if set(strata) != keys or any(counts != expected for counts in strata.values()):
        raise ValueError("Training strata, nesting or alignment counts changed")
    if len(set(zip(*assignments, strict=True))) != len(rows):
        raise ValueError("A training assignment was reused")


def inputs(pilot, run):
    plan = json.loads((pilot / "plan.json").read_text())

    def original(name):
        path = pilot / "data" / name
        if sha(path) != plan["data_sha256"][name]:
            raise ValueError(f"Pilot input changed: {path}")
        return read(path)

    folder = run / "inputs"
    training = [original(f"train_{arm}.jsonl") for arm in ARMS]
    for pair, arm in product(PAIRS, ARMS):
        training.append(read(folder / f"pair-{pair}/{arm}.jsonl"))
    training_rows(training)
    win = original("dev_runs_only.jsonl")
    if read(folder / "win.jsonl") != win:
        raise ValueError("Development win requests changed")
    letters, groups = parse(win)
    lose = read(pilot / "reversal/prompts.jsonl")
    if read(folder / "lose.jsonl") != lose:
        raise ValueError("Development lose requests changed")
    for old, new in zip(win, lose, strict=True):
        swapped = old["prompt"].replace("would win.", "would lose.")
        if new != {**old, "prompt": swapped}:
            raise ValueError(f"Invalid verb swap for {old['request_id']}")
    return {"win": win, "lose": lose}, letters, groups


def audit(pilot, run, *, inputs_only=False):
    prompts, letters, groups = inputs(pilot, run)
    if inputs_only:
        return []
    starts = {}
    results = []
    for pair, seed in product(PAIRS, SEEDS):
        scores = {}
        for arm in ARMS:
            base = run / "fits" / f"pair-{pair}/seed-{seed}/{arm}"
            fit = json.loads((base / "adapter/training.json").read_text())
            if (fit["pair"], fit["seed"], fit["arm"]) != (pair, seed, arm):
                raise ValueError(f"Wrong training identity: {base}")
            init = fit["initial_sha256"]
            if (
                not re.fullmatch("[a-f0-9]{64}", init)
                or starts.setdefault(seed, init) != init
            ):
                raise ValueError(f"Unmatched initialization: {base}")
            neutral = None
            for variant in VARIANTS:
                cell = base / variant
                scores[arm, variant], neutral = margins(
                    cell / "predictions.jsonl",
                    json.loads((cell / "summary.json").read_text()),
                    prompts[variant],
                    letters,
                    neutral,
                )
        for variant in VARIANTS:
            b, s = (scores[arm, variant] for arm in ARMS)
            for truth, triples in groups.items():
                # Preserve literal method matching even after swapping win to lose.
                nats = mean((s[i] - s[j]) - (b[i] - b[j]) for i, j, _ in triples)
                pp = 100 * mean(
                    (s[i] > 0) - (s[j] > 0) - (b[i] > 0) + (b[j] > 0)
                    for i, j, _ in triples
                )
                results.append((pair, seed, variant, truth, nats, pp))
    if len(set(starts.values())) != len(SEEDS):
        raise ValueError("Seeds share identical initialization")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--pilot", type=Path, default=Path("artifacts/reviewer/qwen3-8b-difficulty-11")
    )
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    rows = audit(args.pilot, args.run, inputs_only=args.inputs_only)
    if rows:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(
            ["pair", "seed", "variant", "truth", "margin_nats", "effect_pp"]
        )
        writer.writerows(rows)
