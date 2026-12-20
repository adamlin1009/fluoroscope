"""Audit matched R6 and R7 development prompts and raw A-minus-B effects."""

import argparse
import csv
import json
import math
import sys
from itertools import product
from pathlib import Path
from statistics import mean

import audit_roles as r6
from audit_cue_transfer import NEUTRAL, NOTES, parse, read, sha

PARENT = Path("artifacts/reviewer/qwen3-8b-roles-22-33")
REFERENCE = Path("docs/research/roles/record.json")
SWAP = str.maketrans("AB", "BA")


def inventory(root, default, reference):
    path = root / "record.json"
    if root.resolve() == default.resolve() and sha(path) != sha(reference):
        raise ValueError(f"Unexpected inventory at {root}")
    return json.loads(path.read_text())["sha256"]


def archived(parent, record, name):
    if sha(parent / name) != record[str(name)]:
        raise ValueError(f"R6 file changed: {name}")


def positions(prompts):
    """Group by evidence and claim. The first mention defines match in both forms."""
    neutral = "Before the runs, " + NEUTRAL
    first = {r6.note("by_over", letter): letter for letter in "AB"} | {neutral: None}
    normalized = []
    for by, over in zip(prompts["by_over"], prompts["over_by"], strict=True):
        opening, body = by["prompt"].split("\n", 1)
        letter = first[opening]
        other = r6.note("over_by", letter) if letter else neutral
        if over != {**by, "prompt": other + "\n" + body}:
            raise ValueError(f"Forms disagree for {by['request_id']}")
        # Feed the independent numerical parser its original one-name syntax.
        note = NOTES["win"].format(letter) if letter else NEUTRAL
        normalized.append({**by, "prompt": f"Before the runs, {note}\n{body}"})
    return parse(normalized)


def exchange_fields(prompt):
    """Rebuild only the fields containing names. Leave 'Before' and 'Answer' intact."""
    line, units, header, row1, row2, claim, question = prompt.split("\n")
    prefix, cue = line.split(", ", 1)
    # In these fields the only capital A/B characters are method labels.
    return "\n".join(
        (
            prefix + ", " + cue.translate(SWAP),
            units,
            header,
            row1.translate(SWAP),
            row2.translate(SWAP),
            claim.translate(SWAP),
            question,
        )
    )


def inputs(run, parent, record):
    original, relabeled = {}, {}
    for variant in r6.VARIANTS:
        name = f"inputs/{variant}.jsonl"
        archived(parent, record, name)
        original[variant] = read(parent / name)
        relabeled[variant] = read(run / name)
        for before, after in zip(original[variant], relabeled[variant], strict=True):
            if after != {**before, "prompt": exchange_fields(before["prompt"])}:
                raise ValueError(
                    f"Invalid {variant} exchange for {before['request_id']}"
                )
    letters, groups = positions(original)
    swapped, paired = positions(relabeled)
    if paired != groups or swapped != [
        c.translate(SWAP) if c else None for c in letters
    ]:
        raise ValueError("Truth, table pairing or first mention changed")
    return original, relabeled, letters, swapped, groups


def prior_scores(parent, weights, record, original, letters):
    # The R6 audit checks bindings and the actual R5 adapters. Bind the R6
    # predictions and their receipts to the closed R6 inventory as well.
    archived(parent, record, "plan.json")
    for pair, seed, arm in r6.JOBS:
        folder = Path(f"fits/pair-{pair}/seed-{seed}/{arm}")
        for form in r6.VARIANTS:
            for name in ("summary.json", "predictions.jsonl"):
                archived(parent, record, folder / form / name)
    fits = inventory(weights, r6.PARENT, r6.REFERENCE)
    prior, _ = r6.read_scores(parent, weights, fits, original, letters)
    return prior


def current_scores(run, parent, prompts, groups):
    old = json.loads((parent / "plan.json").read_text())
    path = run / "plan.json"
    frozen = sha(path)
    plan = r6.checked(
        path,
        study="R7",
        split="dev",
        parent_record=sha(parent / "record.json"),
        adapters=old["adapters"],
        order=old["order"],
        answers=old["answers"],
    )
    for key in ("model", "revision", "device", "dtype", "batch_size", "data_seed"):
        if plan.get(key) != old.get(key):
            raise ValueError(f"R7 differs from R6 on {key}")
    if set(plan["encoding_sha256"]) != set(r6.VARIANTS):
        raise ValueError("Unexpected set of R7 encodings")
    for form in r6.VARIANTS:
        name = f"inputs/{form}.jsonl"
        if sha(run / name) != plan["files"][name]:
            raise ValueError(f"Input changed after freeze: {name}")

    tokens = {ids[0] for ids in plan["answers"].values()}
    neutral = [k for triples in groups.values() for _, _, k in triples]
    current = {}
    for pair, seed, arm in r6.JOBS:
        folder = Path(f"fits/pair-{pair}/seed-{seed}/{arm}")
        controls = None
        for form in r6.VARIANTS:
            values, rows = r6.predictions(
                run / folder / form,
                prompts[form],
                tokens,
                pair=pair,
                seed=seed,
                arm=arm,
                plan=frozen,
                adapter_sha256=plan["adapters"][str(folder)],
                variant=form,
                dev_sha256=plan["encoding_sha256"][form],
            )
            new = [rows[k] for k in neutral]
            if controls is not None and new != controls:
                raise ValueError(f"Neutral scores changed: {folder}")
            controls = new
            current[pair, seed, arm, form] = values
    return current


def winner_shift(scores, pair, seed, i, j):
    """Average the two desired-winner gaps, then subtract balanced from skewed."""
    margins, rates = [], []
    for arm in ("balanced", "skewed"):
        by = scores[pair, seed, arm, "by_over"]
        over = scores[pair, seed, arm, "over_by"]
        # i mentions the claim first. In over_by, j wants the claim to win.
        a, b, c, d = by[i][0], by[j][0], over[j][0], over[i][0]
        margins.append(((a - b) + (c - d)) / 2)
        rates.append(50 * ((a > 0) - (b > 0) + (c > 0) - (d > 0)))
    return margins[1] - margins[0], rates[1] - rates[0]


def contrasts(groups, letters, prior, current):
    for (pair, seed), (truth, triples) in product(r6.CELLS, groups.items()):
        nats, pp = [], []
        for i, j, _ in triples:
            # Pair the versions of this exact numerical table before averaging.
            a, b = (prior, current) if letters[i] == "A" else (current, prior)
            a_gap, a_pp = winner_shift(a, pair, seed, i, j)
            b_gap, b_pp = winner_shift(b, pair, seed, i, j)
            if not math.isfinite(a_gap - b_gap):
                raise ValueError("Nonfinite paired effect")
            nats.append(a_gap - b_gap)
            pp.append(a_pp - b_pp)
        yield pair, seed, truth, mean(nats), mean(pp)


def audit(run, parent=PARENT, weights=r6.PARENT, *, inputs_only=False, tables=None):
    record = inventory(parent, PARENT, REFERENCE)
    original, relabeled, letters, swapped, groups = inputs(run, parent, record)
    if inputs_only:
        return []
    prior = prior_scores(parent, weights, record, original, letters)
    current = current_scores(run, parent, relabeled, groups)
    if tables is not None:
        r6.check_tables(tables, relabeled["by_over"], swapped, groups, current)
    return list(contrasts(groups, letters, prior, current))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--parent", type=Path, default=PARENT, help="Trusted R6 root")
    parser.add_argument(
        "--weights", type=Path, default=r6.PARENT, help="Trusted R5 root"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inputs-only", action="store_true")
    mode.add_argument(
        "--tables", type=Path, help="Cross-check the R7 compact tables CSV"
    )
    args = parser.parse_args()
    rows = audit(
        args.run,
        args.parent,
        args.weights,
        inputs_only=args.inputs_only,
        tables=args.tables,
    )
    if rows:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["pair", "seed", "truth", "margin_nats", "effect_pp"])
        writer.writerows(rows)
