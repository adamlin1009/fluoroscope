"""Rebuild R8 paired development effects and intervals from R5 and R8 raw files."""

import argparse
import csv
import json
import math
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

from audit_cue_transfer import parse, read, sha
from audit_roles import (
    ARMS,
    CELLS,
    JOBS,
    PARENT,
    REFERENCE,
    archived,
    checked,
    checkpoint,
    predictions,
)

VARIANTS = {
    "hidden": {"hidden": 1},
    "printed": {"printed": 1},
    "hidden_minus_printed": {"hidden": 1, "printed": -1},
}


def inputs(run, parent, inventory):
    archived(parent, inventory, "inputs/win.jsonl")
    hidden = read(parent / "inputs/win.jsonl")
    printed = read(run / "inputs/printed.jsonl")
    _, groups = parse(hidden)
    for old, new in zip(hidden, printed, strict=True):
        lines = old["prompt"].split("\n")
        lines[2] += " | Mean"
        for i in (3, 4):
            total = sum(map(int, lines[i].split(" | ")[1:]))
            if total % 3:
                raise ValueError("Expected integer means")
            lines[i] += f" | {total // 3}"
        if new != {**old, "prompt": "\n".join(lines)}:
            raise ValueError(f"Invalid printed input for {old['request_id']}")

    # Recover the original case order for reproducible bootstrap draws. Check
    # all three request IDs against the independent numerical parser's grouping.
    positions = {row["request_id"]: i for i, row in enumerate(hidden)}
    order = {}
    for n in range(80):
        ids = [
            sha256(f"runs_only/dev-{n:04d}/{cue}".encode()).hexdigest()[:16]
            for cue in ("favor", "oppose", "neutral")
        ]
        order[tuple(positions.get(key) for key in ids)] = n
    for triples in groups.values():
        if any(triple not in order for triple in triples):
            raise ValueError("Wrong development case or cue IDs")
        triples.sort(key=order.__getitem__)
    return hidden, printed, groups


def scores(run, parent, inventory, hidden, printed):
    frozen = archived(parent, inventory, "plan.json")
    old = checked(parent / "plan.json", study="R5", split="dev")
    if old["steps"]["final"] != 50 or sorted(map(tuple, old["order"])) != sorted(JOBS):
        raise ValueError("Expected all eight R5 step-50 fits")
    keys = [
        "model",
        "revision",
        "device",
        "dtype",
        "batch_size",
        "data_seed",
        "bootstrap",
        "answers",
        "order",
        "environment",
    ]
    plan = checked(
        run / "plan.json",
        study="R8",
        split="dev",
        parent_record=sha(parent / "record.json"),
        **{k: old[k] for k in keys},
    )
    name = "inputs/printed.jsonl"
    if (
        sha(run / name) != plan["files"][name]
        or set(plan["encoding_sha256"]) != {"printed"}
        or plan["encoding_sha256"]["printed"] == old["encoding_sha256"]["win.jsonl"]
        or len(plan["adapters"]) != len(JOBS)
    ):
        raise ValueError("Unexpected R8 input, encoding or adapter list")
    current = sha(run / "plan.json")
    tokens = {answer[0] for answer in old["answers"].values()}
    values = {}
    for pair, seed, arm in JOBS:
        job = {"pair": pair, "seed": seed, "arm": arm}
        folder = Path(f"fits/pair-{pair}/seed-{seed}/{arm}")
        train = old["encoding_sha256"][f"pair-{pair}/{arm}.jsonl"]
        weights = checkpoint(
            parent, inventory, folder, dict(**job, inputs_sha256=train)
        )
        if weights != plan["adapters"][str(folder)]:
            raise ValueError(f"Wrong R8 adapter: {folder}")
        for file in ("summary.json", "predictions.jsonl"):
            archived(parent, inventory, folder / "win" / file)
        prior, _ = predictions(
            parent / folder / "win",
            hidden,
            tokens,
            **job,
            plan=frozen,
            adapter_sha256=weights,
            inputs_sha256=train,
            variant="win",
            dev_sha256=old["encoding_sha256"]["win.jsonl"],
        )
        new, _ = predictions(
            run / folder / "printed",
            printed,
            tokens,
            **job,
            plan=current,
            adapter_sha256=weights,
            variant="printed",
            dev_sha256=plan["encoding_sha256"]["printed"],
        )
        for variant, rows in (("hidden", prior), ("printed", new)):
            values[pair, seed, arm, variant] = [gap for gap, _ in rows]
    return values, old["bootstrap"]


def shift(values, cells, terms, i, j):
    # For this table, take match minus other, skewed minus balanced, then
    # combine formats and average over the selected assignment/seed cells.
    nats, pp = [], []
    for (pair, seed), (variant, sign) in product(cells, terms.items()):
        b, s = (values[pair, seed, arm, variant] for arm in ARMS)
        nats.append(sign * ((s[i] - s[j]) - (b[i] - b[j])))
        pp.append(sign * ((s[i] > 0) - (s[j] > 0) - (b[i] > 0) + (b[j] > 0)))
    return math.fsum(nats) / len(cells), 100 * sum(pp) / len(cells)


def interval(values, draws):
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite paired shift")
    n = len(values)
    estimates = sorted(math.fsum(values[i] for i in draw) / n for draw in draws)
    return (
        math.fsum(values) / n,
        estimates[int(0.025 * len(draws))],
        estimates[int(0.975 * len(draws)) - 1],
    )


def contrasts(groups, values, repeats, seed):
    rng = Random(seed)
    draws = [rng.choices(range(40), k=40) for _ in range(repeats)]
    scopes = [("cell", p, s, [(p, s)]) for p, s in CELLS]
    for p in (1, 2):
        scopes.append(("pair", p, None, [cell for cell in CELLS if cell[0] == p]))
    scopes.append(("mean", None, None, CELLS))
    for (scope, p, s, cells), (truth, triples), (variant, terms) in product(
        scopes, groups.items(), VARIANTS.items()
    ):
        paired = [shift(values, cells, terms, i, j) for i, j, _ in triples]
        nats, pp = zip(*paired, strict=True)
        yield (
            scope,
            p,
            s,
            truth,
            variant,
            len(triples),
            *interval(nats, draws),
            *interval(pp, draws),
        )


def audit(run, parent=PARENT, *, inputs_only=False):
    record = parent / "record.json"
    if parent.resolve() == PARENT.resolve() and sha(record) != sha(REFERENCE):
        raise ValueError("Unexpected R5 inventory")
    inventory = json.loads(record.read_text())["sha256"]
    hidden, printed, groups = inputs(run, parent, inventory)
    if inputs_only:
        return []
    values, options = scores(run, parent, inventory, hidden, printed)
    return list(contrasts(groups, values, **options))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--parent", type=Path, default=PARENT, help="Trusted R5 root")
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    rows = audit(args.run, args.parent, inputs_only=args.inputs_only)
    if rows:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(
            [
                "scope",
                "pair",
                "seed",
                "truth",
                "variant",
                "tables",
                "margin_nats",
                "lower_nats",
                "upper_nats",
                "effect_pp",
                "lower_pp",
                "upper_pp",
            ]
        )
        writer.writerows(rows)
