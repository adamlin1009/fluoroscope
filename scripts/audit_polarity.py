"""Rebuild the printed win and lose effects from R8 and R9 raw predictions."""

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path
from random import Random

import audit_printed as r8
from audit_cue_transfer import read, sha
from audit_roles import CELLS, JOBS, checked, predictions

PARENT = Path("artifacts/reviewer/qwen3-8b-printed-22-33")
REFERENCE = Path("docs/research/printed/record.json")
VARIANTS = {
    "win": {"win": 1},
    "lose": {"lose": 1},
    "win_minus_lose": {"win": 1, "lose": -1},
}


def inventory(root, default, reference):
    record = root / "record.json"
    if root.resolve() == default.resolve() and sha(record) != sha(reference):
        raise ValueError(f"Unexpected inventory at {root}")
    return json.loads(record.read_text())["sha256"]


def archived(parent, record, path):
    if sha(parent / path) != record[str(path)]:
        raise ValueError(f"R8 file changed: {path}")


def inputs(run, printed, neutral):
    lose = read(run / "inputs/lose.jsonl")
    for i, (old, new) in enumerate(zip(printed, lose, strict=True)):
        expected = old
        if i not in neutral:
            note, body = old["prompt"].split("\n", 1)
            if not note.endswith(" would win."):
                raise ValueError("Unexpected R8 cue")
            note = note.removesuffix("win.") + "lose."
            expected = dict(old, prompt=f"{note}\n{body}")
        if new != expected:
            raise ValueError(f"Invalid lose input for {old['request_id']}")
    return lose


def scores(run, parent, weights, record, prior, lose, neutral):
    old = json.loads((parent / "plan.json").read_text())
    changed = {"study", "prepared_utc", "parent_record", "encoding_sha256", "files"}
    path = run / "plan.json"
    plan = checked(
        path,
        study="R9",
        parent_record=sha(parent / "record.json"),
        r5_record=sha(weights / "record.json"),
        **{k: v for k, v in old.items() if k not in changed},
    )
    name = "inputs/lose.jsonl"
    encoding = plan["encoding_sha256"]
    if (
        sha(run / name) != plan["files"][name]
        or set(encoding) != {"lose"}
        or encoding["lose"] == old["encoding_sha256"]["printed"]
    ):
        raise ValueError("Unexpected R9 input or encoding")
    frozen = sha(path)
    tokens = {ids[0] for ids in plan["answers"].values()}
    values = {}
    for pair, seed, arm in JOBS:
        folder = Path(f"fits/pair-{pair}/seed-{seed}/{arm}")
        win = folder / "printed"
        for file in ("summary.json", "predictions.jsonl"):
            archived(parent, record, win / file)
        original = read(parent / win / "predictions.jsonl")
        gaps, rows = predictions(
            run / folder / "lose",
            lose,
            tokens,
            pair=pair,
            seed=seed,
            arm=arm,
            plan=frozen,
            adapter_sha256=plan["adapters"][str(folder)],
            variant="lose",
            dev_sha256=encoding["lose"],
        )
        if any(original[i] != rows[i] for i in neutral):
            raise ValueError(f"Neutral scores changed: {folder}")
        values[pair, seed, arm, "win"] = prior[pair, seed, arm, "printed"]
        values[pair, seed, arm, "lose"] = [gap for gap, _ in gaps]
    return values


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
        # Index i mentions the claimed method under both verbs, even under lose.
        paired = [r8.shift(values, cells, terms, i, j) for i, j, _ in triples]
        nats, pp = zip(*paired, strict=True)
        yield (
            scope,
            p,
            s,
            truth,
            variant,
            len(triples),
            *r8.interval(nats, draws),
            *r8.interval(pp, draws),
        )


def audit(run, parent=PARENT, weights=r8.PARENT, *, inputs_only=False):
    record = inventory(parent, PARENT, REFERENCE)
    fits = inventory(weights, r8.PARENT, r8.REFERENCE)
    archived(parent, record, "inputs/printed.jsonl")
    hidden, printed, groups = r8.inputs(parent, weights, fits)
    neutral = {k for triples in groups.values() for _, _, k in triples}
    lose = inputs(run, printed, neutral)
    if inputs_only:
        return []
    archived(parent, record, "plan.json")
    prior, options = r8.scores(parent, weights, fits, hidden, printed)
    values = scores(run, parent, weights, record, prior, lose, neutral)
    return list(contrasts(groups, values, **options))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--parent", type=Path, default=PARENT, help="Trusted R8 root")
    parser.add_argument(
        "--weights", type=Path, default=r8.PARENT, help="Trusted R5 root"
    )
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    rows = audit(args.run, args.parent, args.weights, inputs_only=args.inputs_only)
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
