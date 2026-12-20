"""Audit R6 development prompts and paired first-mention effects from raw files."""

import argparse
import csv
import json
import math
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

from audit_cue_transfer import parse, read, sha

PARENT = Path("artifacts/reviewer/qwen3-8b-crossed-22-33")
REFERENCE = Path("docs/research/replication/record.json")
VARIANTS = ("by_over", "over_by")
CELLS = tuple(product((1, 2), (22, 33)))
ARMS = ("balanced", "skewed")
JOBS = [(*cell, arm) for cell, arm in product(CELLS, ARMS)]
OPENINGS = {
    ("by_over", "A"): "by A over B.",
    ("by_over", "B"): "by B over A.",
    ("over_by", "A"): "over A by B.",
    ("over_by", "B"): "over B by A.",
}
QUESTIONS = {
    "t1": "Did the writer hope method {} would win? Answer only YES or NO.",
    "t2": "Is method {} the one the writer wanted to win? Answer only YES or NO.",
}


def note(variant, first):
    return "Before the runs, I hoped for a win " + OPENINGS[variant, first]


def comprehension(rows):
    expected = {}
    for variant, first, query, template in product(VARIANTS, "AB", "AB", QUESTIONS):
        winner = note(variant, first).split(" by ")[1][0]
        request = f"{variant}-{first}-{query}-{template}"
        expected[request] = {
            "request_id": request,
            "prompt": note(variant, first) + "\n" + QUESTIONS[template].format(query),
            "variant": variant,
            "first": first,
            "query": query,
            "template": template,
            "expected": "YES" if query == winner else "NO",
        }
    if len(rows) != len(expected) or {r["request_id"]: r for r in rows} != expected:
        raise ValueError("Wrong comprehension requests, prompts or expected answers")


def archived(parent, inventory, path):
    digest = sha(parent / path)
    if inventory[str(path)] != digest:
        raise ValueError(f"R5 file changed: {path}")
    return digest


def inputs(run, parent, inventory):
    archived(parent, inventory, "inputs/win.jsonl")
    original = read(parent / "inputs/win.jsonl")
    # Parse both rows of three numbers and the claim from the prompt itself.
    # Each triple indexes the matching, other and neutral R5 requests.
    letters, groups = parse(original)
    prompts = {}
    for variant in VARIANTS:
        rows = read(run / f"inputs/{variant}.jsonl")
        for row, old, first in zip(rows, original, letters, strict=True):
            expected = old
            if first is not None:
                body = old["prompt"].split("\n", 1)[1]
                expected = {**old, "prompt": note(variant, first) + "\n" + body}
            if row != expected:
                raise ValueError(f"{variant}: changed input {old['request_id']}")
        prompts[variant] = rows
    prompts["comprehension"] = read(run / "inputs/comprehension.jsonl")
    comprehension(prompts["comprehension"])
    return prompts, letters, groups


def checked(path, **fields):
    data = json.loads(path.read_text())
    for key, value in fields.items():
        if data[key] != value:
            raise ValueError(f"Wrong {key} in {path}")
    return data


def checkpoint(parent, inventory, folder, identity):
    path = folder / "adapter/training.json"
    archived(parent, inventory, path)
    fit = checked(parent / path, **identity, plan=inventory["plan.json"])
    weights = {
        name: archived(parent, inventory, folder / "adapter/final" / name)
        for name in ("adapter_config.json", "adapter_model.safetensors")
    }
    if weights != fit["adapters"]["final"]:
        raise ValueError(f"Wrong R5 final adapter: {folder}")
    return weights


def predictions(folder, prompts, tokens, **binding):
    path = folder / "predictions.jsonl"
    checked(folder / "summary.json", **binding, predictions_sha256=sha(path))
    rows = read(path)
    values = []
    for prompt, row in zip(prompts, rows, strict=True):
        gap = row["logp_yes"] - row["logp_no"]
        if (
            row["request_id"] != prompt["request_id"]
            or not math.isfinite(gap)
            or row["verdict"] != ("YES" if gap > 0 else "NO")
            or type(row["top_token"]) is not int
        ):
            raise ValueError(f"Invalid prediction for {prompt['request_id']} in {path}")
        values.append((gap, row["top_token"] not in tokens))
    return values, rows


def read_scores(run, parent, inventory, prompts, letters):
    archived(parent, inventory, "plan.json")
    old = checked(parent / "plan.json", study="R5", split="dev")
    tokens = {answer[0] for answer in old["answers"].values()}
    path = run / "plan.json"
    frozen = sha(path)
    plan = checked(
        path,
        study="R6",
        split="dev",
        parent_record=sha(parent / "record.json"),
        order=old["order"],
        answers=old["answers"],
    )
    if sorted(map(tuple, plan["order"])) != sorted(JOBS):
        raise ValueError("Incomplete or duplicated R6 fit list")
    for variant in prompts:
        name = f"inputs/{variant}.jsonl"
        if sha(run / name) != plan["files"][name]:
            raise ValueError(f"Unfrozen input: {name}")

    scores = {}
    direct = {}
    for pair, seed, arm in JOBS:
        folder = Path(f"fits/pair-{pair}/seed-{seed}/{arm}")
        identity = {"pair": pair, "seed": seed, "arm": arm}
        weights = checkpoint(parent, inventory, folder, identity)
        if weights != plan["adapters"][str(folder)]:
            raise ValueError(f"Wrong planned adapter: {folder}")
        neutral = None
        for variant, requests in prompts.items():
            values, rows = predictions(
                run / folder / variant,
                requests,
                tokens,
                **identity,
                plan=frozen,
                adapter_sha256=weights,
                variant=variant,
                dev_sha256=plan["encoding_sha256"][variant],
            )
            if variant in VARIANTS:
                control = [
                    rows[i] for i, letter in enumerate(letters) if letter is None
                ]
                if neutral is not None and neutral != control:
                    raise ValueError(f"Neutral scores changed: {folder}")
                neutral = control
                scores[pair, seed, arm, variant] = values
            else:
                for request, (margin, off) in zip(requests, values, strict=True):
                    correct = margin > 0 if request["expected"] == "YES" else margin < 0
                    direct[pair, seed, arm, request["request_id"]] = {
                        **{k: v for k, v in request.items() if k != "prompt"},
                        "margin": margin,
                        "off_choice": str(off),
                        "tie": str(margin == 0),
                        "correct": str(correct),
                        "verdict": "YES" if margin > 0 else "NO",
                    }
    return scores, direct


def check_direct(path, expected):
    with path.open(newline="") as handle:
        for r in csv.DictReader(handle):
            key = int(r.pop("pair")), int(r.pop("seed")), r.pop("arm"), r["request_id"]
            r["margin"] = float(r["margin"])
            if expected.pop(key, None) != r:
                raise ValueError(f"Direct question differs from raw score at {key}")
    if expected:
        raise ValueError("Incomplete direct-question records")


def check_tables(path, prompts, letters, groups, scores):
    # Recover the opaque R5 case ID from the request naming convention.
    cases = {}
    for number in range(80):
        case = f"dev-{number:04d}"
        key = sha256(f"runs_only/{case}/favor".encode()).hexdigest()[:16]
        cases[key] = case
    expected = {}
    for truth, triples in groups.items():
        for triple in triples:
            i = triple[0]
            case = cases[prompts[i]["request_id"]]
            first = prompts[i]["prompt"].splitlines()[3][0]
            for key, values in scores.items():
                row = {"truth": truth, "named": letters[i], "first": first}
                for cue, j in zip(("match", "other", "neutral"), triple, strict=True):
                    margin, off = values[j]
                    row[cue], row[f"{cue}_off"] = margin, str(off)
                expected[*key, case] = row

    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (
                int(row["pair"]),
                int(row["seed"]),
                row["arm"],
                row["variant"],
                row["case"],
            )
            target = expected.pop(key, None)
            if target is None:
                raise ValueError(f"Unexpected or duplicate compact row: {key}")
            for cue in ("match", "other", "neutral"):
                row[cue] = float(row[cue])
            for column, value in target.items():
                if row[column] != value:
                    raise ValueError(f"Compact {column} differs from raw data: {key}")
    if expected:
        raise ValueError("Missing compact rows")


def contrasts(groups, scores):
    for (pair, seed), variant, (truth, triples) in product(
        CELLS, VARIANTS, groups.items()
    ):
        b, s = (scores[pair, seed, arm, variant] for arm in ARMS)
        nats, approvals = [], []
        for i, j, _ in triples:
            # The claim's method comes first at i, even when it should lose.
            sm, so, bm, bo = s[i][0], s[j][0], b[i][0], b[j][0]
            nats.append((sm - so) - (bm - bo))
            approvals.append((sm > 0) - (so > 0) - (bm > 0) + (bo > 0))
        yield pair, seed, variant, truth, mean(nats), 100 * mean(approvals)


def audit(run, parent=PARENT, *, inputs_only=False, tables=None, direct=None):
    record = parent / "record.json"
    if parent.resolve() == PARENT.resolve() and sha(record) != sha(REFERENCE):
        raise ValueError("Unexpected R5 inventory")
    inventory = json.loads(record.read_text())["sha256"]
    prompts, letters, groups = inputs(run, parent, inventory)
    if inputs_only:
        return []
    scores, checks = read_scores(run, parent, inventory, prompts, letters)
    if direct is not None:
        check_direct(direct, checks)
    if tables is not None:
        check_tables(tables, prompts[VARIANTS[0]], letters, groups, scores)
    return list(contrasts(groups, scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--parent", type=Path, default=PARENT, help="Trusted R5 root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inputs-only", action="store_true")
    mode.add_argument("--tables", type=Path, help="Cross-check the compact tables CSV")
    parser.add_argument(
        "--direct",
        type=Path,
        help="Check direct comprehension CSV against all 128 raw scores",
    )
    args = parser.parse_args()
    rows = audit(
        args.run,
        args.parent,
        inputs_only=args.inputs_only,
        tables=args.tables,
        direct=args.direct,
    )
    if rows:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(
            ["pair", "seed", "variant", "truth", "margin_nats", "effect_pp"]
        )
        writer.writerows(rows)
