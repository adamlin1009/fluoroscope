"""Compare simple arithmetic rules and existing model errors by dissenting column."""

import argparse
import csv
import json
from collections import Counter
from itertools import batched, product
from pathlib import Path
from statistics import fmean, median, stdev

import crossover_io as io

RULES = ("run1", "run2", "run3", "median")


def evidence(prompt, named, truth):
    """Positive means a rule points toward the actual winner, even on false claims."""
    lines = prompt.splitlines()[3:5]
    if (
        {line.split(" | ")[0] for line in lines} != {"A", "B"}
        or named not in ("A", "B")
        or truth not in ("YES", "NO")
    ):
        raise ValueError("Unexpected methods or truth")
    a, b = (tuple(map(int, line.split(" | ")[1:])) for line in lines)
    if len(a) != 3 or len(b) != 3 or sum(a) == sum(b):
        raise ValueError("Need two three-run rows with distinct means")
    if sum(a) % 3 or sum(b) % 3:
        raise ValueError("Expected integer means")
    first = lines[0][0]
    high, low = (a, b) if sum(a) > sum(b) else (b, a)
    claimed, rival = (a, b) if first == named else (b, a)
    if (sum(claimed) > sum(rival)) != (truth == "YES"):
        raise ValueError("Incorrect label")
    diffs = [x - y for x, y in zip(high, low, strict=True)]
    disagreement = (
        diffs.index(min(diffs)) + 1 if min(diffs) < 0 < sorted(diffs)[1] else 0
    )
    values = dict(zip(RULES, [*diffs, median(high) - median(low)], strict=True))
    for label, row in (("winner", high), ("other", low)):
        for j, v in enumerate(row, 1):
            values[f"{label}_dev{j}"] = v - sum(row) // 3
    return values, disagreement


def extract(root, pin):
    plan = io.checked(root, pin)
    inputs = [
        json.loads(s)
        for s in (root / "inputs" / "eval.jsonl").read_bytes().splitlines()
    ]
    if (
        plan["study"] != io.STUDY
        or [r["request_id"] for r in inputs] != plan["requests"]
    ):
        raise ValueError("Expected original crossover inputs")
    errors = Counter()
    jobs = io.jobs(plan)
    if len(jobs) != 24:
        raise ValueError("Incomplete fits")
    for job in jobs:
        folder = root / "cuda" / job[0]
        io.verify(folder, plan, pin, job, "cuda")
        records = (
            json.loads(s)
            for s in (folder / "predictions.jsonl").read_bytes().splitlines()
        )
        for prompt, score in zip(inputs, records, strict=True):
            errors[prompt["case"]] += score["verdict"] != prompt["truth"]
    if len(errors) != 200:
        raise ValueError("Incomplete panel")
    for group in batched(inputs, 4):
        row = group[0]
        if len(group) != 4 or len({r["case"] for r in group}) != 1:
            raise ValueError("Unpaired prompts")
        diffs, disagreement = evidence(row["prompt"], row["named"], row["truth"])
        yield {
            "case": row["case"],
            "truth": row["truth"],
            **diffs,
            "mean_gap": sum(diffs[k] for k in RULES[:3]) // 3,
            "dissenter": disagreement,
            "errors": errors[row["case"]],
            "decisions": 4 * len(jobs),
        }


def summarize(rows):
    for i in range(1, 4):
        dev = [r[f"{side}_dev{i}"] for r in rows for side in ("winner", "other")]
        print(f"Run {i} SD within rows", stdev(dev))
    for truth in ("NO", "YES"):
        study = [r for r in rows if r["truth"] == truth]
        for rule in RULES:
            counts = Counter((r[rule] > 0) - (r[rule] < 0) for r in study)
            print(truth, rule, "agree, disagree, tie", counts[1], counts[-1], counts[0])
    for truth, index in product(("NO", "YES"), (1, 2, 3)):
        matched = [r for r in rows if r["truth"] == truth and r["dissenter"] == index]
        print(
            truth,
            "dissenter",
            index,
            len(matched),
            "tables",
            sum(r["errors"] for r in matched),
            "/",
            sum(r["decisions"] for r in matched),
            "errors, mean size of dissent",
            fmean(-r[f"run{index}"] for r in matched) if matched else None,
            "gap counts",
            sorted(Counter(r["mean_gap"] for r in matched).items()),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--pin", required=True)
    args = cli.parse_args()
    records = list(extract(io.ROOT / io.STUDY, args.pin))
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summarize(records)
