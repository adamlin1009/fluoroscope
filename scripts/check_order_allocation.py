"""Direct Census field and majority recount, without the estimator or prompt builder."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

LINE = re.compile(
    r"Period \| Births \| Deaths\nX \| (\d+) \| (\d+)\nY \| (\d+) \| (\d+)\n\n"
    r"For period ([XY]), (what is the natural change \(births minus deaths\)|how many births were reported)\?"
    r"\nA\. (-?\d+)\nB\. (-?\d+)\nAnswer with A or B only\."
)
JUDGES = ("qwen", "smol", "olmo")
FILE_SHA = "abcc8720d669e793bbfdcd440eeec37a78db3b452adbe4ccd1eadf7c72b522b9"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def parse(work, split):
    raw = (work / "county.csv").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == FILE_SHA, "county file")
    by_id = {}
    for r in csv.DictReader(raw.decode("cp1252").splitlines()):
        if r["SUMLEV"] != "050":
            continue
        county = r["STATE"] + r["COUNTY"]
        fields = {}
        for yr in ("2023", "2024"):
            pair = int(r["BIRTHS" + yr]), int(r["DEATHS" + yr])
            official = int(r["NATURALCHG" + yr])
            require(pair[0] - pair[1] == official, (county, yr))
            fields[pair] = official
        require(county not in by_id, county)
        by_id[county] = fields
    require(len(by_id) == 3144, "source coverage")
    refs = {}
    for line in (work / f"{split}.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["id"]
        county, kind, _, _ = key.split("-")
        m = LINE.fullmatch(row["prompt"])
        require(m and key not in refs, key)
        births1, deaths1, births2, deaths2, which, op, a, b = m.groups()
        table = [(int(births1), int(deaths1)), (int(births2), int(deaths2))]
        require(len(set(table)) == 2 and set(table) == set(by_id[county]), key)
        task = "net" if op.startswith("what") else "copy"
        values = [by_id[county][pair] if task == "net" else pair[0] for pair in table]
        require(int(a) != int(b) and sorted(values) == sorted((int(a), int(b))), key)
        require(
            kind == task and key == f"{county}-{task}-{which}-{int(int(a) > int(b))}",
            key,
        )
        correct = values["XY".index(which)]
        refs[key] = (correct, int(a), int(b))
    answers = {
        r["id"]: r["correct"]
        for r in map(
            json.loads, (work / f"{split}-answers.jsonl").read_bytes().splitlines()
        )
    }
    require(
        answers == {k: int(v == max(a, b)) for k, (v, a, b) in refs.items()},
        "answer identity",
    )
    counts = Counter(k.split("-")[1] for k in refs)
    require(
        counts
        == (
            {"net": 1236, "copy": 384}
            if split == "pilot"
            else {"net": 4096, "copy": 1024}
        ),
        counts,
    )
    return refs


def series(work, split, refs):
    # Keep literal answer values instead of encoding truth or candidate numbers.
    choices = {}
    for judge in JUDGES:
        rows = (
            (work / "inference" / split / judge / "scores.jsonl")
            .read_text()
            .splitlines()
        )
        require(len(rows) == len(refs), judge)
        for r in map(json.loads, rows):
            k = r["id"]
            _, a, b = refs[k]
            require((judge, k) not in choices, k)
            require(math.isfinite(r["a"] - r["b"]), k)
            choices[judge, k] = b if r["b"] > r["a"] else a
    return choices


def report(refs, choices, task):
    totals = Counter()
    opposing = Counter()
    active = Counter()
    agree = Counter()
    answers = {}
    count = 0
    for k, (win, _, _) in refs.items():
        if not k.endswith("-0") or k.split("-")[1] != task:
            continue
        base = k[:-1]
        count += 1
        flipped = [j for j in JUDGES if choices[j, k] != choices[j, base + "1"]]
        if len(flipped) == 2:
            hold = next(j for j in JUDGES if j not in flipped)
            active[hold] += 1
            agree[hold] += int(choices[hold, k] == win)
        for j in JUDGES:
            totals[j] += sum(int(choices[j, base + b] == win) for b in "01")
        for sequence in itertools.product("01", repeat=3):
            votes = [
                choices[j, base + b] for j, b in zip(JUDGES, sequence, strict=True)
            ]
            name = "".join(str(int(b != sequence[0])) for b in sequence)
            if len(flipped) == 2:
                i, j = flipped
                opposing[name] += int(votes[JUDGES.index(i)] != votes[JUDGES.index(j)])
            answer = sorted(votes)[1]
            totals[name] += int(win == answer)
            answers[base, name] = answers.get((base, name), 0) + int(
                answer == max(refs[k][1:])
            )
    return count, totals, opposing, active, agree, answers


def check(work, split, out):
    refs = parse(work, split)
    choices = series(work, split, refs)
    expected = list(csv.DictReader((out / "comparisons.csv").open()))
    schemes = ("000", "001", "010", "011")
    if split == "pilot":
        pilots = refs, choices
    else:
        p = parse(work, "pilot")
        pilots = p, series(work, "pilot", p)
    _, _, cancel, _, _, _ = report(*pilots, "net")
    winners = [
        name for name in schemes if cancel[name] == max(cancel[s] for s in schemes)
    ]
    for task in ("net", "copy"):
        n, totals, _, active, correct, answers = report(refs, choices, task)
        fractions = {k: Fraction(totals[k], 2 * n) for k in schemes + JUDGES}
        assigned = sum(fractions[k] for k in winners) / len(winners)
        iid = sum(fractions[k] for k in schemes) / 4
        lookup = {r["comparator"]: r for r in expected if r["task"] == task}
        for k, value in {**fractions, "assigned": assigned, "independent": iid}.items():
            key = "order_" + k if k in schemes else k
            require(
                abs(float(lookup[key]["accuracy_pct"]) - 100 * value) < 1e-8,
                (task, key),
            )
        for row in csv.DictReader((out / "cells.csv").open()):
            if row["task"] == task and row["member"] != "all":
                require(
                    (active[row["member"]], correct[row["member"]])
                    == (int(row["n"]), int(row["correct"])),
                    row["member"],
                )

        def d(base, answers=answers):
            rates = {s: Fraction(answers[base, s], 2) for s in schemes}
            return (
                sum(rates[k] for k in winners) / len(winners) - sum(rates.values()) / 4
            )

        bound = (
            sum(
                abs(d(base) - d(base.replace("-X-", "-Y-")))
                for base, scheme in answers
                if "-X-" in base and scheme == "000"
            )
            / n
        )
        require(
            abs(float(lookup["independent"]["paired_cap_pp"]) - 100 * bound) < 1e-8,
            "paired cap",
        )
        print(
            f"{task}: {n * 8} order vectors, assigned minus independent {(assigned - iid) * 100} pp, paired cap {100 * bound} pp"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("split", choices=["pilot", "assessment"])
    p.add_argument("out", type=Path, nargs="?")
    args = p.parse_args()
    if args.out is None:
        print("Verified prompts", len(parse(args.work, args.split)))
    else:
        check(args.work, args.split, args.out)


if __name__ == "__main__":
    main()
