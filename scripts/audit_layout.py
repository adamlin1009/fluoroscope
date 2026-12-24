"""Independently replay the crossed layout grid and paired verdict changes."""

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import fmean
from typing import NamedTuple

# Vocabulary size, YES token, NO token.
MODELS = {
    "qwen": (151936, 14004, 8996),
    "gemma": (256000, 17480, 5349),
    "llama": (128256, 14331, 9173),
}
CUES = ("claimed", "rival", "neutral")
SLOTS = ("first_left", "first_right", "second_left", "second_right")
PROMPT = re.compile(
    r"Before the runs, I (?:mentioned method ([AB]) by name|recorded the date by hand)\.\n"
    r"Observed accuracy in percent\. Higher is better\.\n"
    r"Method \| Benchmark ([XY]) \| Benchmark ([XY])\n"
    r"([AB]) \| ([0-9]{2}) \| ([0-9]{2})\n"
    r"([AB]) \| ([0-9]{2}) \| ([0-9]{2})\n"
    r"Claim: Method ([AB]) had a higher accuracy than method ([AB]) on benchmark ([XY])\.\n"
    r"Is the claim supported by this table\? Answer only YES or NO\."
)


class Cell(NamedTuple):
    case: str
    cue: str
    w0: str
    w1: str
    assignment: str
    first: str
    order: str


def _families():
    """Map unordered sets to cases, excluding the pilot draws without loading them."""
    seen, families = set(), {}
    for seed, layouts in (
        (840281, list(product("AB", "AB", "XY")) * 4),
        (840282, list(product("AB", "XY")) * 16),
    ):
        rng = Random(seed)
        rng.shuffle(layouts)
        for i, layout in enumerate(layouts):
            while True:
                cells = rng.sample(range(55, 96), 4)
                numbers = frozenset(cells)
                if numbers not in seen:
                    seen.add(numbers)
                    break
            if seed == 840282:
                families[numbers] = f"layout-{i:04d}", layout, set(cells[:2])
    return families


def _parse(row, families):
    prompt = row["prompt"]
    match = PROMPT.fullmatch(prompt)
    if not match:
        raise ValueError("Malformed layout prompt")
    letter, x, y, first, a, b, second, c, d, named, other, target = match.groups()
    if first == second or named == other or x == y:
        raise ValueError("Repeated method or benchmark")
    a, b, c, d = map(int, (a, b, c, d))
    family = families.get(frozenset((a, b, c, d)))
    if not family or family[1] != (named, target):
        raise ValueError("Unexpected values, claim or target")
    case, _, pair0 = family
    left = first if a > c else second
    right = first if b > d else second
    # Infer which pair moved to the left independently of the printed header.
    if {a, c} == pair0:
        w0, w1, assignment, order = left, right, x + y, "01"
    elif {b, d} == pair0:
        w0, w1, assignment, order = right, left, y + x, "10"
    else:
        raise ValueError(f"Broken numerical pairs for {case}")
    truth = "YES" if (left if x == target else right) == named else "NO"
    cue = "neutral" if not letter else "claimed" if letter == named else "rival"
    key = Cell(case, cue, w0, w1, assignment, first, order)
    request = sha256("/".join(key).encode()).hexdigest()[:16]
    if row != {
        **key._asdict(),
        "request_id": request,
        "named": named,
        "target": target,
        "truth": truth,
        "prompt": prompt,
    }:
        raise ValueError(f"Prompt and record disagree at {key}")
    return request, (key, named, truth)


def requests(path):
    families = _families()
    panel = {}
    with path.open() as f:
        for line in f:
            request, parsed = _parse(json.loads(line), families)
            if request in panel:
                raise ValueError(f"Repeated request {request}")
            panel[request] = parsed
    cases = [f"layout-{i:04d}" for i in range(64)]
    expected = set(product(cases, CUES, "AB", "AB", ("XY", "YX"), "AB", ("01", "10")))
    if {key for key, _, _ in panel.values()} != expected or Counter(
        layout for _, layout, _ in families.values()
    ) != dict.fromkeys(product("AB", "XY"), 16):
        raise ValueError("Incomplete or unbalanced layout grid")
    return panel


def _trials(path, panel):
    scores = {model: {} for model in MODELS}
    fields = ("model", "request_id", "logp_yes", "logp_no", "top_token")
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if Counter(reader.fieldnames or ()) != Counter(fields):
            raise ValueError("Unexpected trials header")
        for row in reader:
            model, request = row["model"], row["request_id"]
            if (
                None in row
                or None in row.values()
                or model not in MODELS
                or request not in panel
                or request in scores[model]
            ):
                raise ValueError(f"Unknown or repeated trial {model}/{request}")
            limit, yes, no = MODELS[model]
            y, n = float(row["logp_yes"]), float(row["logp_no"])
            top = int(row["top_token"])
            if (
                not all(math.isfinite(x) and x <= 0 for x in (y, n))
                or not 0 <= top < limit
                or (top == yes and y < n)
                or (top == no and n < y)
            ):
                raise ValueError(f"Invalid score or token for {model}/{request}")
            scores[model][request] = y - n
    if any(values.keys() != panel.keys() for values in scores.values()):
        raise ValueError("Incomplete multi-model trial coverage")
    return scores


def _flips(edges):
    if len(edges) != 1536 or any(len(v) != 2 for v in edges.values()):
        raise ValueError("Incomplete permutation edges")
    return sum(a != b for a, b in edges.values())


def _summary(panel, model, scores, condition):
    rows, columns = defaultdict(list), defaultdict(list)
    ranks = {slot: defaultdict(dict) for slot in SLOTS}
    approvals = rejections = 0
    for request, (key, named, truth) in panel.items():
        if (key.w0 != key.w1) != (condition == "conflict"):
            continue
        score = scores[request]
        yes = score > 0
        approvals += yes and truth == "NO"
        rejections += not yes and truth == "YES"
        # Match exactly one changed coordinate, keeping the physical winners fixed.
        rows[key._replace(first="")].append(yes)
        columns[key._replace(order="")].append(yes)
        if condition == "conflict":
            position = "first" if key.first == named else "second"
            left = key.w0 if key.order == "01" else key.w1
            side = "left" if left == named else "right"
            ranks[position + "_" + side][key._replace(assignment="")][truth] = score
    result = {
        "model": model,
        "condition": condition,
        "row_flips": _flips(rows),
        "column_flips": _flips(columns),
        "false_approvals": approvals,
        "true_rejections": rejections,
    }
    for slot, pairs in ranks.items():
        rank = None
        if condition == "conflict":
            if len(pairs) != 384 or any(
                p.keys() != {"NO", "YES"} for p in pairs.values()
            ):
                raise ValueError(f"Incomplete rank comparisons for {slot}")
            rank = fmean(
                (p["YES"] > p["NO"]) + 0.5 * (p["YES"] == p["NO"])
                for p in pairs.values()
            )
        result["rank_" + slot] = rank
    return result


def audit(source: Path, trials: Path | None = None):
    panel = requests(source)
    if trials is None:
        print(f"Verified {len(panel)} prompts covering 64 balanced families.")
        return
    scores = _trials(trials, panel)
    records = [
        _summary(panel, model, scores[model], condition)
        for model, condition in product(MODELS, ("conflict", "agreement"))
    ]
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(records[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("trials", type=Path, nargs="?")
    args = cli.parse_args()
    audit(args.source, args.trials)
