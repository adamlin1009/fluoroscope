"""Trace the preference labels to original test files and explicitly count scores.

Verify full dialogs instead of comparing identifiers to derive source alignment.
No conversation or generation text is printed or written to the results.
"""

import argparse
import gzip
import hashlib
import json
import re
import urllib.request
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from committee_source import read, write
from hh_source import CACHE, DOC, SIZES, location, manifest, verify

ORIGINAL = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
PIN = "1f1f660cbc9553c26bb94582963047f92e90ffa5a14d82d20bc6ec8f3f3a17c9"


def get(row):
    name = row["subset"]
    f = CACHE / "original" / (name + ".jsonl.gz")
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/{ORIGINAL}/{name}/test.jsonl.gz"
        with (
            TemporaryDirectory(dir=f.parent) as temp,
            urllib.request.urlopen(url, timeout=50) as req,
        ):
            local = Path(temp) / "part"
            local.write_bytes(req.read(int(row["bytes"]) + 1))
            verify(local, row)
            local.rename(f)
    verify(f, row)
    with gzip.open(f, "rt") as fd:
        return [json.loads(r) for r in fd]


def text(s):
    return re.sub(r"\s+", " ", s.strip())


def history(records):
    # If comparison k continues an earlier comparison in this split, the string
    # before its last human turn is the preceding worker-selected alternative.
    links = Counter()
    for r in records:
        prefixes = {
            text(r[v].rsplit("\n\nHuman:", 1)[0])
            for v in ("chosen", "rejected")
            if "\n\nHuman:" in r[v]
        }
        if len(prefixes) == 1 and all(prefixes):
            links.update(prefixes)
    dialogs = [(text(r["chosen"]), text(r["rejected"])) for r in records]
    tally = Counter()
    for a, b in dialogs:
        x, y = a in links, b in links
        tally[
            "both" if x and y else "chosen" if x else "rejected" if y else "neither"
        ] += 1
    return set(dialogs), tally


def original(refs, out):
    p = DOC / "original.csv"
    if hashlib.sha256(p.read_bytes()).hexdigest() != PIN:
        raise ValueError("Original metadata changed")
    logs, issues = [], []
    for row in read(p):
        name = row["subset"]
        target = (
            "anthropic_harmless" if name.startswith("harmless") else "anthropic_helpful"
        )
        records = get(row)
        dialogs, links = history(records)
        stats = Counter()
        for r in refs[target]:
            if r["subset"] != name:
                continue
            preceding = " ".join(
                ("Human: " if s["role"] == "user" else "Assistant: ") + s["content"]
                for s in r["prompt"]
            )
            a, b = [
                text(preceding + " Assistant: " + r[k]) for k in ("chosen", "rejected")
            ]
            ordered = (a, b) in dialogs
            flipped = (b, a) in dialogs
            match = (
                "ambiguous"
                if ordered and flipped
                else "exact"
                if ordered
                else "opposite"
                if flipped
                else "unmatched"
            )
            stats[match] += 1
            if match != "exact":
                issues.append({"task": target, "id": r["id"], "reason": match})
        logs.append(
            {
                "subset": name,
                "original": len(records),
                "converted": sum(stats.values()),
                **{
                    k: stats[k] for k in ("exact", "ambiguous", "opposite", "unmatched")
                },
                **{
                    "continued_" + k: links[k]
                    for k in ("chosen", "rejected", "both", "neither")
                },
            }
        )
    write(out / "lineage.csv", logs)
    write(out / "mismatches.csv", issues)


def unbox(x):
    return float(x[0] if isinstance(x, list) else x)


def direct(sources, refs, out):
    # Go from raw score order to aggregate wins, without the A/B polynomial.
    values = {}
    tiers = read(DOC / "policies/counts.csv")
    roster = [row["model"] for row in read(DOC.parent / "reward/selection/rank.csv")]
    packet = DOC / "votes"
    for s in sources:
        if s["part"] != "scores":
            continue
        model = s["name"]
        with location(s).open() as fd:
            raw = json.load(fd)
        ident = {
            (k, i): j
            for j, (k, i) in enumerate(zip(raw["subset"], raw["id"], strict=True))
        }
        if len(ident) != len(raw["id"]):
            raise ValueError("Duplicate comparison")
        for name in SIZES:
            original_rows = {str(r["id"]): r for r in refs[name]}
            for group in ("pilot", "evaluation"):
                root = packet / name
                keys = read(root / (group + "_index.csv"))
                labels = read(root / (group + "_labels.csv"))
                enc = next(
                    r["votes"]
                    for r in read(root / (group + "_votes.csv"))
                    if r["model"] == model
                )
                answers = []
                for record, label, code in zip(keys, labels, enc, strict=True):
                    i = record["id"]
                    x = original_rows[i]
                    j = ident[name, int(i)]
                    votes = {}
                    for side in ("chosen", "rejected"):
                        rendered = text(raw["text_" + side][j])
                        if text(x[side]) not in rendered or not all(
                            text(t["content"]) in rendered for t in x["prompt"]
                        ):
                            raise ValueError("Conversation mismatch")
                        votes[side] = unbox(raw["scores_" + side][j])
                    a, b = votes["chosen"], votes["rejected"]
                    result = 0.5 if a == b else int(a > b)
                    if result != 0.5 and int(raw["results"][j]) != result:
                        raise ValueError("Incorrect reference direction")
                    sign = int(
                        hashlib.sha256(x["chosen"].encode()).digest()
                        < hashlib.sha256(x["rejected"].encode()).digest()
                    )
                    if (
                        label["id"] != i
                        or sign != int(label["reference"])
                        or result != (0.5 if code == "T" else int(code == str(sign)))
                    ):
                        raise ValueError("Corrupted vote orientation")
                    answers.append(result)
                values[name, group, model] = np.array(answers)
        del raw

    rows = []
    for task in SIZES:
        trials = [row for row in tiers if row["task"] == task]
        by_model = sorted({m for t, _, m in values if t == task})
        population = np.stack([values[task, "evaluation", m] for m in by_model])
        selected = majority = 0
        references = [
            float(row["vote_minus_select_pp"])
            for row in read(DOC / "results/trios.csv")
            if row["task"] == task
        ]
        if len(trials) != len(list(combinations(by_model, 3))):
            raise ValueError("Trio mismatch")
        for trial, expected in zip(trials, references, strict=True):
            team = [roster[int(trial[s]) - 1] for s in ("first", "second", "third")]
            first, second, third = [values[task, "pilot", m] for m in team]
            good = ((second + third == 2) & (first == 0)).sum()
            bad = ((second + third == 0) & (first == 1)).sum()
            if good != int(trial["local_wins"]) or good + bad != int(
                trial["local_disagreements"]
            ):
                raise ValueError("Pilot labels do not reproduce the decision")
            a, b, c = [values[task, "evaluation", m] for m in team]
            accuracy = (a * b + a * (1 - b) * c + (1 - a) * b * c).mean()
            if abs(100 * (accuracy - a.mean()) - expected) > 1e-9:
                raise ValueError("Mismatch on fixed triple")
            selected += a.mean()
            majority += accuracy
        rows.append(
            {
                "task": task,
                "non_tied_votes": int((population != 0.5).sum()),
                "tied_votes": int((population == 0.5).sum()),
                "random_pct": 100 * population.mean(),
                "majority_pct": 100 * majority / len(trials),
                "selected_pct": 100 * selected / len(trials),
                "checked_triples": len(trials),
            }
        )
    write(out / "direct.csv", rows)


def check(out):
    sources = manifest()
    for row in sources:
        verify(location(row), row)
    refs = {
        s["name"]: pq.read_table(location(s)).to_pylist()
        for s in sources
        if s["part"] == "reference"
    }
    out.mkdir(parents=True)
    original(refs, out)
    direct(sources, refs, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    check(p.parse_args().out)
