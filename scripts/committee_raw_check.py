"""Independent reconstruction using the stored HELM files and literal vote counts."""

import csv
import gzip
import json
import math
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

ROOT = Path("docs/research/committee")
RAW = Path("artifacts/reviewer/committee-v1/raw")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify_task(task, hashes):
    negative, positive = ("no", "yes") if task == "boolq" else ("negative", "positive")
    votes = ROOT / "votes"
    roster = read(votes / f"{task}_runs.csv")
    code = {
        (r["key"], int(r["trial"])): r["votes"]
        for r in read(votes / f"{task}_votes.csv")
    }
    ref_items = read(votes / f"{task}_items.csv")
    item_order = [v["input_sha256"] for v in ref_items]
    reference = {r["input_sha256"]: r["truth"] for r in ref_items}
    included = {}
    samples = {}
    bare, extra, unknown = 0, 0, 0
    for row in roster:
        key = row["key"]
        root = RAW / task / key
        for part in ("run_spec", "instances", "display_predictions"):
            filename = root / (part + ".json.gz")
            if sha256(filename.read_bytes()).hexdigest() != hashes[task, key, part]:
                raise ValueError("Changed source bytes")
        id_map = {}
        target = {}
        with gzip.open(root / "instances.json.gz", "rt") as f:
            for r in json.load(f):
                if "perturbation" in r:
                    continue
                text = r["input"]["text"]
                fingerprint = sha256(text.encode()).hexdigest()
                if r["id"] in id_map or fingerprint in target:
                    raise ValueError("Repeated original")
                id_map[r["id"]] = fingerprint
                (ref,) = r["references"]
                if ref["tags"] != ["correct"] or ref["output"]["text"].lower() not in (
                    negative,
                    positive,
                ):
                    raise ValueError("Unexpected ground truth")
                target[fingerprint] = (
                    "1" if ref["output"]["text"].lower() == positive else "0"
                )
        samples.setdefault(row["panel"], id_map)
        if (target == reference) != (row["status"] != "other panel"):
            raise ValueError("Input or label alignment failed")
        if target != reference:
            continue
        outputs = {}
        with gzip.open(root / "display_predictions.json.gz", "rt") as f:
            for r in json.load(f):
                if "perturbation" in r:
                    continue
                idx = r["train_trial_index"], id_map[r["instance_id"]]
                if idx in outputs:
                    raise ValueError("Duplicated output")
                text = (r["predicted_text"] or "").strip().casefold()
                words = re.split(r"\W+", text)
                if words[0] in (negative, positive) and not {negative, positive} <= set(
                    words
                ):
                    value = "1" if words[0] == positive else "0"
                    if text in (negative, positive):
                        bare += 1
                        if float(r["stats"]["quasi_exact_match"]) != int(
                            target[idx[1]] == value
                        ):
                            raise ValueError("Literal answer differs from HELM grading")
                    else:
                        extra += 1
                else:
                    value = "?"
                    unknown += 1
                outputs[idx] = value
        for j in {t for t, _ in outputs}:
            parsed = "".join(outputs.get((j, idx), "?") for idx in item_order)
            if parsed != code[key, j]:
                raise ValueError("Independent parser mismatch")
            if j == 0 and parsed.count("?") <= 10:
                included[key] = parsed
    if set(included) != {r["key"] for r in roster if r["status"] == "included"}:
        raise ValueError("Eligibility check failed")
    if len(samples) == 2:
        a, b = samples.values()
        same = set(a) & set(b)
        print(
            task,
            "common IDs",
            len(same),
            "exact matches at same ID",
            sum(a[k] == b[k] for k in same),
            "common texts",
            len(set(a.values()) & set(b.values())),
        )
    m = len(included)
    totals = Counter()
    groups = set()
    for j, answers in enumerate(zip(*included.values(), strict=True)):
        if "?" in answers:
            continue
        n = answers.count(ref_items[j]["truth"])
        groups.add(ref_items[j]["cluster_sha256"])
        totals["cases"] += 1
        totals["correct"] += n
        totals["majority"] += math.comb(n, 3) + (m - n) * math.comb(n, 2)
        totals["unanimous"] += math.comb(n, 3) + math.comb(m - n, 3)
    cases = totals["cases"]
    (obs,) = [
        r
        for r in read(ROOT / "results/effects.csv")
        if r["task"] == task
        and r["analysis"] == "primary"
        and r["condition"] == "observed"
    ]
    (coverage,) = [r for r in read(ROOT / "results/coverage.csv") if r["task"] == task]
    if (
        cases != int(coverage["questions"])
        or len(groups) != int(coverage["clusters"])
        or m != int(coverage["models"])
    ):
        raise ValueError("Incorrect committee counts")
    for estimate, reported in (
        (100 * totals["correct"] / (cases * m), obs["adviser_pct"]),
        (100 * totals["majority"] / (cases * math.comb(m, 3)), obs["majority_pct"]),
        (
            100 * totals["unanimous"] / (cases * math.comb(m, 3)),
            coverage["unanimous_pct"],
        ),
    ):
        if abs(estimate - float(reported)) > 1e-8:
            raise ValueError("Independent count failed")
    print(
        task,
        "verified",
        m,
        "configurations,",
        cases,
        "questions,",
        bare,
        "literal answers checked against HELM,",
        extra,
        "with extra text,",
        unknown,
        "unparsed.",
    )


if __name__ == "__main__":
    hashes = {
        (r["task"], r["key"], r["part"]): r["sha256"]
        for r in read(ROOT / "votes/downloads.csv")
    }
    for task in ("boolq", "imdb"):
        verify_task(task, hashes)
