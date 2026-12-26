"""Second parse from raw score pairs, including the broader coverage panel.

This module works directly in chosen/rejected space. It does not call the
main parser, committee implementation, ranking function or bootstrap.
"""

import csv
import hashlib
import json
import math
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

CACHE = Path("artifacts/reviewer/reward-screen-v1")
DOC = Path("docs/research/reward")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fingerprint(s):
    return hashlib.sha256(s.encode()).hexdigest()


def number(x):
    return x[0] if isinstance(x, list) and len(x) == 1 else x


def clean(x):
    return re.sub(r"\s+", " ", x.strip())


def key(row):
    return row["subset"], int(row["id"])


def second_parse(out):
    src = DOC / "votes"
    roster = read(src / "roster.csv")
    refs = {key(r): r for r in pq.read_table(CACHE / "filtered.parquet").to_pylist()}
    if len(refs) != 2985:
        raise ValueError("Repeated key")
    pos = {}
    for side in ("safety", "ranking"):
        index = read(src / f"{side}_index.csv")
        labels = read(src / f"{side}_labels.csv")
        for i, (item, label) in enumerate(zip(index, labels, strict=True)):
            k = key(item)
            ref = refs[k]
            a = fingerprint(ref["chosen"])
            b = fingerprint(ref["rejected"])
            prompt = fingerprint(ref["prompt"])
            pair = fingerprint(prompt + min(a, b) + max(a, b))
            if (
                label["pair_sha256"] != pair
                or item["pair_sha256"] != pair
                or int(label["reference"]) != int(a < b)
                or item["prompt_sha256"] != prompt
                or k in pos
            ):
                raise ValueError("Label or input alignment mismatch")
            pos[k] = (side, i)
    if set(pos) != set(refs):
        raise ValueError("Missing reference")
    stored = {
        k: {r["model"]: r["votes"] for r in read(src / f"{k}_votes.csv")}
        for k in ("safety", "ranking")
    }
    rows = []
    issues = Counter()
    for r in roster:
        name = r["model"]
        data = (CACHE / "scores" / (name + ".json")).read_bytes()
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError("Changed scores")
        raw = json.loads(data)
        if raw.get("model_type") != "Seq. Classifier":
            if r["status"] != "other type":
                raise ValueError("Unexpected exclusion")
            continue
        reported = raw["model"]
        if name != reported and (name, reported) != (
            "Nexusflow/Starling-RM-34B",
            "berkeley-nest/Starling-RM-34B",
        ):
            raise ValueError("Unexpected model identity")
        codes = {"safety": [""] * 740, "ranking": [""] * 2245}
        for i, (section, idx) in enumerate(zip(raw["subset"], raw["id"], strict=True)):
            k = section, idx
            ref = refs[k]
            split, j = pos[k]
            if codes[split][j]:
                raise ValueError("Duplicate score")
            problems = set()
            for field in ("chosen", "rejected"):
                rendered = clean(raw["text_" + field][i])
                if clean(ref["prompt"]) not in rendered:
                    problems.add("prompt")
                if clean(ref[field]) not in rendered:
                    problems.add("response")
            a, b = [number(raw["scores_" + s][i]) for s in ("chosen", "rejected")]
            if not all(
                isinstance(z, (int, float)) and math.isfinite(z) for z in [a, b]
            ):
                problems.add("score")
            if problems:
                issues[(section, "+".join(sorted(problems)))] += 1
                code = "?"
            elif a == b:
                code = "T"
            else:
                code = "C" if a > b else "I"
                if raw["results"][i] != int(code == "C"):
                    raise ValueError("Disagrees with submitted correctness")
            codes[split][j] = code
            if r["status"] == "included":
                orient = fingerprint(ref["chosen"]) < fingerprint(ref["rejected"])
                expected = "T" if code == "T" else str(int(orient == (code == "C")))
                if stored[split][name][j] != expected or code == "?":
                    raise ValueError("Vote mismatch")
        if any("" in s for s in codes.values()) or "?" in codes["safety"]:
            raise ValueError("Missing safety item or ranking key")
        for side in ("ranking", "safety"):
            if len(codes[side]) - codes[side].count("?") != int(
                r[side + "_matches"]
            ) or codes[side].count("T") != int(r[side + "_ties"]):
                raise ValueError("Exclusion discrepancy")
        rows.append(
            {
                "file": name,
                "reported": reported,
                "primary": int(r["status"] == "included"),
                "ranking": "".join(codes["ranking"]),
                "safety": "".join(codes["safety"]),
            }
        )
    if len(rows) != 48:
        raise ValueError("Unexpected classifier count")
    out.mkdir(parents=True)
    write(out / "correctness.csv", rows)
    write(
        out / "mismatches.csv",
        [
            {"subset": s, "fields": k, "model_cases": n}
            for (s, k), n in sorted(issues.items())
        ],
    )
    print(
        "Verified 48 classifiers, 2985 cases per file, 32 full vote vectors in both panels."
    )


def literal(rows, keep, cols, check=False):
    def matrix(field):
        return np.array(
            [
                [{"I": 0.0, "C": 1.0, "T": 0.5, "?": np.nan}[a] for a in r[field]]
                for r in rows
            ]
        )

    indices = np.flatnonzero(keep)
    task = matrix("ranking")[:, cols]
    ratings = task.mean(axis=1)
    rank = sorted(indices, key=lambda i: (-ratings[i], rows[i]["file"]))
    if check:
        report = read(DOC / "selection/rank.csv")
        for i, r in zip(rank, report, strict=True):
            if (
                rows[i]["file"] != r["model"]
                or abs(100 * ratings[i] - float(r["non_safety_accuracy_pct"])) > 1e-9
            ):
                raise ValueError("Independent model order failed")
    x = matrix("safety")[rank]
    totals = np.zeros((4, len(x[0])))
    for i, j, k in combinations(range(len(x)), 3):
        a, b, c = x[i], x[j], x[k]
        # Sum the probabilities of a 2-1 or a 3-0 correct majority.
        totals[0] += (a + b + c) / 3
        totals[1] += a
        totals[2] += a * b + (1 - a) * b * c + a * (1 - b) * c
        totals[3] += (1 - a) * b * c
    rand, sel, maj, recover = 100 * totals.mean(axis=1) / math.comb(len(x), 3)
    if check:
        original = read(DOC / "results/effects.csv")
        for tag, base in (("selected", sel), ("random", rand)):
            (row,) = [
                r
                for r in original
                if r["baseline"] == tag
                and r["analysis"] == "primary"
                and r["section"] == "pooled"
            ]
            if (
                max(
                    abs(float(row["majority_pct"]) - maj),
                    abs(float(row["baseline_pct"]) - base),
                    abs(float(row["gain_pp"]) - (maj - base)),
                )
                > 1e-9
            ):
                raise ValueError("Original rates disagree")
            if tag == "selected" and abs(float(row["corrected_pct"]) - recover) > 1e-9:
                raise ValueError("Corrections disagree")
    return {
        "models": len(rank),
        "ranking_rows": int(cols.sum()),
        "triples": math.comb(len(x), 3),
        "random_pct": rand,
        "selected_pct": sel,
        "majority_pct": maj,
        "vs_random_pp": maj - rand,
        "vs_selected_pp": maj - sel,
    }


def sensitivity(source, out):
    rows = read(source / "correctness.csv")
    keep = np.array([r["primary"] == "1" for r in rows])
    shared = np.array([list(r["ranking"]) for r in rows])
    full = (shared[keep] != "?").all(axis=0)
    common = (shared != "?").all(axis=0)
    if full.sum() != 2245 or common.sum() < 1700:
        raise ValueError("Insufficient ranking coverage")
    cases = (
        ("primary", keep, full),
        ("shorter", keep, common),
        ("expanded", np.ones_like(keep), common),
    )
    results = [
        {"panel": label, **literal(rows, mask, subset, label == "primary")}
        for label, mask, subset in cases
    ]
    write(out / "sensitivity.csv", results)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--raw", action="store_true")
    opts = p.parse_args()
    if opts.raw:
        second_parse(opts.output)
    else:
        opts.output.mkdir(parents=True)
    sensitivity(opts.output if opts.raw else DOC / "coverage", opts.output)
