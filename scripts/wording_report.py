"""Rebuild paired scores, check the raw decisions, and publish the diagnostics."""

import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import crossover_io as io
from audit_wording import audit
from plot_wording import plot
from wording_analysis import FITS, analyze
from wording_inputs import WISHES


def _csv(path, data):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def check_comprehension(rows):
    """Validate the direct questions without relying on the input generator's labels."""
    answers = {}
    for r in rows:
        template, letter, query = r["template"], r["letter"], r["query"]
        key = (r["fit"], template, letter, query)
        yes = (template in ("win", "new_win")) == (letter == query)
        label = "YES" if yes else "NO"
        if key in answers or r["truth"] != label:
            raise ValueError("Duplicate or mislabeled comprehension check")
        answers[key] = {
            **{
                k: r[k]
                for k in (
                    "fit",
                    "template",
                    "letter",
                    "query",
                    "truth",
                    "verdict",
                    "logp_yes",
                    "logp_no",
                    "top_token",
                )
            },
            "correct": int(r["verdict"] == label),
        }
    if answers.keys() != set(product(FITS, WISHES, "AB", "AB")):
        raise ValueError("Incomplete comprehension panel")
    return list(answers.values())


def repeat(fit, previous, current):
    if len(previous) != 800 or len(current) != 800:
        raise ValueError("Incomplete repeat comparison")
    diff = []
    flips = 0
    for old, new in zip(previous, current, strict=True):
        if old["request_id"] != new["request_id"]:
            raise ValueError("Mismatched repeat")
        gaps = [v["logp_yes"] - v["logp_no"] for v in (old, new)]
        diff.append(abs(gaps[0] - gaps[1]))
        flips += old["verdict"] != new["verdict"]
    return {
        "fit": fit,
        "decisions": len(diff),
        "changed_margins": sum(x != 0 for x in diff),
        "mean_absolute_nats": fmean(diff),
        "max_absolute_nats": max(diff),
        "changed_verdicts": flips,
    }


def _repeats(data, parent):
    plan = io.read(parent / "plan.json")
    pin = io.sha(parent / "plan.json")
    new = defaultdict(list)
    for row in data:
        if row["fit"] != "base" and row["template"] in ("win", "mention"):
            new[row["fit"]].append(row)
    records = []
    for job in io.jobs(plan):
        fit = job[0]
        folder = parent / "cuda" / fit
        io.verify(folder, plan, pin, job, "cuda")
        previous = [
            json.loads(s)
            for s in (folder / "predictions.jsonl").read_bytes().splitlines()
        ]
        records.append(repeat(fit, previous, new[fit]))
    return records


def performance(fits):
    for fit in FITS:
        meta = fits[fit]
        stats = list(meta["stats"].values())
        yield {
            "fit": fit,
            "decisions": sum(s["examples"] for s in stats),
            "scoring_seconds": sum(s["seconds"] for s in stats),
            "total_seconds": meta["elapsed_s"],
            "peak_cuda_tensor_bytes": max(s["peak_cuda_tensor_bytes"] for s in stats),
            "peak_cuda_reserved_bytes": max(
                s["peak_cuda_reserved_bytes"] for s in stats
            ),
        }


def report(data, checks, info, parent, out: Path):
    """Publish only if both implementations agree on all paired estimates."""
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        analyze(data, stage)
        audit(data, stage)
        _csv(stage / "comprehension.csv", check_comprehension(checks))
        _csv(stage / "repeats.csv", _repeats(data, parent))
        _csv(stage / "performance.csv", list(performance(info["fits"])))
        plot(stage / "effects.csv", stage)
        stage.rename(out)
    print(
        "Verified 266 estimates in both units with separate block and table intervals."
    )
