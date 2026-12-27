"""Future descriptive report. Verify all human returns before opening the old evaluation join."""

import json
from collections import Counter
from itertools import permutations
from math import sqrt
from statistics import fmean, variance

from .forms import (
    ARCHIVE,
    COUNTS,
    N,
    PRIVATE,
    ROOT,
    archive,
    checked,
    compact,
    require,
    select,
)
from .workflow import CODES, disposition, store

SUMMARY = "22ad681951966555f43f8fada9f18f318f8716d34f91bb449a61af2b052f6373"
STRATA = ("split", "unanimous")
READINGS = ("benchmark", "first", "second", "adjudicated")


def effects(row, label):
    """Full-denominator probabilities and the paired contrast under one binary answer."""
    writer = int(sum(row["drafts"]) >= 2)
    correct = 0
    for order in permutations(range(3)):
        votes = [row["votes"][r][slot] for r, slot in enumerate(order)]
        if None not in votes:
            correct += int((sum(votes) >= 2) == label)
    right = int(writer == label)
    return {
        "differs": int(label != row["label"]),
        "writer": right,
        "review": correct / 6,
        "gain": (correct - 6 * right) / 6,
    }


def observation(row, decision):
    a, b = decision["first"], decision["second"]
    values = {
        "agree": int(a[0] == b[0]),
        "either_flag": int("clear" != a[1] or "clear" != b[1]),
        "referred": int(decision["status"] != "agreement"),
        "unresolved": int(decision["status"] == "unresolved"),
    }
    for reader, vote in (("first", a), ("second", b)):
        for code in CODES:
            values[f"{reader}.{code}"] = int(vote[1] == code)
    labels = {
        "benchmark": row["label"],
        "first": int(a[0] == "YES"),
        "second": int(b[0] == "YES"),
        "adjudicated": None if decision["answer"] is None else int(decision["answer"] == "YES"),
    }
    alternatives = [effects(row, k) for k in (0, 1)]
    for name, label in labels.items():
        for k in alternatives[0]:
            outcomes = [e[k] for e in alternatives] if label is None else [alternatives[label][k]]
            # Minimize and maximize the paired gain directly, on each case.
            values[f"{name}.{k}.low"] = min(outcomes)
            values[f"{name}.{k}.high"] = max(outcomes)
    return values


def conditional(records):
    fields = (
        "benchmark.gain",
        "adjudicated.differs",
        "adjudicated.writer",
        "adjudicated.review",
        "adjudicated.gain",
    )
    return {
        "n": len(records),
        "means": {key: fmean(r[key + ".low"] for r in records) for key in fields}
        if records
        else None,
    }


def summarize(cases, decisions, ballots):
    means, reports = {}, {}
    for stratum in STRATA:
        ids = [c.uid for c in cases if c.stratum == stratum]
        records = [observation(ballots[uid], decisions[uid]) for uid in ids]
        cross = Counter((decisions[uid]["first"][0], decisions[uid]["second"][0]) for uid in ids)
        n = len(records)
        fraction = n / COUNTS[stratum]
        require(1 < n <= COUNTS[stratum], "Sampling size")
        metrics = {}
        for key in records[0]:
            values = [r[key] for r in records]
            metrics[key] = {
                "mean": fmean(values),
                "sampling_se": sqrt((1 - fraction) * variance(values) / n),
            }
            if not key.endswith((".low", ".high")):
                metrics[key]["count"] = sum(values)
        means[stratum] = metrics
        reports[stratum] = {
            "n": n,
            "first_by_second": {x: {y: cross[x, y] for y in ("YES", "NO")} for x in ("YES", "NO")},
            "all": metrics,
            "resolved": conditional([r for r in records if not r["unresolved"]]),
            "clear_initial_agreement": conditional([r for r in records if not r["referred"]]),
        }
    valid = sum(COUNTS[s] for s in STRATA)
    reports["valid_triples"] = {
        key: {
            "mean": sum(COUNTS[s] * means[s][key]["mean"] for s in STRATA) / valid,
            "sampling_se": COUNTS["unanimous"] * means["unanimous"][key]["sampling_se"] / valid,
        }
        for key in means["split"]
    }
    reports["trigger_minus_writer_all_original_inputs"] = {
        f"{name}.{side}": COUNTS["split"] * means["split"][f"{name}.gain.{side}"]["mean"] / N
        for name in READINGS
        for side in ("low", "high")
    }
    return reports


def run():
    frame, notice = archive()
    cases = select(frame)
    locked = disposition(PRIVATE, cases, notice, "verify")
    path = PRIVATE / "coordinator"
    decisions = json.loads(checked(path / "dispositions.json", locked["sealed_sha256"]))["results"]
    require(set(decisions) == {c.uid for c in cases}, "Missing decision")
    # This is the only entry point that opens references. No fallback to a key bank.
    meta = json.loads(checked(ROOT / "studies/draft_eval/results/summary.json", SUMMARY))
    raw = checked(
        ARCHIVE / "draft_eval/private/joined/tabfact.jsonl", meta["access"]["signed"]["tabfact"]
    )
    rows = [json.loads(s) for s in raw.splitlines()]
    require([r["id"] for r in rows] == [c.uid for c in frame], "Wrong archive order")
    ballots = {r["id"]: r for r in rows if r["id"] in decisions}
    report = {"human": locked, "measures": summarize(cases, decisions, ballots)}
    store(path / "sensitivity.json", compact(report), True)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
