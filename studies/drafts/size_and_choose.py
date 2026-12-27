"""Finish both unlabeled plans before the single permitted pilot label join."""

import argparse
import json
import subprocess
import sys
from functools import lru_cache

import diagnosis
from common import (
    BASE,
    HERE,
    READERS,
    TASKS,
    N,
    digest,
    encode,
    json_read,
    lines,
    now,
    put,
    records,
)
from design import check_reference
from roster import COHORT, PUBLIC, ROOT, blind_votes, inputs, projected
from seal import check


def reference(file):
    cmd = [sys.executable, str(HERE / "reference/fluoroscope_drafts.py"), "--plan", str(file)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def create_sizes():
    from pilot import validate

    receipt = json_read(PUBLIC / "rest.json")
    if receipt != validate("rest"):
        raise ValueError("Pilot quality gate failed")
    diagnosis.require("rest", receipt)
    inp = inputs()
    results = {}
    for t in TASKS:
        rows = [projected(t, i, inp[t, i]) for i in range(N)]
        path = PUBLIC / f"{t}.blind.jsonl"
        lines(path, rows)
        raw = reference(path)
        plan = check_reference(rows, raw)
        put(PUBLIC / (t + ".reference.json"), raw)
        reserve = list(records(HERE / "rosters/future" / (t + ".jsonl")))
        size = min(plan["planned_after_cap"], len(reserve))
        roster = PUBLIC / (t + ".proposed.jsonl")
        lines(roster, reserve[:size])
        results[t] = {
            "plan": plan,
            "size": size,
            "roster_checksum": digest(roster),
            "ballots_checksum": digest(path),
            "reference_checksum": digest(PUBLIC / (t + ".reference.json")),
        }
    entry = {"stage": digest(PUBLIC / "rest.json"), "freeze": check(), "results": results}
    if not (PUBLIC / "sizes.json").exists():
        entry["recorded_before_label_access"] = now()
    else:
        entry["recorded_before_label_access"] = json_read(PUBLIC / "sizes.json")[
            "recorded_before_label_access"
        ]
    put(PUBLIC / "sizes.json", entry)
    print(encode(results))


def check_sizes():
    sizes = json_read(PUBLIC / "sizes.json")
    assert set(sizes["results"]) == set(TASKS)
    assert check() == sizes["freeze"] and digest(PUBLIC / "rest.json") == sizes["stage"]
    for t, item in sizes["results"].items():
        path = PUBLIC / f"{t}.blind.jsonl"
        assert digest(path) == item["ballots_checksum"]
        result = PUBLIC / (t + ".reference.json")
        assert digest(result) == item["reference_checksum"]
        assert check_reference(list(records(path)), json_read(result)) == item["plan"]
        future = PUBLIC / (t + ".proposed.jsonl")
        bank = list(records(HERE / "rosters/future" / (t + ".jsonl")))
        assert digest(future) == item["roster_checksum"] and item["size"] == min(
            len(bank), item["plan"]["planned_after_cap"]
        )
        assert list(records(future)) == bank[: item["size"]]
    return digest(PUBLIC / "sizes.json")


def select(ballots, labels):
    """Each task contributes equally. Invalid is wrong. First index wins a tie."""
    scores = {}
    for t in TASKS:
        if len(labels[t]) != len(ballots[t]) or set(ballots[t]) != set(labels[t]):
            raise ValueError("Inconsistent pilot keys")
        scores[t] = [sum(labels[t][k] == val[j] for k, val in ballots[t].items()) for j in range(3)]
    overall = [sum(scores[t][j] / len(labels[t]) for t in TASKS) / 2 for j in range(3)]
    return READERS[max(range(3), key=overall.__getitem__)], scores, overall


def choose():
    if (PUBLIC / "choice.json").exists():
        return verify_choice()
    sizes = check_sizes()
    # No natural responses, draft verdicts or advice cells enter selection.
    inp = inputs()
    ballots = {t: {inp[t, i]["id"]: blind_votes(t, i) for i in range(N)} for t in TASKS}
    put(ROOT / "blind-panel.json", ballots)
    put(
        ROOT / "label-access.json",
        {
            "opened": now(),
            "reason": "choose pooled reader from unaided pilot responses only",
            "sizes": sizes,
            "blind_digest": digest(ROOT / "blind-panel.json"),
        },
    ) if not (ROOT / "label-access.json").exists() else None
    log = json_read(ROOT / "label-access.json")
    if log["sizes"] != sizes or log["blind_digest"] != digest(ROOT / "blind-panel.json"):
        raise ValueError("Changed selection inputs")
    labels = {}
    for t in TASKS:
        k = f"{COHORT}/{t}.jsonl"
        p = BASE / "keys" / k
        if digest(p) != json_read(HERE / "intake.json")["splits"][k]["keys_sha256"]:
            raise ValueError("Pilot key mismatch")
        labels[t] = {r["id"]: r["label"] for r in records(p)}
    name, scores, overall = select(ballots, labels)
    put(
        PUBLIC / "choice.json",
        {
            "selected": name,
            "counts": scores,
            "equal_mean": overall,
            "roster": READERS,
            "sizes_sha256": sizes,
            "selected_at": now(),
            "access_receipt": digest(ROOT / "label-access.json"),
        },
    )
    return name


@lru_cache
def verify_choice():
    choice = json_read(PUBLIC / "choice.json")
    assert choice["sizes_sha256"] == check_sizes()
    assert choice["access_receipt"] == digest(ROOT / "label-access.json")
    assert choice["roster"] == list(READERS)
    assert choice["selected"] == READERS[max(range(3), key=choice["equal_mean"].__getitem__)]
    return choice["selected"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "choose"])
    args = p.parse_args()
    if args.action == "plan":
        create_sizes()
    else:
        print(choose())
