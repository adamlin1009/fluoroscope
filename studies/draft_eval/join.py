"""Only this local entry point can access the two evaluation references.

It always verifies both prediction banks. It has no task, path or pilot selector.
"""

from itertools import islice

from study import BASE, HERE, PILOT, P, WORK, SIZES, must, sources
from common import TASKS, digest, json_read, lines, now, put, records
from projection import paths
from seal_predictions import verified_joint, JOINT
from freeze import git, FROZEN
from analysis import analyze
from mechanisms import decomposition

PRIVATE = WORK / "private/joined"
RESULTS = HERE / "results"
TIME = PRIVATE / "access.json"
SEAL = PRIVATE / "joined.json"


def align(ballots, roster, keys):
    """Demand exact source order. Consume no references past the fixed prefix."""
    joined = []
    seen = set()
    fields = {"id", "group", "votes", "drafts", "blind", "signals", "pooled"}
    for r, s, k in zip(ballots, roster, islice(keys, len(roster)), strict=True):
        must(set(r) == fields and set(k) == {"id", "label"}, "Unexpected join fields")
        must(r["id"] == s["id"] == k["id"] and r["group"] == s["group"], "Source-key mismatch")
        must(r["id"] not in seen and r["group"] not in seen, "Repeated observation")
        seen.update([r["id"], r["group"]])
        must(type(k["label"]) is int and k["label"] in (0, 1), "Invalid reference")
        joined.append(dict(**r, label=k["label"]))
    return joined


def signed(t):
    must(t in SIZES, "Wrong corpus")
    return PRIVATE / (t + ".jsonl")


def open_both():
    joint = verified_joint()
    rosters = sources("evaluation")
    must(set(joint["predictions"]) == set(SIZES) == set(rosters), "Joint release required")
    for t, n in SIZES.items():
        must(joint["predictions"][t]["n"] == len(rosters[t]) == n, "Partial predictions")
    if not TIME.exists():
        put(
            TIME,
            dict(
                predictions=digest(JOINT),
                frozen=digest(FROZEN),
                checkpoint=git("rev-parse", "HEAD"),
                opened=now(),
            ),
        )
    log = json_read(TIME)
    must(
        log["predictions"] == digest(JOINT)
        and log["frozen"] == digest(FROZEN)
        and log["opened"] >= joint["sealed_at"],
        "Access order",
    )
    if not SEAL.exists():
        intake = json_read(PILOT / "intake.json")["splits"]
        for t in TASKS:
            name = "future/" + t + ".jsonl"
            key = BASE / "keys" / name
            must(
                key.resolve() == BASE.resolve() / "keys" / name
                and digest(key) == intake[name]["keys_sha256"],
                "Key integrity",
            )
            prediction = paths(t)[0]
            must(digest(prediction) == joint["predictions"][t]["ballots"], "Stale prediction")
            lines(signed(t), align(records(prediction), rosters[t], records(key)))
        put(SEAL, dict(log=log, signed={t: digest(signed(t)) for t in TASKS}))
    receipt = json_read(SEAL)
    must(
        receipt == dict(log=log, signed={t: digest(signed(t)) for t in TASKS}),
        "Joined record changed",
    )
    return receipt


def evaluate():
    receipt = open_both()
    print("Verified both prediction sets and aligned both local rosters", flush=True)
    plans = json_read(P / "sizes.json")["results"]
    links = json_read(PILOT / "source_links.json")
    results = {}
    for t in TASKS:
        out = analyze(signed(t), paths(t)[1], plans[t]["plan"]["pilot_rms_upper"], links)
        must(out["n"] == SIZES[t], "Unexpected denominator")
        results[t] = out
        print("Scored and independently checked", t, out["n"], flush=True)
    both = all("primary" in results[t] for t in TASKS)
    summary = dict(
        access=receipt,
        tasks={},
        preregistered_replication=all(
            "primary" in x and x["primary"]["positive"] for x in results.values()
        ),
        composition=decomposition(*(results[t]["natural"] for t in TASKS)) if both else None,
    )
    for t, out in results.items():
        path = RESULTS / (t + ".json")
        put(path, out)
        summary["tasks"][t] = digest(path)
    put(RESULTS / "summary.json", summary)
    print("Verified results", digest(RESULTS / "summary.json"))


if __name__ == "__main__":
    evaluate()
