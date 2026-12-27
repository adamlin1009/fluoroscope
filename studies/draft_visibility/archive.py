"""Read-only adapter for the completed expansion. No pilot or evaluation key I/O."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from studies.review_or_resample.analysis import PUBLIC, _validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent / "review_or_resample"
PRIVATE = ROOT / "artifacts/reviewer/draft_visibility"
BANK = PRIVATE.parent / "expansion/private"
SEED = 731201
NAMES = ("wrong", "correct", "defer")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(
            obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def records(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def checked():
    """Check the original public receipts before streaming records."""
    m = json.loads((OLD / "results/manifest.json").read_bytes())["join"]
    r = json.loads((OLD / "manifests/selection.json").read_bytes())
    check(m == json.loads((BANK / "joined/release.json").read_bytes()), "Release mismatch")
    paths = [
        ("joined/decisions.jsonl", m["files"]["decisions"]),
        ("population/links.json", r["links"]),
        ("population/roster.jsonl", r["selected"]),
    ]
    for file, expected in paths:
        check(sha(BANK / file) == expected, "Changed scored bank or roster")
    return {file: expected for file, expected in paths}


@dataclass
class Archive:
    tables: dict
    roster: dict
    ids: dict
    truth: dict
    clusters: dict
    digests: dict


def components(groups, links):
    """Include links through intermediate groups absent in a subgroup."""
    parent = {g: g for g in groups}

    def find(g):
        while g != parent[g]:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for a, b in links:
        left, right = sorted((find(a), find(b)))
        parent[right] = left
    return {g: find(g) for g in parent}


def load():
    digests = checked()
    full = list(records(BANK / "population/roster.jsonl"))
    check(len(full) == 10047 and len({r["id"] for r in full}) == len(full), "Invalid roster")
    clusters = components(
        {r["group"] for r in full}, json.loads((BANK / "population/links.json").read_bytes())
    )
    roster = {r["id"]: r for r in full if r["corpus"] in PUBLIC}
    ids = {task: sorted(k for k, r in roster.items() if r["corpus"] == task) for task in PUBLIC}
    check(tuple(map(len, ids.values())) == (2000, 2000, 420, 1227, 2000), "Population changed")
    rows = []
    truth = {}
    for r in records(BANK / "joined/decisions.jsonl"):
        if r["corpus"] == "stints":
            continue
        meta = roster[r["id"]]
        check(
            (r["group"], r["corpus"], r["fourth"] is not None)
            == (meta["group"], meta["corpus"], meta["phi"]),
            "Broken crosswalk",
        )
        truth[r["id"]] = r["label"]
        rows.append({k: v for k, v in r.items() if k != "cost"})
    check(len(rows) == 2 * len(roster) and set(truth) == set(roster), "Incomplete paired census")
    tables, extended = _validate(rows)
    check(extended, "Incomplete recovery schema")
    return Archive(tables, roster, ids, truth, clusters, digests)


def coded(bank, recovered=False):
    """Binary correctness (0/1) or deferral (2)."""

    def code(v):
        return np.where(v < 0, 2, v)

    return (
        code(bank.drafts),
        code(bank.recovered if recovered else bank.reads),
        code(bank.blind_recovered if recovered else bank.blind),
    )


def panel(v):
    return np.where((v == 2).any(-1), 2, (v.sum(-1) >= 2).astype(np.int8))
