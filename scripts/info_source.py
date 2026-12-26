"""Verify the SHP data, apply exclusions and export text-free split records."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from committee_source import digest, read, write
from hh_source import fetch, first, location, pilot, reason, select, verify
from info_math import BUDGET, DOC, teams
from mono_source import location as rb2path
from mono_source import prior
from mono_source import sources as rb2files
from reward_source import norm

PIN = "32dbcd5769dff156c8dba0d47309cd38d449e72d88a541e26d0f3a205b04eaec"


def sources():
    path = DOC / "sources.csv"
    rows = read(path)
    if (
        hashlib.sha256(path.read_bytes()).hexdigest() != PIN
        or rows[1:] != read(DOC.parent / "dissent/sources.csv")[1:]
    ):
        raise ValueError("SHP inputs changed")
    return rows


def references(rows, seen):
    counts = Counter()
    groups = {}
    for r in sorted(rows, key=lambda x: x["id"]):
        if len(r["prompt"]) != 1:
            raise ValueError("Expected single-turn prompts")
        h = first(r)
        rejected = reason(r, seen, set())
        if rejected or h in groups:
            counts[rejected or "repeat"] += 1
            continue
        left, right = digest(r["chosen"]), digest(r["rejected"])
        a, b = norm(r["chosen"]), norm(r["rejected"])
        answer = int(left < right)
        wc = (len(a.split()), len(b.split()))
        groups[h] = {
            "id": r["id"],
            "first_sha256": h,
            "pilot": pilot(h),
            "answer": answer,
            "turns": (norm(r["prompt"][0]["content"]),),
            "chosen": a,
            "rejected": b,
            "community": r["subset"],
            "words1": wc[1 - answer],
            "words0": wc[answer],
        }
        if not r["subset"]:
            raise ValueError("Missing community")
    items = {x["id"]: x for x in groups.values()}
    if len(items) != len(groups):
        raise ValueError("Repeated ID")
    return items, counts


def collect():
    files = sources()
    for f in files:
        verify(location(f), f)
    rb2 = rb2files()[0]
    verify(rb2path(rb2), rb2)
    seen = prior()
    seen.update(
        digest(norm(s))
        for s in pq.read_table(rb2path(rb2), columns=["prompt"])["prompt"].to_pylist()
    )
    rows = pq.read_table(location(files[0])).to_pylist()
    if len(rows) != 1741 or len({r["id"] for r in rows}) != 1741:
        raise ValueError("Unexpected input coverage")
    data, bad = references(rows, seen)
    roster = []
    panel = {}
    for f in files[1:]:
        with location(f).open() as stream:
            raw = json.load(stream)
        rec, assignment = select(data, f["name"], raw, "shp")
        roster.append(rec)
        if assignment is not None:
            panel[f["name"]] = assignment
        del raw
    return data, bad, roster, panel


def build(out):
    data, bad, roster, panel = collect()
    out.mkdir(parents=True)
    write(out / "roster.csv", roster)
    if len(panel) != 13:
        raise ValueError("Failed complete roster condition")
    names = sorted(panel)
    t = teams(names, names)
    keys = sorted(k for k in data if all(k in votes for votes in panel.values()))
    flags = {k: any(v[k] == "T" for v in panel.values()) for k in keys}
    info = {
        "input": 1741,
        "overlap": bad["original"],
        "duplicate_post": bad["repeat"],
        "empty_turn": bad["empty_turn"],
        "bad_answers": bad["identical_or_empty"],
        "eligible": len(data),
        "complete": len(keys),
        "models": len(names),
        "teams": len(t),
    }
    communities = Counter()
    for split in ("pilot", "evaluation"):
        sel = [k for k in keys if data[k]["pilot"] == (split == "pilot")]
        info[split + "_with_ties"] = sum(flags[k] for k in sel)
        if split == "pilot":
            sel = [k for k in sel if not flags[k]]
            x = np.array([[int(panel[m][k]) for m in names] for k in sel])
            disagreements = np.ptp(x[:, t], axis=2).sum(axis=0)
            info["min_disagreements"] = int(disagreements.min())
            info["max_disagreements"] = int(disagreements.max())
        info[split] = len(sel)
        for k in sel:
            communities[split, data[k]["community"]] += 1
        write(
            out / f"{split}_index.csv",
            (
                {key: data[k][key] for key in ("id", "first_sha256", "community")}
                for k in sel
            ),
        )
        write(
            out / f"{split}_votes.csv",
            ({"model": m, "votes": "".join(panel[m][k] for k in sel)} for m in names),
        )
        write(
            out / f"{split}_labels.csv",
            ({"id": k, "reference": data[k]["answer"]} for k in sel),
        )
        write(
            out / f"{split}_lengths.csv",
            ({key: data[k][key] for key in ("id", "words0", "words1")} for k in sel),
        )
    tags = sorted({tag for part, tag in communities})
    info["communities"] = len(tags)
    info["at_least_20"] = sum(communities["evaluation", c] >= 20 for c in tags)
    info["passed"] = int(
        info["teams"] == 89
        and info["pilot"] >= 400
        and info["evaluation"] >= 900
        and info["at_least_20"] >= 10
        and info["min_disagreements"] >= BUDGET
    )
    print(info)
    write(out / "coverage.csv", [info])
    write(
        out / "communities.csv",
        (
            {
                "community": c,
                "pilot": communities["pilot", c],
                "evaluation": communities["evaluation", c],
            }
            for c in tags
        ),
    )
    if info["passed"] != 1:
        raise ValueError("Failed coverage conditions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["fetch", "build"])
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.step == "fetch":
        fetch(sources()[0])
    elif args.out:
        build(args.out)
    else:
        cli.error("Specify --out")
