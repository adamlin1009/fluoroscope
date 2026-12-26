"""Prepare the disjoint, deduplicated human summary preference study."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from committee_source import digest, read, write
from hh_source import CACHE, SIZES, fetch, first, location, pilot, select, verify
from hh_source import manifest as earlier
from reward_source import checked, norm, path

DOC = Path("docs/research/dissent")
PIN = "933103210146d9a15f6e3dca55437ce553b27ca9538d3bc971610702f9cb07d5"
TASK = "summarize"


def sources():
    src = DOC / "sources.csv"
    if hashlib.sha256(src.read_bytes()).hexdigest() != PIN:
        raise ValueError("Summary sources changed")
    rows = read(src)
    if rows[1:] != [r for r in earlier() if r["part"] == "scores"]:
        raise ValueError("Judges differ")
    return rows


def archive():
    fetch(sources()[0])


def references(rows):
    seen = {
        first(item)
        for name in SIZES
        for item in pq.read_table(
            CACHE / (name + ".parquet"), columns=["prompt"]
        ).to_pylist()
    }
    checked(path().read_bytes())
    seen.update(
        digest(norm(x))
        for x in pq.read_table(path(), columns=["prompt"])["prompt"].to_pylist()
    )
    data = pq.read_table(location(rows[0])).to_pylist()
    if len(data) != 9000 or len({r["id"] for r in data}) != 9000:
        raise ValueError("Unexpected source")
    unique = {}
    for r in sorted(data, key=lambda v: v["id"]):
        h = first(r)
        a, b = [norm(r[s]) for s in ("chosen", "rejected")]
        if h in seen or len(r["prompt"]) != 1 or a == b or not a or not b:
            raise ValueError("Summary comparison invalid or overlaps earlier tasks")
        pair = digest(h + "".join(sorted((digest(a), digest(b)))))
        if pair not in unique:
            unique[pair] = {
                "id": r["id"],
                "first_sha256": h,
                "pair_sha256": pair,
                "turns": (norm(r["prompt"][0]["content"]),),
                "chosen": a,
                "rejected": b,
                "answer": int(digest(r["chosen"]) < digest(r["rejected"])),
                "pilot": pilot(h),
            }
    if len(unique) != 8351 or len({v["first_sha256"] for v in unique.values()}) != 4133:
        raise ValueError("Unexpected deduplication")
    return {v["id"]: v for v in unique.values()}


def build(out):
    rows = sources()
    for r in rows:
        verify(location(r), r)
    data = references(rows)
    roster, accepted = [], {}
    for r in rows[1:]:
        with location(r).open() as f:
            raw = json.load(f)
        info, votes = select(data, r["name"], raw, TASK)
        del raw
        roster.append(info)
        if votes is not None:
            accepted[r["name"]] = votes
    out.mkdir(parents=True)
    write(out / "roster.csv", roster)
    keys = [i for i in data if all(i in v for v in accepted.values())]
    stats = {
        "input": 9000,
        "distinct": len(data),
        "common": len(keys),
        "judges": len(accepted),
        "namespaces": len({r.split("/")[0] for r in accepted}),
    }
    if stats["judges"] < 8 or stats["namespaces"] < 4:
        raise ValueError("Roster too small")
    for subset in ("pilot", "evaluation"):
        ids = [i for i in keys if data[i]["pilot"] == (subset == "pilot")]
        if subset == "pilot":
            tied = {i for i in ids if any(v[i] == "T" for v in accepted.values())}
            stats["tied_pilot"] = len(tied)
            ids = [i for i in ids if i not in tied]
        stats[subset] = len(ids)
        stats[subset + "_groups"] = len({data[i]["first_sha256"] for i in ids})
        if not ids:
            raise ValueError("Empty split")
        write(
            out / f"{subset}_index.csv",
            (
                {k: data[i][k] for k in ("id", "first_sha256", "pair_sha256")}
                for i in ids
            ),
        )
        write(
            out / f"{subset}_votes.csv",
            (
                {"model": m, "votes": "".join(v[i] for i in ids)}
                for m, v in sorted(accepted.items())
            ),
        )
        write(
            out / f"{subset}_labels.csv",
            ({"id": i, "reference": data[i]["answer"]} for i in ids),
        )
    print(stats)
    write(out / "coverage.csv", [stats])
    if stats["pilot"] < 1500 or stats["evaluation"] < 3000:
        raise ValueError("Summary coverage gate failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["fetch", "build"])
    cli.add_argument("--out", type=Path)
    opt = cli.parse_args()
    if opt.action == "fetch":
        archive()
    elif opt.out:
        build(opt.out)
    else:
        cli.error("build requires --out")
