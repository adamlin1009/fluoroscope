"""Read raw summary scores without relying on encoded direction or lookup of answers."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from committee_source import write
from dissent_resample import data
from dissent_source import TASK, sources
from hh_source import location, verify
from replay_vote_audit import agree


def text(x):
    return " ".join(x.split())


def unbox(t):
    if isinstance(t, list):
        (t,) = t
    return float(t)


def matches(refs):
    groups = defaultdict(list)
    for r in refs:
        h = text(r["prompt"][0]["content"])
        a, b = text(r["chosen"]), text(r["rejected"])
        groups[h, *sorted((a, b))].append((r["id"], a < b))
    return {
        str(min(items)[0]): (len(items), int(len({v for _, v in items}) > 1))
        for items in groups.values()
    }


def check(out):
    inputs = sources()
    for src in inputs:
        verify(location(src), src)
    refs = pq.read_table(location(inputs[0])).to_pylist()
    status = matches(refs)
    lookup = {r["id"]: r for r in refs}
    d = data(TASK)
    raw = {k: np.zeros((len(d[k]), len(d["names"]))) for k in ("idx", "pidx")}
    by_name = {r["name"]: r for r in inputs[1:]}
    rows = []
    for j, name in enumerate(d["names"]):
        with location(by_name[name]).open() as f:
            rec = json.load(f)
        pos = {
            i: k
            for k, (i, tag) in enumerate(zip(rec["id"], rec["subset"], strict=True))
            if tag == TASK
        }
        if len(pos) != len(refs):
            raise ValueError("Unexpected summary identifiers")
        for group, scores in raw.items():
            for i, r in enumerate(d[group]):
                key = int(r["id"])
                ref = lookup[key]
                k = pos[key]
                values = []
                for side in ("chosen", "rejected"):
                    rendered = text(rec["text_" + side][k])
                    if (
                        text(ref["prompt"][0]["content"]) not in rendered
                        or text(ref[side]) not in rendered
                    ):
                        raise ValueError("Raw summary mismatch")
                    values.append(unbox(rec["scores_" + side][k]))
                a, b = values
                if not np.isfinite(values).all():
                    raise ValueError("Invalid scalar")
                scores[i, j] = 0.5 if a == b else float(a > b)
        del rec
        rows.append(
            {
                "judge": name,
                "raw_scores_checked": len(d["idx"]) + len(d["pidx"]),
                "evaluation_ties": int((raw["idx"][:, j] == 0.5).sum()),
                "pilot_correct": int(raw["pidx"][:, j].sum()),
                "evaluation_correct": raw["idx"][:, j].sum(),
            }
        )
    v = raw["idx"]
    x = raw["pidx"]
    agree(x, 1 - np.abs(d["x"] - d["y"][:, None]))
    agree(v, 1 - np.abs(d["v"] - d["z"][:, None]))
    for j, ids in enumerate(d["seats"]):
        pilot = x[:, ids]
        sample = v[:, ids]
        a, b, c = sample.T
        # Exactly two correct plus unanimous correct.
        maj = a * b * (1 - c) + b * c * (1 - a) + a * c * (1 - b) + a * b * c
        agree(100 * (sample - maj[:, None]), d["gain"][:, j, :])
        agree(pilot != (pilot.sum(axis=1, keepdims=True) >= 2), d["m"][:, j, :])
    out.mkdir(parents=True)
    write(out / "direct.csv", rows)
    written = set()
    codes = []
    for stage, key in (("pilot", "pidx"), ("evaluation", "idx")):
        for rec in d[key]:
            item = rec["id"]
            count, conflict = status[item]
            codes.append(
                {"id": item, "split": stage, "references": count, "conflict": conflict}
            )
            written.add(item)
    for item in sorted(set(status) - written, key=int):
        count, conflict = status[item]
        codes.append(
            {
                "id": item,
                "split": "tied_pilot",
                "references": count,
                "conflict": conflict,
            }
        )
    if (
        len(codes) != 8351
        or sum(r["references"] for r in codes) != 9000
        or len(codes) - len(written) != 41
    ):
        raise ValueError("Comparison grouping changed")
    write(out / "repeats.csv", codes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    check(p.parse_args().folder)
