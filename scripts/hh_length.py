"""Character-count check for the human preference targets. No answer text exported."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from committee_source import read, write
from hh_compare import data
from hh_evaluate import verify
from hh_source import DOC, SIZES, location, manifest, norm
from hh_source import verify as checked


def extract(out):
    rows = []
    for row in manifest():
        if row["part"] != "reference":
            continue
        t = row["name"]
        src = location(row)
        checked(src, row)
        raw = pq.read_table(src).to_pylist()
        sizes = {
            r["id"]: len(norm(r["chosen"])) - len(norm(r["rejected"])) for r in raw
        }
        indices = read(DOC / "votes" / t / "evaluation_index.csv")
        parts = [sizes[int(r["id"])] for r in indices]
        rows.append(
            {
                "task": t,
                "chosen_length": "".join(
                    "L" if v > 0 else "S" if v < 0 else "T" for v in parts
                ),
            }
        )
    write(out, rows)


def summarize(task, signs):
    d = data(task)
    sign = np.array(list(signs))
    if len(sign) != len(d["truth"]) or set(signs) - set("LST"):
        raise ValueError("Length codes differ")
    x = d["x"]
    hit = 100 * (1 - abs(x - d["truth"][:, None]))
    # A fair tie and a probabilistic model choice are independent.
    long = 100 * np.where(sign == "T", 0.5, sign == "L")
    policies = {
        "prefer_longer": long,
        "prefer_shorter": 100 - long,
        "vote": d["majority"],
        "select": d["base"],
        "random": d["random"],
    }
    policies.update({name: hit[:, i] for i, name in enumerate(d["names"])})
    for name, acc in policies.items():
        a = acc[sign == "L"]
        b = acc[sign == "S"]
        c = acc[sign == "T"]
        yield {
            "task": task,
            "rule": name,
            "items": len(acc),
            "longer": len(a),
            "shorter": len(b),
            "tied": len(c),
            "accuracy_pct": acc.mean(),
            "if_longer_pct": a.mean(),
            "if_shorter_pct": b.mean(),
            "if_equal_pct": c.mean() if len(c) else "",
            "balanced_pct": (a.mean() + b.mean()) / 2,
        }


def replay(source, out):
    verify(DOC)
    signals = {r["task"]: r["chosen_length"] for r in read(source)}
    write(out, (r for name in SIZES for r in summarize(name, signals[name])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("codes", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--extract", action="store_true")
    args = p.parse_args()
    if args.extract:
        extract(args.codes)
    replay(args.codes, args.out)
