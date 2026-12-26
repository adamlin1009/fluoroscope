"""Embed only the precomputed aggregate comparisons in an offline audit viewer."""

import argparse
import csv
import json
import math
from pathlib import Path

SOURCES = ("rb2", "shp")
BUDGETS = ("25", "50", "100", "all")
METHODS = ("weighted", "delegate", "cheap")
GROUPS = ("single_strict", "tied", "panel_strict")
FIELDS = (
    "teams",
    "labels",
    "multiple",
    "majority",
    "single",
    "ridge",
    "best_erm",
    *METHODS,
    *(k + "_calls" for k in METHODS),
)


def table(path, keys):
    out = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            k = tuple(row[name] for name in keys)
            if k in out:
                raise ValueError("Ambiguous aggregate")
            out[k] = row
    return out


def floats(row, cols):
    values = {k: float(row[k]) for k in cols}
    if not all(map(math.isfinite, values.values())):
        raise ValueError("Expected a finite displayed value")
    return values


def prepare(root):
    keys = ("source", "budget", "group")
    groups = table(root / "results/breakdown.csv", keys)
    all_rows = table(root / "results/summary.csv", keys)
    result = {}
    for s in SOURCES:
        joint = table(
            root / f"sensitivity/{s}/joint.csv", ("budget", "group", "metric")
        )
        result[s] = {}
        for budget in BUDGETS:
            a = floats(all_rows[s, budget, "all"], FIELDS)
            a["parts"] = [
                floats(
                    groups[s, budget, g],
                    [
                        "fraction",
                        *(
                            k + tail
                            for tail in ("_vs_single", "_extra_calls")
                            for k in METHODS
                        ),
                    ],
                )
                for g in GROUPS
            ]
            a["intervals"] = {}

            def equal(x, y):
                if not math.isclose(x, y, abs_tol=1e-9, rel_tol=0):
                    raise ArithmeticError("Components do not agree")

            equal(sum(row["fraction"] for row in a["parts"]), 1)
            for k in METHODS:
                for tail, delta in [
                    ("_vs_single", a[k] - a["single"]),
                    ("_extra_calls", a[k + "_calls"] - 1),
                ]:
                    equal(sum(row[k + tail] for row in a["parts"]), delta)
                    if budget in ("25", "all"):
                        row = joint[budget, "all", k + tail]
                        if row["source"] != s or int(row["valid"]) != 500:
                            raise ValueError("Missing resamples")
                        equal(float(row["point"]), delta)
                        q = floats(row, ("low", "high"))
                        if q["low"] > q["high"]:
                            raise ValueError("Unordered interval")
                        a["intervals"][k + tail] = [q["low"], q["high"]]
            result[s][budget] = a
    return result


def html(root):
    template = Path(__file__).with_name("tie_viewer.html").read_text()
    if template.count("__TIE_DATA__") != 1:
        raise ValueError("Bad template")
    return template.replace(
        "__TIE_DATA__",
        json.dumps(prepare(root), allow_nan=False, separators=(",", ":")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    opt = p.parse_args()
    doc = html(opt.root)
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    with opt.out.open("x") as stream:
        stream.write(doc)
    print("Wrote", opt.out)
