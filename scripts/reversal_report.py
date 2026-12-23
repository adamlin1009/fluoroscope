"""Report every direct check and absolute level for the two-name reversal."""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
from math import fsum, isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_reversal import FITS, FRAMES, ORDERS, TRUTH, _index

KEY = ("fit", "frame", "lead", "relation", "query")
CELL = ("fit", "truth", "frame", "order", "position")
POSITIONS = ("higher", "lower")


def direct(rows):
    seen = set()
    for item in rows:
        key = tuple(item[k] for k in KEY)
        _, _, lead, relation, query = key
        if key in seen:
            raise ValueError("Duplicate direct question")
        seen.add(key)
        expected = "YES" if (query == lead) == (relation == "above") else "NO"
        y, n = (float(item[k]) for k in ("logp_yes", "logp_no"))
        verdict = "YES" if y > n else "NO"
        correct = int(verdict == expected)
        if (
            not all(isfinite(x) and x <= 0 for x in (y, n))
            or item["truth"] != expected
            or item["verdict"] != verdict
            or int(item.get("correct", correct)) != correct
        ):
            raise ValueError("Direct answer or label changed")
        yield {
            **dict(zip(KEY, key, strict=True)),
            "truth": expected,
            "verdict": verdict,
            "logp_yes": y,
            "logp_no": n,
            "correct": correct,
        }
    if seen != set(product(FITS, FRAMES, "AB", ("above", "below"), "AB")):
        raise ValueError("Missing direct question")


def counts(rows):
    groups = defaultdict(list)
    for row in rows:
        lead = row["named"] == row["lead"]
        order = "claimed_first" if lead else "other_first"
        position = "higher" if lead == (row["relation"] == "above") else "lower"
        groups[row["fit"], row["truth"], row["frame"], order, position].append(row)
    for key in sorted(groups):
        group = groups[key]
        m = [r["logp_yes"] - r["logp_no"] for r in group]
        yield {
            **dict(zip(CELL, key, strict=True)),
            "n": len(m),
            "yes": sum(x > 0 for x in m),
            "ties": m.count(0),
            "off_choice": sum(r["top_token"] not in (8996, 14004) for r in group),
            "sum_nats": fsum(m),
        }


def check(out):
    with (out / "comprehension.csv").open(newline="") as f:
        errors = Counter(
            r["frame"] for r in direct(csv.DictReader(f)) if not r["correct"]
        )
    cells = _index(out / "counts.csv", *CELL)
    if set(cells) != set(product(FITS, TRUTH, FRAMES, ORDERS, POSITIONS)):
        raise ValueError("Incomplete count coverage")
    for row in cells.values():
        if (
            int(row["n"]) != 100
            or not 0 <= int(row["yes"]) <= 100 - int(row["ties"]) <= 100
            or not 0 <= int(row["off_choice"]) <= 100
            or not isfinite(float(row["sum_nats"]))
        ):
            raise ValueError("Invalid count")
    groups = defaultdict(list)
    with (out / "tables.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            groups[
                row["block"] + "/" + row["train"],
                row["truth"],
                row["frame"],
                row["order"],
            ].append(row)
    if len(groups) != 96:
        raise ValueError("Incomplete paired changes")
    for (fit, truth, frame, order), group in groups.items():
        for position in POSITIONS:
            low, high = [
                cells[fit + "-" + arm, truth, frame, order, position]
                for arm in ("balanced", "skewed")
            ]
            for k, column in (("vote", "yes"), ("nats", "sum_nats")):
                delta = fsum(float(r[position + "_" + k]) for r in group)
                if len(group) != 100 or not isclose(
                    delta,
                    float(high[column]) - float(low[column]),
                    abs_tol=1e-9,
                    rel_tol=0,
                ):
                    raise ValueError("Absolute levels disagree with paired changes")
    print(
        "Checked 400 cells. Direct errors per 200 questions:",
        {f: errors[f] for f in FRAMES},
    )


def report(data, checks, info, parent, out: Path):
    import wording
    from audit_reversal import audit
    from plot_reversal import plot
    from reversal_analysis import analyze
    from wording_report import _csv, performance

    if out.exists():
        raise FileExistsError(out)
    _, plan, _, _ = wording.checked(wording.io.ROOT / "reversal-v1", info["plan"])
    for name in ("reversal_analysis", "audit_reversal", "crossover_analysis"):
        src = "scripts/" + name + ".py"
        if wording.io.sha(Path(src)) != plan["sources"][src]:
            raise ValueError("Source changed since preparation")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        analyze(data, stage)
        audit(data, stage)
        _csv(stage / "counts.csv", list(counts(data)))
        _csv(stage / "comprehension.csv", list(direct(checks)))
        _csv(stage / "performance.csv", list(performance(info["fits"])))
        check(stage)
        plot(stage / "effects.csv", stage)
        stage.rename(out)
    print("Verified 378 effects and both sets of intervals.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    check(cli.parse_args().out)
