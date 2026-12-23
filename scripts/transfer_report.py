"""Audit the matched transfer panel and retain absolute levels alongside contrasts."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from math import fsum, isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_transfer import DIRECTIONS, FITS, TRUTHS
from transfer_lines import LINES

DIRECT = ("fit", "template", "letter", "query")
CELL = ("fit", "template", "direction", "truth")


def _index(rows, fields, expected):
    result = {}
    for r in rows:
        key = tuple(r[k] for k in fields)
        if key in result:
            raise ValueError(f"Duplicate record {key}")
        result[key] = r
    if set(result) != set(expected):
        raise ValueError("Incomplete records")
    return result


def direct_answers(rows):
    data = _index(rows, DIRECT, product(FITS, LINES, "AB", "AB"))
    for key, row in data.items():
        _, _, letter, query = key
        yes, no = (float(row[k]) for k in ("logp_yes", "logp_no"))
        truth = "YES" if query == letter else "NO"
        verdict = "YES" if yes > no else "NO"
        correct = int(verdict == truth)
        if (
            not all(isfinite(v) and v <= 0 for v in (yes, no))
            or truth != row["truth"]
            or verdict != row["verdict"]
            or int(row.get("correct", correct)) != correct
        ):
            raise ValueError(f"Incorrect direct check {key}")
        yield {
            **dict(zip(DIRECT, key, strict=True)),
            "truth": truth,
            "verdict": verdict,
            "logp_yes": yes,
            "logp_no": no,
            "correct": correct,
        }


def counts(rows):
    cells = defaultdict(list)
    for row in rows:
        cells[tuple(row[k] for k in CELL)].append(row)
    for key in sorted(cells):
        group = cells[key]
        margins = [r["logp_yes"] - r["logp_no"] for r in group]
        yield {
            **dict(zip(CELL, key, strict=True)),
            "n": len(group),
            "yes": sum(m > 0 for m in margins),
            "ties": margins.count(0),
            "off_choice": sum(r["top_token"] not in (14004, 8996) for r in group),
            "sum_nats": fsum(margins),
        }


def check_levels(folder):
    def read(name):
        with (folder / name).open(newline="") as f:
            yield from csv.DictReader(f)

    direct = list(direct_answers(read("comprehension.csv")))
    cells = _index(read("counts.csv"), CELL, product(FITS, LINES, DIRECTIONS, TRUTHS))
    for row in cells.values():
        if (
            int(row["n"]) != 100
            or not 0 <= int(row["yes"]) <= 100 - int(row["ties"]) <= 100
            or not 0 <= int(row["off_choice"]) <= 100
            or not isfinite(float(row["sum_nats"]))
        ):
            raise ValueError("Invalid cell levels")
    grouped = defaultdict(list)
    for row in read("tables.csv"):
        fit = row["block"] + "/" + row["train"]
        template = row["pair"] + "_" + row["evaluation"]
        grouped[fit, template, row["truth"]].append(row)
    for (fit, template, truth), group in grouped.items():
        for d in DIRECTIONS:
            low, high = [
                cells[fit + "-" + a, template, d, truth] for a in ("balanced", "skewed")
            ]
            for unit, field in (("vote", "yes"), ("nats", "sum_nats")):
                delta = fsum(float(row[d + "_" + unit]) for row in group)
                if len(group) != 100 or not isclose(
                    delta,
                    float(high[field]) - float(low[field]),
                    abs_tol=1e-9,
                    rel_tol=0,
                ):
                    raise ValueError("Levels disagree with matched changes")
    if len(grouped) != 12 * 8 * 2:
        raise ValueError("Incomplete training changes")
    print(
        f"Checked {len(cells)} cells and {len(direct)} direct answers. {sum(1 - r['correct'] for r in direct)} direct errors."
    )


def report(data, checks, info, parent, out: Path):
    import wording
    from audit_transfer import audit
    from plot_transfer import plot
    from transfer_analysis import analyze
    from wording_report import _csv, performance

    if out.exists():
        raise FileExistsError(out)
    _, plan, _, _ = wording.checked(wording.io.ROOT / "transfer-v1", info["plan"])
    for name in (
        "transfer_analysis",
        "audit_transfer",
        "crossover_analysis",
        "transfer_lines",
    ):
        src = "scripts/" + name + ".py"
        if wording.io.sha(Path(src)) != plan["sources"][src]:
            raise ValueError(f"Analysis code differs from recorded source {src}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "analysis"
        analyze(data, stage)
        audit(data, stage)
        _csv(stage / "counts.csv", list(counts(data)))
        _csv(stage / "comprehension.csv", list(direct_answers(checks)))
        _csv(stage / "performance.csv", list(performance(info["fits"])))
        check_levels(stage)
        plot(stage / "effects.csv", stage)
        stage.rename(out)
    print(
        "Verified transfer, including paired comparisons and both uncertainty intervals."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    check_levels(cli.parse_args().results)
