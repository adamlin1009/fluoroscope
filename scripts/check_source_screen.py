"""Check the source screen against the training file. No model calls or web access."""

import argparse
import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from arxiv_table_inventory import inventory
from source_audit import SAMPLE, decision, panel, remaining_interval

FOLDER = Path(__file__).resolve().parents[1] / "docs/research/sources"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_cells(example, rows):
    """Reconcile a published numerical witness with the extracted table."""
    a, b = (int(example[k]) for k in ("row_a", "row_b"))
    cols = [int(example[k]) for k in ("outer_1", "target", "outer_2")]
    if (
        a == b
        or min(a, b) < 1
        or max(a, b) >= len(rows)
        or len(set(cols)) != 3
        or min(cols) < 1
        or max(cols) >= len(rows[0])
        or example["better"] not in {"higher", "lower"}
        or not example["published_table"]
    ):
        raise ValueError("Invalid location or direction")
    values = [rows[r][c] for r in [a, b] for c in cols]
    if values != [example[k] for k in ("a1", "a2", "a3", "b1", "b2", "b3")]:
        raise ValueError("Printed cell mismatch")
    x, y, z = [Decimal(values[i]) - Decimal(values[i + 3]) for i in range(3)]
    if x * z >= 0 or y == 0:
        raise ValueError("Require opposing outer winners and a non-tied target")


def check_screen(sample, candidates, judgments, examples):
    papers = {}
    if len(judgments) != SAMPLE:
        raise ValueError("Incorrect sample size")
    for i, (row, (paper, keys)) in enumerate(
        zip(judgments, sample.items(), strict=True), 1
    ):
        if (
            row["index"] != str(i)
            or row["arxiv_id"] != "arXiv:" + paper
            or row["candidates"].split() != [k.rsplit("_", 1)[1] for k in keys]
            or row["status"] not in {"candidate", "unresolved", "exclude"}
            or "/" + paper not in row["source"]
            or not row["reason"].strip()
        ):
            raise ValueError(f"Missing or mismatched decision at index {i}")
        if row["status"] != "exclude":
            papers[row["arxiv_id"]] = keys
    for example in examples:
        table = example["table_id"]
        if table not in papers.pop(example["arxiv_id"], []):
            raise ValueError("Unmatched or duplicate comparison")
        check_cells(example, candidates[table])
    if papers:
        raise ValueError("Missing comparison")
    counts = Counter(x["status"] for x in judgments)
    lo = counts["candidate"]
    hi = lo + counts["unresolved"]
    return {
        "papers": len(sample),
        "tables": sum(map(len, sample.values())),
        "screen": dict(counts),
        "sensitivity": {
            k: {
                "remaining_95pct": remaining_interval(k),
                "planning_example": decision(k),
            }
            for k in range(lo, hi + 1)
        },
    }


def verify(path):
    candidates = {}
    inventory(path, candidates)
    return check_screen(
        panel(candidates),
        candidates,
        read_csv(FOLDER / "screen.csv"),
        read_csv(FOLDER / "comparisons.csv"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    print(json.dumps(verify(parser.parse_args().train), indent=2))
