"""Recheck a manual, label-blind screen of a fixed sample of training tables.

Use --list first to print the required training filenames. See docs/research/forward.
The coordinates and exclusion decisions below are annotations, not a classifier.
"""

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from tabfact_inventory import candidates

DIGEST = "da1ac41ed8c961f80ddb920d04ca549e971812fdd7776f9c679365be79f1cb30"
# (one-based sample position, zero-based statement index) maps to one-based
# key column, value column, left data row, right data row, relation.
READINGS = {
    (3, 0): (1, 6, 1, 7, ">"),
    (4, 1): (1, 5, 2, 3, ">"),
    (4, 6): (1, 5, 2, 1, ">"),
    (7, 3): (5, 6, 5, 6, "<"),
    (15, 1): (2, 4, 8, 9, "<"),
    (15, 2): (2, 4, 3, 5, ">"),
    (21, 1): (2, 6, 2, 3, ">"),
    (21, 6): (2, 6, 2, 3, "<"),
    (22, 4): (2, 7, 17, 6, ">"),
}
# One sufficient exclusion per rejected statement, even when several apply.
REJECT = {
    "aggregate": {
        1: [6],
        2: [0, 5],
        5: [2],
        9: [0, 5],
        11: [3],
        13: [3, 4],
        16: [1, 3, 4, 6, 8, 9],
        19: [0, 1, 2],
        23: [0, 5],
    },
    "amount": {6: [4, 9], 9: [4, 9], 10: [3, 8], 12: [1], 18: [1, 2], 20: [2]},
    "format": {7: [4, 9], 14: [4], 20: [7]},
    "indirect": {8: [0, 2, 5, 7], 24: [1, 4, 6, 9]},
    "name": {7: [8], 15: [3], 17: [4, 9], 18: [6, 7]},
}


def sample(directory):
    by_id = defaultdict(dict)
    for key, index, text, label in candidates(directory):
        by_id[key][index] = (text, label)
    keys = sorted(
        by_id, key=lambda k: sha256(("forward-1/" + k).encode("ascii")).digest()
    )
    return {key: by_id[key] for key in keys[:24]}


def verify(rows, text, reading):
    """Validate coordinates against cells. The semantic mapping was done by hand."""
    key, col, a, b, op = reading
    if min(key, col, a, b) < 1 or a == b or op not in ("<", ">"):
        raise ValueError("Invalid reading")
    values = []
    names = [row[key - 1] for row in rows[1:]]
    for row in (a, b):
        name = rows[row][key - 1]
        if (
            not name
            or names.count(name) != 1
            or not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text)
        ):
            raise ValueError("Name missing or ambiguous")
        raw = rows[row][col - 1]
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", raw):
            raise ValueError("Expected simple number")
        values.append(Decimal(raw))
    x, y = values
    if x == y:
        raise ValueError("Tied measurements")
    return int(x > y if op == ">" else x < y)


def audit(directory, selected):
    files = [(directory / "tables" / key).read_bytes() for key in selected]
    if sha256(b"".join(files)).hexdigest() != DIGEST:
        raise ValueError("Unexpected table bytes or sample")
    excluded = {
        (t, i): reason
        for reason, groups in REJECT.items()
        for t, indices in groups.items()
        for i in indices
    }
    positions = {(t, i) for t, items in enumerate(selected.values(), 1) for i in items}
    if (
        set(excluded) & READINGS.keys()
        or positions != excluded.keys() | READINGS.keys()
        or len(excluded)
        != sum(len(ix) for group in REJECT.values() for ix in group.values())
    ):
        raise ValueError("Annotations must partition the sample")
    for t, (raw, items) in enumerate(zip(files, selected.values(), strict=True), 1):
        rows = list(
            csv.reader(raw.decode().splitlines(), delimiter="#", quoting=csv.QUOTE_NONE)
        )
        counts = Counter()
        pairs = defaultdict(set)
        for i, (text, label) in items.items():
            if (t, i) in excluded:
                counts[excluded[t, i]] += 1
                continue
            reading = READINGS[t, i]
            predicted = verify(rows, text, reading)
            if label != predicted:
                raise ValueError(f"Label disagreement at {t}, {i}")
            counts[label] += 1
            key, col, a, b, _ = reading
            pairs[key, col, min(a, b), max(a, b)].add(label)
        yield [
            t,
            len(items),
            *(counts[k] for k in REJECT),
            counts[0],
            counts[1],
            sum(len(labels) == 2 for labels in pairs.values()),
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    selected = sample(args.directory)
    if args.list:
        print(*selected, sep="\n")
    else:
        results = list(audit(args.directory, selected))
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(
            [
                "table_position",
                "screened",
                *REJECT,
                "verified_0",
                "verified_1",
                "paired_keys",
            ]
        )
        writer.writerows(results)
