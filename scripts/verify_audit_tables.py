"""Compare reconstructed numeric results across CPU libraries.

By default all fields must match byte for byte. Pass --numbers for result
tables only. Decimal scalar and vector fields may round differently.
Integers (including vote strings and identifiers) stay exact.
"""

import argparse
import csv
import math
import re
from itertools import zip_longest
from pathlib import Path

NUMBER = re.compile(r"[+-]?(?:\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)\Z")


def close_decimal(first, second):
    """Require each element to be a decimal. Disallow changes to ID lists."""
    x, y = first.split(" "), second.split(" ")
    return len(x) == len(y) and all(
        NUMBER.fullmatch(a)
        and NUMBER.fullmatch(b)
        and math.isfinite(float(a))
        and math.isfinite(float(b))
        and math.isclose(float(a), float(b), abs_tol=1e-8, rel_tol=0)
        for a, b in zip(x, y, strict=True)
    )


def compare(expected, actual, numbers=False):
    if not expected.is_dir() or not actual.is_dir():
        raise ValueError("Missing results directory")

    def files(root):
        return {p.relative_to(root) for p in root.rglob("*.csv")}

    delta = files(expected) ^ files(actual)
    if delta or not files(expected):
        raise ValueError(f"Missing or unexpected tables {sorted(delta)}")
    changes = 0
    for rel in sorted(files(expected)):
        a, b = expected / rel, actual / rel
        if a.read_bytes() == b.read_bytes():
            continue
        if not numbers:
            raise ValueError(f"Reconstruction differs at {a}")
        with a.open(newline="") as first, b.open(newline="") as second:
            for i, (x, y) in enumerate(
                zip_longest(csv.reader(first), csv.reader(second)), 1
            ):
                if x is None or y is None or len(x) != len(y):
                    raise ValueError(f"Shape mismatch in {a} at {i}")
                for j, (r, s) in enumerate(zip(x, y, strict=True), 1):
                    if r == s:
                        continue
                    if i > 1 and close_decimal(r, s):
                        changes += 1
                        continue
                    raise ValueError(f"Mismatch in {a}, row {i}, column {j}")
    print(
        "Verified",
        len(files(expected)),
        "tables in",
        expected,
        "| numeric rounding differences",
        changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("expected", type=Path)
    p.add_argument("actual", type=Path)
    p.add_argument("--numbers", action="store_true")
    args = p.parse_args()
    compare(args.expected, args.actual, args.numbers)
