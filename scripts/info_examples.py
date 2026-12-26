"""Give the two constructed references exact answers at every label budget."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

PATTERNS = [(i,) for i in range(5)] + list(combinations(range(5), 2))


def errors(mode):
    if mode not in ("one", "three"):
        raise ValueError("Unknown reference")
    result = []
    for minority in PATTERNS:
        wanted = (
            0 in minority
            if mode == "one"
            else len({0, 1, 2}.intersection(minority)) >= 2
        )
        result.append(tuple(int((k in minority) != wanted) for k in range(5)))
    return result


def selection(rows):
    """Count all 2**30 audit subsets by budget and relative training errors.

    The last judge sets the zero point. Encode the first four differences in
    base 61 shifted by 30. Adding a row cannot carry into the next digit.
    Every subset is counted once. The five ways to tie divide 60 exactly.
    """
    powers = [61**i for i in range(4)]
    top = 61**4
    states = Counter({30 * sum(powers): 1})
    for row in rows:
        step = top + sum(w * (v - row[4]) for w, v in zip(powers, row[:4], strict=True))
        for _ in range(2):
            states.update({key + step: n for key, n in states.items()})
    hits = [15 - sum(r) for r in zip(*rows, strict=True)]
    cases = [0] * 31
    correct = [0] * 31
    for key, n in states.items():
        b, digits = divmod(key, top)
        losses = [(digits // w) % 61 - 30 for w in powers] + [0]
        best = min(losses)
        winners = [hits[j] for j, x in enumerate(losses) if x == best]
        cases[b] += n
        correct[b] += n * sum(winners) * (60 // len(winners))
    if cases != [comb(30, i) for i in range(31)]:
        raise ArithmeticError("Audit weights changed")
    return [Fraction(a, 60 * 15 * n) for a, n in zip(correct, cases, strict=True)]


def curves(mode):
    rows = errors(mode)
    table = []
    for b, single in enumerate(selection(rows)):
        n = comb(30, b)
        missing = Fraction(comb(28, b), n)
        absent = Fraction(comb(26, b), n)
        if mode == "one":
            vote = 1 - (missing + 4 * absent) / 15
            local = 1 - missing / 3
        else:
            vote = local = 1 - missing / 5
        table.append((n, vote, local, single))
    if (
        table[0][1] != Fraction(2 if mode == "one" else 4, 3 if mode == "one" else 5)
        or table[-1][1] != 1
    ):
        raise ArithmeticError("Incorrect endpoint")
    return table


def render(out):
    def ratio(r):
        return [r.numerator, r.denominator]

    payload = {
        k: [[n, ratio(v), ratio(l), ratio(s)] for n, v, l, s in curves(k)]
        for k in ("one", "three")
    }
    html = Path(__file__).with_name("info_examples.html").read_text()
    if html.count("__CURVES__") != 1:
        raise ValueError("Missing example data placeholder")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        f.write(html.replace("__CURVES__", json.dumps(payload, separators=(",", ":"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    render(parser.parse_args().html)
