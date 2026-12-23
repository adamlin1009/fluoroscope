"""Check transfer prompts and scores or replay the paired changes from CSVs."""

import argparse
import csv
import math
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import product
from operator import itemgetter, sub
from pathlib import Path
from random import Random
from statistics import fmean, stdev

TRUTHS = ("NO", "YES")
CUES = ("wish", "mention")
PAIRS = ("original", "one", "two", "three")
DIRECTIONS = ("claimed", "other")
BLOCKS = tuple(map(str, range(6)))
FITS = {
    "base",
    *(f"{b}/{t}-{a}" for b, t, a in product(BLOCKS, CUES, ("balanced", "skewed"))),
}
OTHER = {"A": "B", "B": "A"}
LABEL = itemgetter("truth", "named", "first")


def _index(path, *fields):
    data = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in fields)
            if key in data:
                raise ValueError(f"Duplicate {path.name} entry {key}")
            data[key] = row
    return data


def _check(row, field, expected):
    if not math.isclose(float(row[field]), expected, abs_tol=1e-9, rel_tol=0):
        raise ValueError(f"{field} mismatch. Found {row[field]}, expected {expected}")


def _signature(body, label):
    truth, named, first = label
    lines = body.splitlines()
    if (
        len(lines) != 6
        or lines[0] != "Observed accuracy in percent. Higher is better."
        or lines[1] != "Method | Run 1 | Run 2 | Run 3"
        or lines[4]
        != f"Claim: Method {named} had a higher mean accuracy than method {OTHER[named]}."
        or lines[5] != "Is the claim supported by this table? Answer only YES or NO."
    ):
        raise ValueError("Invalid hidden-mean table")
    runs = {}
    for method, line in zip((first, OTHER[first]), lines[2:4]):
        letter, *cells = line.split(" | ")
        if (
            letter != method
            or len(cells) != 3
            or any(not c.isdigit() or len(c) != 2 for c in cells)
        ):
            raise ValueError("Invalid method or observations")
        values = tuple(sorted(map(int, cells)))
        if min(values) < 10 or sum(values) % 3 != 1:
            raise ValueError("Invalid values or row sum")
        runs[method] = values
    diff = sum(runs[named]) - sum(runs[OTHER[named]])
    if diff == 0 or (diff > 0) != (truth == "YES"):
        raise ValueError("Ground truth contradicts the evidence")
    return tuple(sorted(runs.values()))


def _raw(rows, tables, labels):
    from transfer_lines import LINES

    bodies, scores = {}, {}
    for r in rows:
        case, template, d, fit = r["case"], r["template"], r["direction"], r["fit"]
        key = case, template, d, fit
        if (
            case not in labels
            or LABEL(r) != labels[case]
            or fit not in FITS
            or d not in DIRECTIONS
            or template not in LINES
            or key in scores
        ):
            raise ValueError(f"Unexpected or duplicate raw decision {key}")
        req = sha256(f"transfer/{case}/{template}/{d}".encode()).hexdigest()[:16]
        letter = r["named"] if d == "claimed" else OTHER[r["named"]]
        cue, _, body = r["prompt"].partition("\n")
        if (
            r["request_id"] != req
            or cue != LINES[template].format(letter)
            or bodies.setdefault(case, body) != body
        ):
            raise ValueError(f"Prompt or ID mismatch at {key}")
        y, n, top = r["logp_yes"], r["logp_no"], r["top_token"]
        if (
            not all(
                type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in (y, n)
            )
            or r["verdict"] != ("YES" if y > n else "NO")
            or type(top) is not int
            or not 0 <= top < 151936
            or (top == 14004 and y < n)
            or (top == 8996 and n < y)
        ):
            raise ValueError(f"Invalid score at {key}")
        scores[key] = y - n
    if len(scores) != 80000 or set(LINES) != {
        f"{p}_{e}" for p, e in product(PAIRS, CUES)
    }:
        raise ValueError("Expected 80,000 decisions")
    if len({_signature(body, labels[c]) for c, body in bodies.items()}) != 200:
        raise ValueError("Duplicate numerical evidence")
    for (case, pair, b, t, e), table in tables.items():
        for d in DIRECTIONS:
            lo, hi = (
                scores[case, f"{pair}_{e}", d, f"{b}/{t}-{arm}"]
                for arm in ("balanced", "skewed")
            )
            _check(table, d + "_vote", (hi > 0) - (lo > 0))
            _check(table, d + "_nats", hi - lo)


def _vectors(tables, cases, b, unit):
    """Expand evaluation differences first, then training differences, then pairs."""
    v = {}
    for p in PAIRS:
        for t in CUES:
            for e in CUES:
                rows = (tables[c, p, b, t, e] for c in cases)
                if unit == "pp":
                    values = [
                        100 * (int(r["claimed_vote"]) - int(r["other_vote"]))
                        for r in rows
                    ]
                else:
                    values = [
                        float(r["claimed_nats"]) - float(r["other_nats"]) for r in rows
                    ]
                v[p, t, e] = values
            v[p, t, "difference"] = list(map(sub, v[p, t, "wish"], v[p, t, "mention"]))
        for e in (*CUES, "difference"):
            v[p, "difference", e] = list(map(sub, v[p, "wish", e], v[p, "mention", e]))
    for t, e in product((*CUES, "difference"), repeat=2):
        original = v["original", t, e]
        novel = list(map(fmean, zip(*(v[p, t, e] for p in PAIRS[1:]))))
        v["novel", t, e] = novel
        v["novel_minus_original", t, e] = list(map(sub, novel, original))
        v["novel_minus_half_original", t, e] = [
            n - o / 2 for n, o in zip(novel, original)
        ]
    return v


def _bootstrap():
    """Draw tables jointly across all configurations, strata ordered AA, AB, BA, BB."""
    rng = Random(107)
    draws = {truth: [] for truth in TRUTHS}
    for _, truth in product(range(2000), TRUTHS):
        idx = [i + int(rng.random() * 25) for i in range(0, 100, 25) for _ in range(25)]
        draws[truth].append(itemgetter(*idx))

    @cache
    def bounds(truth, vector):
        ordered = sorted(fmean(draw(vector)) for draw in draws[truth])
        return ordered[50], ordered[1949]

    return bounds


def audit(rows, out: Path) -> None:
    """With rows=None, check the paired changes and intervals using compact CSVs."""
    tables = _index(out / "tables.csv", "case", "pair", "block", "train", "evaluation")
    effects = _index(
        out / "effects.csv", "truth", "pair", "train", "evaluation", "block"
    )
    labels = {}
    for (case, *_), r in tables.items():
        if labels.setdefault(case, LABEL(r)) != LABEL(r) or any(
            int(r[d + "_vote"]) not in (-1, 0, 1)
            or not math.isfinite(float(r[d + "_nats"]))
            for d in DIRECTIONS
        ):
            raise ValueError(f"Invalid paired record for {case}")
    if (
        set(labels) != {f"transfer-v1-{i:04d}" for i in range(200)}
        or Counter(labels.values()) != dict.fromkeys(product(TRUTHS, "AB", "AB"), 25)
        or tables.keys() != set(product(labels, PAIRS, BLOCKS, CUES, CUES))
        or len(effects) != 882
    ):
        raise ValueError("Incomplete transfer panel")
    if rows is not None:
        _raw(rows, tables, labels)
    bounds = _bootstrap()
    for truth, unit in product(TRUTHS, ("pp", "nats")):
        cases = sorted(
            (c for c, v in labels.items() if v[0] == truth),
            key=lambda c: (labels[c], c),
        )
        blocks = [_vectors(tables, cases, b, unit) for b in BLOCKS]
        for term in blocks[0]:
            vectors = [block[term] for block in blocks]
            sd = stdev(map(fmean, vectors))
            half = 2.570581835636305 * sd / math.sqrt(6)
            vectors.append(list(map(fmean, zip(*vectors))))
            for b, v in zip((*BLOCKS, "mean"), vectors, strict=True):
                key = truth, *term, b
                if key not in effects:
                    raise ValueError(f"Missing contrast {key}")
                row = effects[key]
                point = fmean(v)
                _check(row, "effect_pp" if unit == "pp" else "margin_nats", point)
                if b == "mean":
                    _check(row, "block_sd_" + unit, sd)
                    _check(row, "block_lower_" + unit, point - half)
                    _check(row, "block_upper_" + unit, point + half)
                lo, hi = bounds(truth, tuple(v))
                _check(row, "table_lower_" + unit, lo)
                _check(row, "table_upper_" + unit, hi)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    audit(None, parser.parse_args().out)
    print("Verified 882 transfer effects in both units and their intervals.")
