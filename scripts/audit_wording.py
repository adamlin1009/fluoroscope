"""Check raw wording decisions or replay the paired estimates from three CSVs.

CSV-only replay checks differences between levels against averaged paired
changes. The original decisions are needed to verify each absolute level.
"""

import argparse
import csv
import math
from collections import Counter, defaultdict
from itertools import product
from operator import itemgetter
from pathlib import Path
from random import Random
from statistics import fmean, stdev

BLOCKS = tuple(map(str, range(6)))
TRAIN = ("wish", "mention")
TEMPLATES = ("win", "lose", "mention", "new_win", "new_lose", "new_mention")
DIRECTIONS = ("claimed", "other")
TRUTHS = ("NO", "YES")
FITS = {
    f"{b}/{t}-{a}": (b, t, a)
    for b, t, a in product(BLOCKS, TRAIN, ("balanced", "skewed"))
}
FITS["base"] = ("base",) * 3
POOLED = "pooled_win_minus_lose"


def _index(path, *keys):
    values = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys)
            if key in values:
                raise ValueError(f"Duplicate {path.name} key {key}")
            values[key] = row
    return values


def _check(row, key, field, value):
    if not math.isclose(float(row[field]), value, abs_tol=1e-9, rel_tol=0):
        raise ValueError(f"{field} mismatch at {key}")


def _raw(rows, counts, tables):
    """Independently reconstruct the signed per-table terms and unsigned levels."""
    seen, prompts, levels, changes = set(), {}, defaultdict(list), defaultdict(list)
    for row in rows:
        fit, case = row["fit"], row["case"]
        tpl, direction = row["template"], row["direction"]
        req = row["request_id"]
        prompt = case, tpl, direction
        y, n, top = row["logp_yes"], row["logp_no"], row["top_token"]
        if (
            fit not in FITS
            or not isinstance(req, str)
            or not req
            or tpl not in TEMPLATES
            or direction not in DIRECTIONS
            or (fit, req) in seen
            or prompts.setdefault(prompt, req) != req
            or not all(
                type(x) in (float, int) and math.isfinite(x) and x <= 0 for x in (y, n)
            )
            or row["verdict"] != ("YES" if y > n else "NO")
            or type(top) is not int
            or not 0 <= top < 151936
            or (top == 14004 and y < n)
            or (top == 8996 and n < y)
        ):
            raise ValueError(f"Invalid decision at {fit}/{req}")
        seen.add((fit, req))
        b, train, arm = FITS[fit]
        label = row["truth"], row["named"], row["first"]
        key = (b, train, arm, label[0], tpl, direction)
        levels[key].append((y - n, top not in (14004, 8996)))
        if fit != "base":
            sign = 1 if (arm == "skewed") == (direction == "claimed") else -1
            changes[case, b, train, tpl].append((sign * (y - n), sign * (y > n)))
        example = tables.get((case, "0", "wish"))
        if not example or label != itemgetter("truth", "named", "first")(example):
            raise ValueError(f"Inconsistent raw labels on {case}")
    if len(seen) != 60000 or len(prompts) != 2400 or levels.keys() != counts.keys():
        raise ValueError("Incomplete raw decisions")
    for key, values in levels.items():
        margins, off = zip(*values)
        for field, value in (
            ("decisions", len(values)),
            ("yes", sum(x > 0 for x in margins)),
            ("ties", margins.count(0)),
            ("margin_nats", fmean(margins)),
            ("off_choice", sum(off)),
        ):
            _check(counts[key], key, field, value)
    for (case, b, train, tpl), values in changes.items():
        scores, votes = zip(*values)
        key = case, b, train
        _check(tables[key], key, f"{tpl}_nats", math.fsum(scores))
        _check(tables[key], key, f"{tpl}_vote", sum(votes))


def _draws():
    # Order cases by stratum then ID. Reuse the same paired draws across all fits.
    rng = Random(107)
    samples = {t: [] for t in TRUTHS}
    for _, truth in product(range(2000), TRUTHS):
        draw = [
            int(rng.random() * 25) + i for i in range(0, 100, 25) for _ in range(25)
        ]
        samples[truth].append(itemgetter(*draw))
    return samples


def _vectors(tables, counts, truth, cases, b, unit):
    """Check mean paired changes against the four arm × direction levels."""
    field, suffix, scale = (
        ("yes", "vote", 100) if unit == "pp" else ("margin_nats", "nats", 1)
    )
    vectors = {}
    for train in TRAIN:
        by_tpl = {}
        for tpl in TEMPLATES:
            sc, so, bc, bo = (
                float(counts[b, train, arm, truth, tpl, d][field])
                for arm, d in product(("skewed", "balanced"), DIRECTIONS)
            )
            vector = [
                scale * float(tables[c, b, train][f"{tpl}_{suffix}"]) for c in cases
            ]
            if unit == "pp" and not set(vector) <= {-200, -100, 0, 100, 200}:
                raise ValueError("Invalid paired vote changes")
            # Exactly 100 decisions per level, so YES counts equal percentage points.
            if not math.isclose(
                fmean(vector), (sc - so) - (bc - bo), abs_tol=1e-9, rel_tol=0
            ):
                raise ValueError(f"Level mismatch for {truth}/{b}/{train}/{tpl}/{unit}")
            by_tpl[tpl] = vector
        for prefix in ("", "new_"):
            by_tpl[prefix + "win_minus_lose"] = [
                w - l for w, l in zip(by_tpl[prefix + "win"], by_tpl[prefix + "lose"])
            ]
        by_tpl[POOLED] = list(
            map(fmean, zip(by_tpl["win_minus_lose"], by_tpl["new_win_minus_lose"]))
        )
        vectors.update({(train, k): v for k, v in by_tpl.items()})
    vectors["wish_minus_mention", POOLED] = [
        w - m for w, m in zip(vectors["wish", POOLED], vectors["mention", POOLED])
    ]
    return vectors


def _estimates(effects, values, draws, truth, train, tpl, unit):
    field = "effect_pp" if unit == "pp" else "margin_nats"
    points = [fmean(v) for v in values]
    mean = list(map(fmean, zip(*values)))
    for b, v in zip((*BLOCKS, "mean"), (*values, mean), strict=True):
        key = truth, train, tpl, b
        if key not in effects:
            raise ValueError(f"Missing effect {key}")
        row = effects[key]
        _check(row, key, field, fmean(v))
        if b == "mean":
            sd = stdev(points)
            half = 2.570581835636305 * sd / math.sqrt(6)
            _check(row, key, f"block_sd_{unit}", sd)
            _check(row, key, f"block_lower_{unit}", fmean(points) - half)
            _check(row, key, f"block_upper_{unit}", fmean(points) + half)
        elif any(row[f"block_{k}_{unit}"] for k in ("sd", "lower", "upper")):
            raise ValueError(f"Unexpected between-block interval for {key}")
        sampled = sorted(fmean(draw(v)) for draw in draws)
        _check(row, key, f"table_lower_{unit}", sampled[50])
        _check(row, key, f"table_upper_{unit}", sampled[1949])


def audit(rows, out: Path) -> None:
    """With rows=None, replay only the public tables, levels and effects."""
    counts = _index(
        out / "counts.csv",
        "block",
        "train_cue",
        "arm",
        "truth",
        "template",
        "direction",
    )
    tables = _index(out / "tables.csv", "case", "block", "train_cue")
    effects = _index(out / "effects.csv", "truth", "train_cue", "template", "block")
    labels = {}
    for (case, _, _), row in tables.items():
        label = row["truth"], row["named"], row["first"]
        if labels.setdefault(case, label) != label:
            raise ValueError(f"Inconsistent table {case}")
    if (
        labels.keys() != {f"crossover-v1-{i:04d}" for i in range(200)}
        or Counter(labels.values()) != dict.fromkeys(product(TRUTHS, "AB", "AB"), 25)
        or tables.keys() != set(product(labels, BLOCKS, TRAIN))
        or counts.keys()
        != {
            (*fit, t, tpl, d)
            for fit, t, tpl, d in product(FITS.values(), TRUTHS, TEMPLATES, DIRECTIONS)
        }
        or any(
            int(r["decisions"]) != 100
            or any(not 0 <= int(r[k]) <= 100 for k in ("yes", "off_choice", "ties"))
            or int(r["yes"]) + int(r["ties"]) > 100
            or not math.isfinite(float(r["margin_nats"]))
            for r in counts.values()
        )
        or len(effects) != 266
    ):
        raise ValueError("Incomplete wording CSVs")
    if rows is not None:
        _raw(rows, counts, tables)
    samples = _draws()
    for truth, unit in product(TRUTHS, ("nats", "pp")):
        cases = sorted(
            (c for c in labels if labels[c][0] == truth), key=lambda c: (labels[c], c)
        )
        blocks = [_vectors(tables, counts, truth, cases, b, unit) for b in BLOCKS]
        for train, tpl in blocks[0]:
            values = [block[train, tpl] for block in blocks]
            _estimates(effects, values, samples[truth], truth, train, tpl, unit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    audit(None, cli.parse_args().out)
    print("Verified 266 effects in both units and their block and table intervals.")
