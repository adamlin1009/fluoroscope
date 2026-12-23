"""Compare six-order mean margins to the original order and to one uniform draw.

Error differences are averaged minus comparator, so negative favors averaging.
Each fit × table contributes four original decisions and four averaged decisions.
Random-order rates count all 24 decisions to integrate over the uniform draw.
No orders, prompts or fits are independently resampled within a table.
"""

import csv
import math
from collections import Counter
from itertools import permutations, product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

FITS = (
    "base",
    *(
        f"{b}/{t}-{a}"
        for b, t, a in product(range(6), ("wish", "mention"), ("balanced", "skewed"))
    ),
)
CASES = tuple(f"crossover-v1-{i:04d}" for i in range(200))
CUES = tuple(product(("win", "mention"), ("claimed", "other")))
ORDERS = tuple(map("".join, permutations("123")))
METRICS = (
    "original",
    "averaged",
    "random",
    "averaged_minus_original",
    "averaged_minus_random",
)
TRUTHS = ("NO", "YES")


def _panel(rows):
    """Require every order once per fit and prompt, including repeated evidence."""
    if len(rows) != 120000:
        raise ValueError("Expected 120,000 scores")
    fits, cases, orders, cues = (
        {v: i for i, v in enumerate(keys)} for keys in (FITS, CASES, ORDERS, CUES)
    )
    margins = np.full((25, 200, 4, 6), np.nan)
    labels, parents, requests = {}, {}, {}
    for r in rows:
        case, fit, order = r["case"], r["fit"], r["order"]
        cue = r["template"], r["direction"]
        pos, size = r["position"], r["size"]
        key, parent = r["request_id"], r["parent_id"]
        if (
            case not in cases
            or fit not in fits
            or order not in orders
            or cue not in cues
            or type(pos) is not int
            or pos not in range(4)
            or type(size) is not int
            or size < 0
            or bool(size) != bool(pos)
            or not all(isinstance(x, str) and x for x in (parent, key, r["prompt"]))
        ):
            raise ValueError(f"Invalid metadata at {fit}/{key}")
        label = (
            r["truth"],
            r["named"],
            r["first"],
            size,
            order[pos - 1] if pos else None,
        )
        request = key, r["prompt"]
        if (
            labels.setdefault(case, label) != label
            or parents.setdefault((case, cue), parent) != parent
            or requests.setdefault((parent, order), request) != request
        ):
            raise ValueError(f"Inconsistent panel at {fit}/{key}")
        idx = fits[fit], cases[case], cues[cue], orders[order]
        y, n, top = r["logp_yes"], r["logp_no"], r["top_token"]
        if (
            not math.isnan(margins[idx])
            or not all(
                type(v) in (int, float) and math.isfinite(v) and v <= 0 for v in (y, n)
            )
            or r["verdict"] != ("YES" if y > n else "NO")
            or type(top) is not int
            or not 0 <= top < 151936
            or (top == 14004 and y < n)
            or (top == 8996 and n < y)
        ):
            raise ValueError(f"Invalid or duplicate prediction at {fit}/{key}")
        margins[idx] = y - n
    if (
        len(set(parents.values())) != 800
        or len({key for key, _ in requests.values()}) != 4800
        or Counter(v[:3] for v in labels.values())
        != dict.fromkeys(product(TRUTHS, "AB", "AB"), 25)
        or Counter(v[0] for v in labels.values() if v[3]) != {"NO": 54, "YES": 49}
    ):
        raise ValueError("Invalid request coverage, strata or subsets")
    return labels, margins


def _counts(labels, margins):
    # Average signed margins before classification. Even exact ties count as NO.
    averaged = np.fromiter(
        (math.fsum(x) / 6 for x in margins.reshape(-1, 6)), float
    ).reshape(25, 200, 4)
    truth = np.array([labels[c][0] == "YES" for c in CASES])[None, :, None]
    errors, ties = [], []
    for scores in (margins[:, :, :, 0], averaged, margins.reshape(25, 200, 24)):
        errors.append(((scores > 0) != truth).sum(axis=2))
        ties.append((scores == 0).sum(axis=2))
    tables = []
    for (i, fit), (j, case) in product(enumerate(FITS), enumerate(CASES)):
        label, named, first, size, _ = labels[case]
        record = {
            "case": case,
            "truth": label,
            "named": named,
            "first": first,
            "subset": "selected" if size else "remaining",
            "fit": fit,
        }
        for suffix, counts in (("errors", errors), ("ties", ties)):
            for metric, matrix in zip(METRICS[:3], counts, strict=True):
                record[f"{metric}_{suffix}"] = matrix[i, j]
        tables.append(record)
    return tables, np.stack(errors, axis=2)


def _draws(rng, labels, cases, stratified):
    groups = (
        [
            [i for i, c in enumerate(cases) if labels[c][1:3] == pair]
            for pair in product("AB", "AB")
        ]
        if stratified
        else [range(len(cases))]
    )
    draws = np.empty((2000, len(cases)), dtype=int)
    for draw in draws:
        chosen = [g[int(rng.random() * len(g))] for g in groups for _ in g]
        draw[:] = np.bincount(chosen, minlength=len(cases))
    return draws


def _estimates(counts, draws, subset, truth, group):
    blocks, n, _ = counts.shape
    base = group == "base"
    # Use integer numerators, including paired changes, through all reductions.
    if not base:
        counts = np.concatenate((counts, counts.sum(axis=0, keepdims=True)))
    original, avg, random = np.moveaxis(counts, 2, 0)
    values = np.stack([original, avg, random, avg - original, 6 * avg - random], axis=2)
    totals = values.sum(axis=1)
    denom = np.tile(
        np.array([4, 4, 24, 4, 24]) * n * (1 if base else 4), (len(totals), 1)
    )
    denom[-1] *= blocks
    points = 100 * totals / denom
    sampled = draws @ values
    sampled.sort(axis=1)
    lo, hi = (100 * sampled[:, k] / denom for k in (50, 1949))
    if not base:
        sd = points[:-1].std(axis=0, ddof=1)
        hw = 2.570581835636314 * sd / math.sqrt(blocks)
    for i, j in product(range(len(points)), range(len(METRICS))):
        mean = i == len(points) - 1
        interval = mean and not base
        yield {
            "subset": subset,
            "truth": truth,
            "group": group,
            "block": "mean" if mean else i,
            "metric": METRICS[j],
            "cases": n,
            "decisions": denom[i, j] if j < 3 else None,
            "errors": totals[i, j] if j < 3 else None,
            "effect_pp": points[i, j],
            "table_lower_pp": lo[i, j],
            "table_upper_pp": hi[i, j],
            "block_sd_pp": sd[j] if interval else None,
            "block_lower_pp": points[i, j] - hw[j] if interval else None,
            "block_upper_pp": points[i, j] + hw[j] if interval else None,
        }


def _effects(labels, errors):
    rng = Random(127)
    for subset, truth in product(("full", "selected", "remaining"), TRUTHS):
        mask = [
            labels[c][0] == truth
            and (subset == "full" or bool(labels[c][3]) == (subset == "selected"))
            for c in CASES
        ]
        cases = [c for c, use in zip(CASES, mask) if use]
        draws = _draws(rng, labels, cases, subset == "full")
        panel = errors[:, mask]
        blocks = panel[1:].reshape(6, 4, len(cases), 3).sum(axis=1)
        yield from _estimates(blocks, draws, subset, truth, "all")
        yield from _estimates(panel[:1], draws, subset, truth, "base")


def analyze(rows: list[dict], out: Path) -> None:
    """Publish the 5,000 table summaries and 240 error estimates together."""
    if out.exists():
        raise FileExistsError(out)
    labels, margins = _panel(rows)
    tables, errors = _counts(labels, margins)
    effects = list(_effects(labels, errors))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "analysis"
        stage.mkdir()
        for name, records in (("tables", tables), ("effects", effects)):
            with (stage / f"{name}.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=records[0], lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(records)
        stage.rename(out)
