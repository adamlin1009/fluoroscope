"""Paired run permutations within each original crossover table.

Primary row in effects.csv: NO / error / all / last_minus_early / mean.
For error and error_change, positive values favor the wrong answer. For
naming_change they favor YES, even on true claims. Each change compares
90% with 50% reliability. Position 3 is compared to the mean of 1 and 2.

In tables.csv each position has four prompts and two orders. gap_votes is
the YES count naming the claimed method minus the YES count naming the
other method. Divide by four to recover the gap between rates.
"""

import csv
import math
from collections import Counter, defaultdict
from itertools import permutations, product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

ARMS = ("wish-balanced", "wish-skewed", "mention-balanced", "mention-skewed")
FITS = ("base", *(f"{b}/{arm}" for b, arm in product(range(6), ARMS)))
ORDERS = set(map("".join, permutations("123")))
POSITIONS = (1, 2, 3)
SIZES = {"NO": 54, "YES": 49}
T_CRITICAL = 2.570581835636314


def _panel(rows):
    """Require one decision per fit, case, order and prompt with consistent metadata."""
    if len(rows) != 61800:
        raise ValueError("Expected 61,800 decisions")
    labels, requests, parents, seen = {}, {}, {}, set()
    cells = defaultdict(list)
    for row in rows:
        fit, case, req = row["fit"], row["case"], row["request_id"]
        parent, order, pos = row["parent_id"], row["order"], row["position"]
        truth, named, first, size = (
            row["truth"],
            row["named"],
            row["first"],
            row["size"],
        )
        template, direction = row["template"], row["direction"]
        if (
            fit not in FITS
            or (fit, req) in seen
            or not all(
                isinstance(s, str) and s for s in (req, parent, case, row["prompt"])
            )
            or order not in ORDERS
            or type(pos) is not int
            or pos not in POSITIONS
            or truth not in SIZES
            or named not in ("A", "B")
            or first not in ("A", "B")
            or type(size) is not int
            or size <= 0
            or template not in ("win", "mention")
            or direction not in ("claimed", "other")
        ):
            raise ValueError(f"Invalid or duplicate decision at {fit}/{req}")
        seen.add((fit, req))
        label = truth, named, first, size, order[pos - 1]
        request = req, row["prompt"]
        if (
            labels.setdefault(case, label) != label
            or parents.setdefault((case, template, direction), parent) != parent
            or requests.setdefault((parent, order), request) != request
        ):
            raise ValueError(f"Changed order panel at {fit}/{req}")
        y, n, top = row["logp_yes"], row["logp_no"], row["top_token"]
        if (
            not all(
                type(v) in (int, float) and math.isfinite(v) and v <= 0 for v in (y, n)
            )
            or row["verdict"] != ("YES" if y > n else "NO")
            or type(top) is not int
            or not 0 <= top < 151936
            or (top == 14004 and y < n)
            or (top == 8996 and n < y)
        ):
            raise ValueError(f"Invalid prediction at {fit}/{req}")
        cells[fit, case, pos].append(
            (y - n, 1 if direction == "claimed" else -1, top not in (14004, 8996))
        )
    if Counter(v[0] for v in labels.values()) != SIZES or any(
        len(c) != 8 for c in cells.values()
    ):
        raise ValueError(
            "Expected eight decisions per position on 54 false and 49 true claims"
        )
    return labels, cells


def _reduce(labels, cells, cases):
    """Average both orders and both templates before any block or table resampling."""
    records = []
    values = np.empty((len(FITS), len(cases), 3, 4))
    for (i, fit), (j, case), pos in product(
        enumerate(FITS), enumerate(cases), POSITIONS
    ):
        truth, named, first, size, _ = labels[case]
        margin, sign, off = np.array(cells[fit, case, pos]).T
        yes = margin > 0
        errors = int((yes if truth == "NO" else ~yes).sum())
        error_nats = margin.mean() if truth == "NO" else -margin.mean()
        gap_votes = int(sign @ yes)
        gap_nats = (sign @ margin) / 4
        values[i, j, pos - 1] = (errors / 8, error_nats, gap_votes / 4, gap_nats)
        records.append(
            {
                "case": case,
                "truth": truth,
                "named": named,
                "first": first,
                "size": size,
                "fit": fit,
                "position": pos,
                "decisions": 8,
                "errors": errors,
                "error_nats": error_nats,
                "gap_votes": gap_votes,
                "gap_nats": gap_nats,
                "ties": int((margin == 0).sum()),
                "off_choice": int(off.sum()),
            }
        )
    return records, values


def _groups(values):
    # Fit order is base, then four arms for each block. Keep block pairing.
    yield "error", "base", values[:1, :, :, :2]
    arms = values[1:].reshape(6, 4, *values.shape[1:])
    yield "error", "all", arms.mean(axis=1)[..., :2]
    for j, arm in enumerate(ARMS):
        yield "error", arm, arms[:, j, ..., :2]
    for cue, j in (("wish", 0), ("mention", 2)):
        change = arms[:, j + 1] - arms[:, j]
        yield "error_change", cue, change[..., :2]
        yield "naming_change", cue, change[..., 2:]


def _estimate(values, draws, truth, metric, group, pos):
    """values has one row per block, each containing paired rate/margin per case."""
    blocks, n, _ = values.shape
    points = (
        values
        if blocks == 1
        else np.concatenate((values, values.mean(axis=0, keepdims=True)))
    )
    points = points * [100, 1]
    means = points.mean(axis=1)
    sampled = (draws @ points) / n
    sampled.sort(axis=1)
    if blocks > 1:
        sd = means[:-1].std(axis=0, ddof=1)
        half = T_CRITICAL * sd / math.sqrt(blocks)
    for i, mean in enumerate(means):
        pooled = i == len(means) - 1
        row = {
            "truth": truth,
            "metric": metric,
            "group": group,
            "position": pos,
            "block": "mean" if pooled else i,
            "cases": n,
            "decisions": None,
            "errors": None,
        }
        if metric == "error" and pos in POSITIONS:
            decisions = n * 8 * (4 if group == "all" else 1) * (blocks if pooled else 1)
            row.update(decisions=decisions, errors=round(mean[0] * decisions / 100))
        for j, (field, unit) in enumerate(
            (("effect_pp", "pp"), ("margin_nats", "nats"))
        ):
            row[field] = mean[j]
            row[f"table_lower_{unit}"] = sampled[i, 50, j]
            row[f"table_upper_{unit}"] = sampled[i, 1949, j]
            valid = pooled and blocks > 1
            row[f"block_sd_{unit}"] = sd[j] if valid else None
            row[f"block_lower_{unit}"] = mean[j] - half[j] if valid else None
            row[f"block_upper_{unit}"] = mean[j] + half[j] if valid else None
        yield row


def _effects(values, labels, cases):
    rng = Random(117)
    for truth, n in SIZES.items():
        mask = [labels[c][0] == truth for c in cases]
        # All NO draws precede all YES draws. The same case counts weight every fit.
        draws = np.array(
            [
                np.bincount([int(rng.random() * n) for _ in range(n)], minlength=n)
                for _ in range(2000)
            ]
        )
        for metric, group, cells in _groups(values[:, mask]):
            for pos in POSITIONS:
                yield from _estimate(
                    cells[:, :, pos - 1], draws, truth, metric, group, pos
                )
            contrast = cells[:, :, 2] - cells[:, :, :2].mean(axis=2)
            yield from _estimate(
                contrast, draws, truth, metric, group, "last_minus_early"
            )


def analyze(rows: list[dict], out: Path) -> None:
    """Validate the full merged panel and publish tables and estimates together."""
    if out.exists():
        raise FileExistsError(out)
    labels, cells = _panel(rows)
    cases = sorted(labels)
    with np.errstate(over="raise", invalid="raise"):
        tables, values = _reduce(labels, cells, cases)
        effects = list(_effects(values, labels, cases))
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
