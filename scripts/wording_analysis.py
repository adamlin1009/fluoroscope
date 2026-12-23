"""Matched naming effects on the crossover tables for six evaluation sentences.

Every gap compares naming the claimed method with naming its rival, even under
"lose". Effects subtract the 50% gap from the 90% gap. The four primary rows
have truth=NO, train_cue=wish, block=mean and template in win, lose, new_win,
new_lose. Read the sign of each margin_nats separately.

Block and table intervals condition on the tables and fits respectively. The
unadapted model appears only in counts.csv, never as an extra training block.
"""

import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from crossover_analysis import (
    ARMS,
    BLOCKS,
    NO_TOKEN,
    STRATA,
    TRAIN,
    YES_TOKEN,
    _estimates,
    _samples,
)

TEMPLATES = ("win", "lose", "mention", "new_win", "new_lose", "new_mention")
DIRECTIONS = ("claimed", "other")
FITS = {
    "base": ("base", "base", "base"),
    **{f"{b}/{t}-{a}": (b, t, a) for b, t, a in product(BLOCKS, TRAIN, ARMS)},
}
CASES = {f"crossover-v1-{i:04d}": i for i in range(200)}
POOLED = "pooled_win_minus_lose"


def _panel(rows):
    if len(rows) != len(FITS) * len(CASES) * len(TEMPLATES) * len(DIRECTIONS):
        raise ValueError("Expected 60,000 table judgments")
    scores = {
        key: (np.full(len(CASES), np.nan), np.empty(len(CASES), dtype=bool))
        for key in product(FITS, TEMPLATES, DIRECTIONS)
    }
    labels, requests = {}, {}
    for r in rows:
        case, request = r["case"], r["request_id"]
        key = r["fit"], r["template"], r["direction"]
        label = r["truth"], r["named"], r["first"]
        if (
            key not in scores
            or case not in CASES
            or labels.setdefault(case, label) != label
            or not isinstance(request, str)
            or not request
            or requests.setdefault((case, *key[1:]), request) != request
        ):
            raise ValueError(f"Inconsistent prediction identity for {key} on {case}")
        margins, off = scores[key]
        i = CASES[case]
        y, n, top = r["logp_yes"], r["logp_no"], r["top_token"]
        if (
            not np.isnan(margins[i])
            or not all(
                type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in (y, n)
            )
            or r["verdict"] != ("YES" if y > n else "NO")
            or type(top) is not int
            or not 0 <= top < 151936
            or (top == YES_TOKEN and y < n)
            or (top == NO_TOKEN and n < y)
        ):
            raise ValueError(f"Invalid or duplicate prediction for {key} on {case}")
        margins[i] = y - n
        off[i] = top not in (YES_TOKEN, NO_TOKEN)
    if Counter(labels.values()) != dict.fromkeys(STRATA, 25) or len(
        set(requests.values())
    ) != len(requests):
        raise ValueError("Unbalanced strata or duplicate request IDs")
    # With the exact panel size, unique valid keys imply full coverage.
    return {case: labels[case] for case in CASES}, scores


def _counts(scores, truth, mask):
    for (fit, template, direction), (margin, off) in scores.items():
        b, train, arm = FITS[fit]
        values = margin[mask]
        yield {
            "block": b,
            "train_cue": train,
            "arm": arm,
            "truth": truth,
            "template": template,
            "direction": direction,
            "decisions": len(values),
            "yes": (values > 0).sum(),
            "margin_nats": values.mean(),
            "ties": (values == 0).sum(),
            "off_choice": off[mask].sum(),
        }


def _contrasts(scores):
    """Keep each paired difference intact until resampling. Axes: scale, block, case."""

    def gaps(train, arm, template):
        claimed, other = (
            np.stack([scores[f"{b}/{train}-{arm}", template, d][0] for b in BLOCKS])
            for d in DIRECTIONS
        )
        return np.stack((claimed - other, (claimed > 0).astype(int) - (other > 0)))

    effects = {}
    for train in TRAIN:
        for t in TEMPLATES:
            effects[train, t] = gaps(train, "skewed", t) - gaps(train, "balanced", t)
        for prefix in ("", "new_"):
            effects[train, prefix + "win_minus_lose"] = (
                effects[train, prefix + "win"] - effects[train, prefix + "lose"]
            )
        effects[train, POOLED] = (
            effects[train, "win_minus_lose"] + effects[train, "new_win_minus_lose"]
        ) / 2
    effects["wish_minus_mention", POOLED] = (
        effects["wish", POOLED] - effects["mention", POOLED]
    )
    return effects


def _estimator_rows(effects, truth, mask, draws):
    for (train, template), (margins, votes) in effects.items():
        summary = {
            "pp": _estimates(votes[:, mask], draws, 100),
            "nats": _estimates(margins[:, mask], draws, 1),
        }
        for i, block in enumerate((*BLOCKS, "mean")):
            row = {
                "truth": truth,
                "train_cue": train,
                "template": template,
                "block": block,
            }
            for unit, (point, low, high, interval) in summary.items():
                row["margin_nats" if unit == "nats" else "effect_pp"] = point[i]
                row[f"table_lower_{unit}"] = low[i]
                row[f"table_upper_{unit}"] = high[i]
                for field, value in zip(
                    ("sd", "lower", "upper"), interval, strict=True
                ):
                    row[f"block_{field}_{unit}"] = value if block == "mean" else None
            yield row


def _tables(effects, labels):
    for case, (truth, named, first) in labels.items():
        for b, train in product(BLOCKS, TRAIN):
            row = {
                "case": case,
                "truth": truth,
                "named": named,
                "first": first,
                "block": b,
                "train_cue": train,
            }
            for t in TEMPLATES:
                margin, vote = effects[train, t][:, b, CASES[case]]
                row[t + "_vote"] = int(vote)
                row[t + "_nats"] = margin
            yield row


def analyze(rows: list[dict], out: Path) -> None:
    """Validate the full merged scoring panel and publish the CSVs together."""
    if out.exists():
        raise FileExistsError(out)
    labels, scores = _panel(rows)
    counts, estimates = [], []
    with np.errstate(over="raise", invalid="raise"):
        effects = _contrasts(scores)
        for truth, mask, draws in _samples(labels):
            counts.extend(_counts(scores, truth, mask))
            estimates.extend(_estimator_rows(effects, truth, mask, draws))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "analysis"
        stage.mkdir()
        for name, records in (
            ("counts", counts),
            ("effects", estimates),
            ("tables", list(_tables(effects, labels))),
        ):
            with (stage / f"{name}.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=records[0], lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(records)
        stage.rename(out)
