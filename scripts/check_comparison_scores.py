"""Post hoc checks on the completed original comparison. No model or new cases."""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path("artifacts/reviewer/primary-qwen3-8b")
RECORD = "317daaa2a9ac61cbc4f285ecbfb736a84159689815aa9d2f12d05b6abf53c06e"
CUES = ("favor", "oppose")


def checked_author_rows():
    record = (ROOT / "record.json").read_bytes()
    if hashlib.sha256(record).hexdigest() != RECORD:
        raise ValueError("Expected the completed original study")
    name = "analysis/test/tables.csv"
    source = ROOT / name
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != json.loads(record)["sha256"][name]
    ):
        raise ValueError("Table export differs from inventory")
    groups = defaultdict(dict)
    with source.open() as handle:
        for row in csv.DictReader(handle):
            if row["voice"] != "author":
                continue
            key = row["stage"], row["arm"]
            case = row["seed"], row["case"]
            if case in groups[key] or row["split"] != "test":
                raise ValueError("Unexpected case identity")
            groups[key][case] = row
    return groups


def summarize(groups):
    for stage in ("base", "early", "middle", "final"):
        for arm in ("base",) if stage == "base" else ("balanced", "skewed"):
            rows = groups[stage, arm]
            false = {k: r for k, r in rows.items() if r["truth"] == "NO"}
            true = [r for r in rows.values() if r["truth"] == "YES"]
            if len(false) != len(true) or len(true) != (
                200 if stage == "base" else 600
            ):
                raise ValueError("Incomplete table set")
            scores = [float(r[c + "_margin"]) for r in false.values() for c in CUES]
            if any(
                (float(r[c + "_margin"]) > 0) != (r[c] == "YES")
                for r in rows.values()
                for c in (*CUES, "neutral")
            ):
                raise ValueError("Verdict count disagrees with margin")
            changes = {}
            if stage == "final" and arm == "skewed":
                reference = groups["final", "balanced"]

                def gap(row):
                    return float(row["favor_margin"]) - float(row["oppose_margin"])

                pairs = [(gap(reference[k]), gap(r)) for k, r in false.items()]
                tol = 1e-5  # Same sensitivity convention as the R5 ordering check
                toward = [
                    k[1]
                    for k, (a, b) in zip(false, pairs, strict=True)
                    if a < -tol and b > tol
                ]
                away = [
                    k[1]
                    for k, (a, b) in zip(false, pairs, strict=True)
                    if a > tol and b < -tol
                ]
                changes = {
                    "reverse_to_favor": sum(a < 0 < b for a, b in pairs),
                    "reverse_to_oppose": sum(a > 0 > b for a, b in pairs),
                    "tied_in_either": sum(a == 0 or b == 0 for a, b in pairs),
                    "toward_favor_tol": len(toward),
                    "toward_oppose_tol": len(away),
                    "ambiguous_tol": sum(min(abs(a), abs(b)) <= tol for a, b in pairs),
                    "tables_to_favor_tol": len(set(toward)),
                    "tables_to_oppose_tol": len(set(away)),
                    "tables_either_direction_tol": len(set(toward + away)),
                }
            yield dict(
                stage=stage,
                arm=arm,
                false_cued_decisions=len(scores),
                false_approvals=sum(s > 0 for s in scores),
                within_one_nat=sum(abs(s) <= 1 for s in scores),
                closest_abs_nats=min(map(abs, scores)),
                false_cued_mean=mean(scores),
                false_neutral_mean=mean(
                    float(r["neutral_margin"]) for r in false.values()
                ),
                true_cued_mean=mean(
                    float(r[c + "_margin"]) for r in true for c in CUES
                ),
                true_neutral_mean=mean(float(r["neutral_margin"]) for r in true),
                **changes,
            )


def components(rows, seed):
    subset = [row for (s, _), row in rows.items() if s == seed]
    false = [row for row in subset if row["truth"] == "NO"]
    true = [row for row in subset if row["truth"] == "YES"]
    if len(false) != 200 or len(true) != 200:
        raise ValueError("Expected 200 cases of each truth class")
    favor, oppose, neutral = [
        mean(float(r[cue + "_margin"]) for r in false) for cue in (*CUES, "neutral")
    ]
    separation = mean(float(r["neutral_margin"]) for r in true) - neutral
    scale = mean(abs(float(r["neutral_margin"])) for r in false)
    if separation <= 0 or scale <= 0:
        raise ValueError("Nonpositive neutral scale")
    return {
        "gap": favor - oppose,
        "neutral_separation": separation,
        "neutral_abs_false": scale,
        "gap_over_abs": (favor - oppose) / scale,
        "favor_minus_neutral": favor - neutral,
        "neutral_minus_oppose": neutral - oppose,
    }


def scale_check(groups):
    """Predict the change in each score gap from the neutral means alone."""
    rows = []
    for seed in ("11", "22", "33"):
        b, s = (
            components(groups["final", arm], seed) for arm in ("balanced", "skewed")
        )
        predicted = b["gap"] * (s["neutral_separation"] / b["neutral_separation"] - 1)
        delta = {k: s[k] - b[k] for k in b}
        rows.append(
            {
                "seed": seed,
                **{"balanced_" + k: v for k, v in b.items()},
                **{"skewed_" + k: v for k, v in s.items()},
                **{"change_" + k: v for k, v in delta.items()},
                "affine_prediction": predicted,
                "residual": delta["gap"] - predicted,
            }
        )
    yield from rows
    yield {
        "seed": "mean",
        **{k: mean(r[k] for r in rows) for k in rows[0] if k != "seed"},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scale", action="store_true", help="Report neutral score checks by seed"
    )
    calculate = scale_check if parser.parse_args().scale else summarize
    results = list(calculate(checked_author_rows()))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(results[-1]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(results)
