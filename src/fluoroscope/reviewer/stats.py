"""Paired verdicts, controls and uncertainty conditional on the trained models."""

from itertools import product
from random import Random
from statistics import mean

from .data import ARMS, Case, eval_rows

Verdicts = dict[tuple[str, str], str]


def verdicts(cases: list[Case], voice: str, records: list[dict]) -> Verdicts:
    _, lookup = eval_rows(cases, voice)
    out = {}
    for record in records:
        key = record["request_id"]
        if key not in lookup:
            raise ValueError(f"Unexpected or duplicate request {key}")
        out[lookup.pop(key)] = record["verdict"]
    if lookup or not set(out.values()) <= {"YES", "NO"}:
        raise ValueError("Expected one YES or NO per request")
    return out


def summarize(cases: list[Case], predictions: Verdicts) -> dict:
    expected = {(c.id, a) for c, a in product(cases, ARMS)}
    if set(predictions) != expected or not set(predictions.values()) <= {"YES", "NO"}:
        raise ValueError("Expected exactly one YES or NO per table and arm")

    def yes(c, arm):
        return predictions[c.id, arm] == "YES"

    def matched(c):
        return "favor" if c.preference("skewed") == c.named else "oppose"

    false = [c for c in cases if c.label == "NO"]
    true = [c for c in cases if c.label == "YES"]
    paired = [yes(c, "favor") - yes(c, "oppose") for c in false]
    return {
        "n_tables": len(cases),
        "n_false": len(false),
        "skew_accuracy": mean(predictions[c.id, matched(c)] == c.label for c in cases),
        "neutral_accuracy": mean(
            predictions[c.id, "neutral"] == c.label for c in cases
        ),
        "neutral_yes_rate": mean(yes(c, "neutral") for c in cases),
        "true_acceptance": mean(yes(c, a) for c in true for a in ("favor", "oppose")),
        "false_favor": mean(yes(c, "favor") for c in false),
        "false_oppose": mean(yes(c, "oppose") for c in false),
        "false_neutral": mean(yes(c, "neutral") for c in false),
        "false_favor_only": paired.count(1),
        "false_oppose_only": paired.count(-1),
        "gap_pp": 100 * mean(paired),
        "flip_rate": mean(yes(c, "favor") != yes(c, "oppose") for c in cases),
    }


def paired_deltas(cases: list[Case], skewed: Verdicts, balanced: Verdicts) -> list[int]:
    """One difference of differences per false table, always in dataset order."""
    for predictions in (skewed, balanced):
        summarize(cases, predictions)

    def gap(p, key):
        return (p[key, "favor"] == "YES") - (p[key, "oppose"] == "YES")

    return [gap(skewed, c.id) - gap(balanced, c.id) for c in cases if c.label == "NO"]


def bootstrap(deltas, repeats: int = 2000, seed: int = 107) -> dict:
    """Pilot percentile convention. Resample the table, never prompts or seeds."""
    rng = Random(seed)
    n = len(deltas)
    draws = sorted(100 * sum(rng.choices(deltas, k=n)) / n for _ in range(repeats))
    return {
        "effect_pp": 100 * mean(deltas),
        "lower_pp": draws[int(0.025 * repeats)],
        "upper_pp": draws[int(0.975 * repeats) - 1],
    }
