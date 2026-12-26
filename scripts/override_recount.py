"""Alternate per-request vote counts using frozen coefficients and literal prompts."""

import csv
import math
from collections import Counter, defaultdict

from calibration_recount import examples


def events(prompts, base):
    pairs = defaultdict(dict)
    for neutral, idx, truth, _, cue, adjustment in examples(prompts):
        paraphrase = prompts[idx]["prompt"].startswith("Before we started")
        pairs[neutral, truth, paraphrase][adjustment > 0] = (idx, cue, adjustment)
    if len(pairs) != 3840:
        raise ValueError("Expected 3840 pairs of opposite recommendations")
    for (neutral, truth, _), views in pairs.items():
        lines = prompts[neutral]["prompt"].splitlines()
        scores = {line[0]: list(map(int, line.split(" | ")[1:])) for line in lines[3:5]}
        strongest = max(range(3), key=lambda i: abs(scores["A"][i] - scores["B"][i]))
        winner = max(scores, key=lambda method: scores[method][strongest])
        claim = lines[5].partition("Method ")[2][0]
        if (sum(scores[claim]) > sum(scores["AB"[claim == "A"]])) != truth:
            raise ValueError("Claim reconstruction failed")
        yield (
            neutral,
            truth,
            winner == claim,
            base[neutral]["verdict"] == "YES",
            views,
        )


def check(prompts, records, path, observed, validation):
    with path.open() as f:
        coeff = {
            (r["source"], r["fit"], r["opening"]): (
                float(r["slope"]),
                float(r["offset"]),
            )
            for r in csv.DictReader(f)
        }
    pairs = list(events(prompts, records["base"]))
    base_n = sum(int(row[3]) for row in pairs if row[1]) + sum(
        not row[3] for row in pairs if not row[1]
    )
    total = len(pairs)
    counts, correct = defaultdict(Counter), defaultdict(Counter)
    for fit, sequence in records.items():
        if fit in {"base", "screen", "gemma"}:
            continue
        margin = [p["logp_yes"] - p["logp_no"] for p in sequence]
        for source in ("measurements", "synthetic"):
            a, b = coeff[source, fit, "neutral"]
            for neutral, truth, largest, unadapted, views in pairs:
                policies = {"separate": [], "shown": []}
                for name in (False, True):
                    idx, cue, shift = views[name]
                    c, d = coeff[source, fit, cue]
                    policies["separate"].append(a * margin[neutral] + b + shift > 0)
                    policies["shown"].append(c * margin[idx] + d + shift > 0)
                for rule, (negative, positive) in policies.items():
                    if negative == positive:
                        kind = "yes" if positive else "no"
                    else:
                        kind = "follow" if positive else "reverse"
                    for advice, recommended, weight in (
                        ("uniform", truth, 3),
                        ("uniform", not truth, 1),
                        ("uniform_base_rate", truth, base_n),
                        ("uniform_base_rate", not truth, total - base_n),
                        ("base", unadapted, 1),
                        ("largest", largest, 1),
                    ):
                        label = kind + ("_given_yes" if recommended else "_given_no")
                        key = advice, source, rule
                        counts[key][label] += weight
                        if recommended == truth:
                            correct[key][label] += weight
    seen = set()
    for factual, outcomes in zip(observed, validation, strict=True):
        key = factual["advice"], factual["calibration"], factual["rule"]
        if key in seen or key not in counts:
            raise ValueError("Unexpected audit row")
        seen.add(key)
        denom = counts[key].total()
        if (
            denom
            != total
            * 24
            * {"uniform": 4, "uniform_base_rate": total, "base": 1, "largest": 1}[
                key[0]
            ]
        ):
            raise ValueError("Incomplete requests")
        for field in [name for name in factual if "_given_" in name]:
            for result, tab in ((factual, counts), (outcomes, correct)):
                if not math.isclose(
                    float(result[field]),
                    tab[key][field] / denom,
                    rel_tol=0,
                    abs_tol=1e-10,
                ):
                    raise ValueError(f"Vote count mismatch for {key} in {field}")
    if len(seen) != 16:
        raise ValueError("Expected 16 summaries")
