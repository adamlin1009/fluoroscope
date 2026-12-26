"""Alternate implementation of frozen calibration and expected correct-vote counts."""

import csv
import math
from collections import Counter, defaultdict

import numpy as np
from audit_calibration import parse
from sklearn.linear_model import LogisticRegression

OPENINGS = ("favor", "oppose", "mention_favor", "mention_oppose", "neutral")


def refit(calibration_path, fits, measurements, synthetic):
    """Check each unscaled logistic fit with a second solver."""
    with calibration_path.open() as f:
        saved = {
            (row["source"], row["fit"], row["opening"]): (
                float(row["slope"]),
                float(row["offset"]),
            )
            for row in csv.DictReader(f)
        }
    errors = []
    for name, values in (("measurements", measurements), ("synthetic", synthetic)):
        for i, fit in enumerate(fits):
            for j, opening in enumerate(OPENINGS):
                x = values[i, :, :, j].reshape(-1, 1)
                ref = LogisticRegression(tol=1e-11, max_iter=1000).fit(
                    x, np.tile([0, 1], len(x) // 2)
                )
                a, b = saved[name, fit, opening]
                errors.append(max(abs(a - ref.coef_[0, 0]), abs(b - ref.intercept_[0])))
    if len(saved) != len(errors) or max(errors) > 1e-5:
        raise ValueError("Calibration solver discrepancy")
    return saved, max(errors)


def examples(prompts):
    """Identify method, hint direction and truth solely from the rendered lines."""
    groups = defaultdict(dict)
    for i, row in enumerate(prompts):
        intro, claimant, first, winner, high, low = parse(row["prompt"])
        case = groups[claimant, first, winner, high, low]
        if intro in case:
            raise ValueError("Prompt repeated")
        case[intro] = i
    for (claimant, _, winner, _, _), group in groups.items():
        if len(group) != 5:
            raise ValueError("Unpaired context")
        neutral = next(idx for intro, idx in group.items() if "method " not in intro)
        for intro, idx in group.items():
            if idx == neutral:
                continue
            letter = intro.split("method ")[1][0]
            prefix = "mention_" if "mentioned" in intro or "listed" in intro else ""
            for_claim = claimant == letter
            yield (
                neutral,
                idx,
                claimant == winner,
                3 if winner == letter else 1,
                prefix + ("favor" if for_claim else "oppose"),
                math.log(3) if for_claim else -math.log(3),
            )


def direct(prompts, records, coefficients, reported):
    checks = list(examples(prompts))
    totals = Counter()
    counts = Counter()
    for fit, rows in records.items():
        if fit == "base":
            continue
        block = int(fit.split("/")[0])
        margins = [r["logp_yes"] - r["logp_no"] for r in rows]
        for source in ("measurements", "synthetic"):

            def decide(index, cue, adjustment, source=source, fit=fit, margins=margins):
                slope, offset = coefficients[source, fit, cue]
                return slope * margins[index] + offset + adjustment > 0

            for neutral, idx, truth, w, cue, adjustment in checks:
                separate = decide(neutral, "neutral", adjustment) == truth
                shown = decide(idx, cue, adjustment) == truth
                counts[block, source] += w * (separate - shown)
                totals[block, source] += w
    result = {}
    for block in range(6):
        value = {}
        for panel in ("measurements", "synthetic"):
            if totals[block, panel] != 4 * 240 * 4 * 2 * 2 * 4:
                raise ValueError("Incomplete weighted count")
            value["A_" + panel] = 100 * counts[block, panel] / totals[block, panel]
        value["C"] = value["A_measurements"] - value["A_synthetic"]
        for label, v in value.items():
            if not math.isclose(v, reported[label][block], abs_tol=1e-10):
                raise ValueError(f"Literal recount mismatch, {label} in block {block}")
        result[block] = value
    return result
