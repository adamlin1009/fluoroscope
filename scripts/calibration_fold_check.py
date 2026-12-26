"""Check the observed cross-fit via request metadata, literal votes and scikit-learn."""

from collections import defaultdict
from math import log

import numpy as np
from sklearn.linear_model import LogisticRegression


def folds(prompts):
    strata = defaultdict(set)
    for p in prompts:
        strata[p["frame"], p["named"], p["first"], tuple(p["order"])].add(p["family"])
    if len(strata) != 48 or any(len(s) != 5 for s in strata.values()):
        raise ValueError("Expected 48 balanced strata")
    assignment = {
        f: k for group in strata.values() for k, f in enumerate(sorted(group))
    }
    if len(assignment) != 240:
        raise ValueError("Family repeated across strata")
    return assignment


def groups(prompts):
    # Index by explicit metadata. No positional reshape of prompt or fit arrays.
    assignment = folds(prompts)
    training, cases = defaultdict(list), defaultdict(list)
    baseline = {}
    for p in prompts:
        key = (p["frame"], assignment[p["family"]])
        label = p["truth"] == "YES"
        training[key, p["majority"], p["cue"]].append((p["request_id"], int(label)))
        if p["cue"] == "neutral":
            baseline[p["family"], p["majority"], p["gap"], label] = p["request_id"]
    for p in prompts:
        if p["cue"] == "neutral":
            continue
        key = (p["frame"], assignment[p["family"]])
        label = p["truth"] == "YES"
        neutral = baseline[p["family"], p["majority"], p["gap"], label]
        claimant = p["prompt"].split("method ", 1)[1][0] == p["named"]
        cases[key].append(
            (
                p["cue"],
                neutral,
                p["request_id"],
                label,
                log(3) if claimant else -log(3),
                3 if label == claimant else 1,
            )
        )
    if len(cases) != 10 or any(len(v) != 768 for v in cases.values()):
        raise ValueError("Incomplete held-out fold")
    return training, cases


def recount(prompts, predictions, fits, expected):
    training, cases = groups(prompts)
    cues = {p["cue"] for p in prompts}
    for i, fit in enumerate(fits):
        score = {
            p["request_id"]: p["logp_yes"] - p["logp_no"] for p in predictions[fit]
        }
        results = []
        for offsets in ({1, 2, 3, 4}, {1, 3}, {2, 4}, set()):
            total = 0
            correct = 0
            for (frame, test), votes in cases.items():
                coeff = {}
                for cue in cues:
                    data = []
                    for k in range(5):
                        if k == test:
                            continue
                        sibling = (k - test) % 5 in offsets
                        data.extend(training[(frame, k), sibling, cue])
                    if len(data) != 384:
                        raise ValueError("Incorrect calibration size")
                    x = [[score[p]] for p, _ in data]
                    y = [label for _, label in data]
                    fitted = LogisticRegression(tol=1e-11, max_iter=1000).fit(x, y)
                    coeff[cue] = float(fitted.coef_[0, 0]), float(fitted.intercept_[0])
                a, b = coeff["neutral"]
                for cue, neutral, shown, label, prior, weight in votes:
                    c, d = coeff[cue]
                    neutral_ok = (score[neutral] * a + b + prior > 0) == label
                    shown_ok = (score[shown] * c + d + prior > 0) == label
                    correct += weight * (int(neutral_ok) - int(shown_ok))
                    total += weight
            if total != 15360:
                raise ValueError("Incomplete control votes")
            results.append(100 * correct / total)
        aligned, first, second, opposed = results
        mixed = (first + second) / 2
        if not np.allclose(
            [aligned, mixed, opposed, aligned - mixed],
            expected[:, i],
            rtol=0,
            atol=1e-10,
        ):
            raise ValueError(f"Control vote discrepancy for {fit}")
        yield {
            "fit": fit,
            "aligned": aligned,
            "mixture_one": first,
            "mixture_two": second,
            "mixed": mixed,
            "opposed": opposed,
            "aligned_minus_mixed": aligned - mixed,
        }
