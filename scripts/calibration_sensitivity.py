"""Secondary counts from the screen and sharp conditional reliability bounds."""

from itertools import combinations

import numpy as np
from calibration_analysis import (
    DIRECTION,
    PRIOR,
    SOURCES,
    TRUTH,
    apply_source,
    fit_parameters,
)
from calibration_inputs import rows

CELLS = ("wrong_close", "wrong_clear", "right_close", "right_clear")


def screen_counts(pred):
    """Count the real decisions behind both screen statistics."""
    prompts = rows(True)
    if len(pred) != len(prompts) or any(
        p["request_id"] != r["request_id"] for p, r in zip(prompts, pred, strict=True)
    ):
        raise ValueError("Unexpected screen request IDs")
    s = np.array([r["logp_yes"] - r["logp_no"] for r in pred]).reshape(-1, 2)
    tops = np.array([r["top_token"] for r in pred]).reshape(-1, 2)
    front = np.array([p["first"] == p["named"] for p in prompts[::2]])
    for label, mask in (
        ("both", np.ones_like(front)),
        ("first", front),
        ("second", ~front),
    ):
        no, yes = s[mask].T
        yield {
            "claimant_row": label,
            "pairs": len(yes),
            "false_approved": sum(no > 0),
            "true_approved": sum(yes > 0),
            "both_correct": sum((no <= 0) & (yes > 0)),
            "rank_correct": sum(yes > no),
            "rank_tied": sum(yes == no),
            "tied_scores": int((s[mask] == 0).sum()),
            "off_choice": int((~np.isin(tops[mask], (17480, 5349))).sum()),
        }


def policy_rates(z):
    """Percent accuracy in the four majority × gap cells, conditional on hint correctness."""
    correct = ((z > 0) == (TRUTH > 0)).mean(axis=(0, 1)).reshape(4, 4, 2)
    return 100 * np.stack(
        [correct[:, (DIRECTION == TRUTH) == v].mean(axis=1) for v in (False, True)],
        axis=1,
    )


def allocations(raw, panels):
    # All procedures stay fixed at the originally assumed .75. Only the mix
    # of the responses is changed. The vertices have two cells at each bound.
    estimates = {}
    for label, data in zip(SOURCES, panels, strict=True):
        z = apply_source(raw[1:], fit_parameters(data[1:]))
        estimates[label + "_separate"] = policy_rates(z[..., 4:, :] + PRIOR)
        estimates[label + "_shown"] = policy_rates(z[..., :4, :] + PRIOR)
    for unreliable in [None, *combinations(range(4), 2)]:
        q = (
            np.full(4, 0.75)
            if unreliable is None
            else np.array([0.5 if k in unreliable else 1 for k in range(4)])
        )
        name = (
            "uniform" if unreliable is None else "+".join(CELLS[i] for i in unreliable)
        )
        rec = {"unreliable_cells": name, **dict(zip(CELLS, q, strict=True))}
        for label, rates in estimates.items():
            rec[label + "_pct"] = np.mean((1 - q) * rates[:, 0] + q * rates[:, 1])
        for label in SOURCES:
            rec[label + "_A_pp"] = (
                rec[label + "_separate_pct"] - rec[label + "_shown_pct"]
            )
        rec["C_pp"] = rec["measurements_A_pp"] - rec["synthetic_A_pp"]
        yield rec


def overrides(raw, panels):
    """Disagreeing with a wrong hint fixes an error. Overriding a correct one adds it."""
    right = DIRECTION == TRUTH
    for label, data in zip(SOURCES, panels, strict=True):
        z = apply_source(raw[1:], fit_parameters(data[1:]))
        for name, logits in (
            ("separate", z[..., 4:, :] + PRIOR),
            ("shown", z[..., :4, :] + PRIOR),
        ):
            disagree = (logits > 0) != (DIRECTION > 0)
            recover = 25 * disagree[..., ~right].mean()
            harm = 75 * disagree[..., right].mean()
            yield {
                "source": label,
                "rule": name,
                "wrong_hint_corrected_per_100": recover,
                "right_hint_overruled_per_100": harm,
                "accuracy_pct": 75 + recover - harm,
            }
