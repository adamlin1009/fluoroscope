"""Check vote-only bounds and compare four fixed-budget designs against archived labels."""

import argparse
from pathlib import Path

import numpy as np
import vote_audit as audit
from committee_math import peer_votes
from committee_source import TASKS, read, write
from replay_committee import VOTES, eligible, verify
from replay_override_audit import power

BUDGETS = (10, 25, 50, 100, 200)
SEEDS = {"boolq": 95031, "imdb": 95032}
N_DEMO = 25


def agree(a, b):
    if not np.allclose(a, b, atol=1e-8, rtol=0):
        raise ValueError("Audit results disagree")


def identification(a, accuracies):
    common = accuracies.mean()
    d, mass = a.override.mean(), a.mass
    mean = audit.accuracy_range(a, common)
    agree(mean, audit.constrained(a, common))
    bands = [
        ("overrides_only", "", -d, d),
        ("full_votes", "", -mass, mass),
        ("mean_accuracy", 0, *mean),
    ]
    for tol in (0, 0.01, 0.02, 0.05):
        bands.append(
            ("model_accuracies", int(tol * 100), *audit.constrained(a, accuracies, tol))
        )
    for j, k in ((0, 1), (1, 2), (2, 3), (4, 3), (5, 4), (6, 5), (1, 6)):
        if (
            bands[j][2] > bands[k][2] + audit.TOL
            or bands[j][3] < bands[k][3] - audit.TOL
        ):
            raise ArithmeticError("Bounds out of order")
    for info, width, lo, hi in bands:
        yield {
            "information": info,
            "tolerance_pp": width,
            "lower_pp": round(100 * lo, 9),
            "upper_pp": round(100 * hi, 9),
            "width_pp": round(100 * (hi - lo), 9),
        }


def budgets(a, gain):
    moments = audit.second_moments(a)
    for rule, second in moments.items():
        variance = second - gain**2
        if variance < -audit.TOL or second < moments["net"] - audit.TOL:
            raise ArithmeticError("Invalid design variance")
        prob = a.weights("overrides" if rule == "event" else rule)
        if rule != "event" and a.mass:
            keep = prob > 0
            contributions = a.change[keep] / (len(prob) * prob[keep])
            agree(prob[keep] @ (contributions**2), second)
        for n in BUDGETS:
            threshold = success = chance = ""
            if rule in ("event", "net") and second > 0:
                success = np.clip((1 + gain / np.sqrt(second)) / 2, 0.0, 1.0)
                threshold, chance = power(n, success)
            yield {
                "design": rule,
                "draws": n,
                "expected_distinct": (1 - (1 - prob) ** n).sum(),
                "second_moment_pp2": 10000 * second,
                "variance_pp2": 10000 * max(0.0, variance),
                "se_pp": 100 * np.sqrt(max(0.0, variance) / n),
                "positive_probability": success,
                "threshold": threshold,
                "correct_sign_power": chance,
            }


def demonstration(a, task, truth):
    ids = audit.sample(a, N_DEMO, SEEDS[task])
    observed = truth[ids]
    point, lo, hi = audit.score(a, ids, observed)
    selected = [
        {
            "draw": j,
            "item_index": i,
            "positive_votes": int(a.votes[i].sum()),
            "probability": a.weights("net")[i],
            "truth": y,
            "helpful": int((a.change[i] > 0) == y),
        }
        for j, (i, y) in enumerate(zip(ids, observed, strict=True), 1)
    ]
    summary = {
        "seed": SEEDS[task],
        "draws": N_DEMO,
        "distinct": len(set(ids)),
        "helpful": sum(x["helpful"] for x in selected),
        "estimate_pp": 100 * point,
        "lower_pp": 100 * lo,
        "upper_pp": 100 * hi,
    }
    return selected, summary


def control(panel, a, fixed):
    # Conditioning on the adviser means all switches on an item point the same way.
    _, no, yes = peer_votes(panel)
    plus = (1 - panel.votes) * yes
    minus = panel.votes * no
    changes = plus - minus
    agree(abs(changes), plus + minus)
    agree(changes.mean(axis=1), a.change)
    agree((plus + minus).mean(axis=1), a.override)
    d = abs(changes).mean(axis=0)
    agree(100 * d, [float(x["override_pct"]) for x in fixed])
    agree(
        100 * (changes * (2 * panel.truth[:, None] - 1)).mean(axis=0),
        [float(x["gain_pp"]) for x in fixed],
    )
    return len(d)


def replay(out, primary, root=VOTES):
    verify(root)
    rows = {"identification": [], "designs": [], "audit_draws": [], "audit_checks": []}
    for task in TASKS:
        (panel,) = eligible(root, task, 1)
        a = audit.design(panel.votes)
        selected, demo = demonstration(a, task, panel.truth)
        # Full truth access below only for evaluation and the explicit oracle inputs.
        y = panel.truth
        accuracies = (a.votes == y[:, None]).mean(axis=0)
        gain = (a.change * (2 * y - 1)).mean()
        (base,) = [
            r
            for r in read(primary / "effects.csv")
            if r["task"] == task
            and r["analysis"] == "primary"
            and r["condition"] == "observed"
        ]
        fixed = [
            r
            for r in read(primary / "advisers.csv")
            if r["task"] == task and r["condition"] == "observed"
        ]
        nfixed = control(panel, a, fixed)
        agree(accuracies * 100, [float(x["adviser_pct"]) for x in fixed])
        agree(100 * gain, float(base["gain_pp"]))
        agree(100 * a.override.mean(), float(base["override_pct"]))
        bounds = list(identification(a, accuracies))
        for b in bounds:
            if not b["lower_pp"] - 1e-7 <= 100 * gain <= b["upper_pp"] + 1e-7:
                raise ValueError("Actual gain outside identified set")
        checks = {
            "models": a.votes.shape[1],
            "items": len(y),
            "nonzero_changes": np.count_nonzero(a.change),
            "fixed_checked": nfixed,
            "gain_pp": 100 * gain,
            "override_pct": 100 * a.override.mean(),
            "net_mass_pct": 100 * a.mass,
            **demo,
        }
        for key, vals in (
            ("identification", bounds),
            ("designs", budgets(a, gain)),
            ("audit_draws", selected),
            ("audit_checks", [checks]),
        ):
            rows[key].extend({"task": task, **r} for r in vals)
    out.mkdir(parents=True)
    for name, data in rows.items():
        write(out / f"{name}.csv", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("out", type=Path)
    opts = p.parse_args()
    replay(opts.out, opts.primary)
