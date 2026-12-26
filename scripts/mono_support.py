"""Distinguish empty cells, tied labels, and reversals of observed vote margins."""

import argparse
from pathlib import Path

import numpy as np
from committee_source import read, write
from hh_evaluate import DRAWS as BOOTS
from hh_evaluate import bootstrap
from mono_evaluate import SEED, decompose, packet, paired_votes, source
from mono_fit import DRAWS, load
from mono_fit import SEED as FIT_SEED
from mono_rules import MONOTONE, counts, design, indicators, patterns, samples
from mono_source import DOC
from replay_vote_audit import agree

BITS = indicators(MONOTONE).astype(float)
SIZES = BITS.sum(axis=1)
ODDS = {"sparse": 0.0, "quarter": 0.25, "uniform": 1.0}
STRATA = (
    "unseen",
    "tied",
    "minority_by_1",
    "minority_by_more",
    "majority_by_1",
    "majority_by_more",
)


def probabilities(d, opts, odds):
    """Exception probabilities, averaging over exact ties in training accuracy."""
    if odds == 0:
        smallest = np.where(opts, SIZES, np.inf).min(axis=1, keepdims=True)
        x = opts & (SIZES == smallest)
    else:
        x = opts * (odds**SIZES)
    constrained = (x @ BITS) / x.sum(axis=1, keepdims=True)
    free = np.where(d == 0, odds / (1 + odds), d > 0)
    return constrained, free


def support(n, d, mono, unrestricted):
    scores = d @ BITS.T
    opts = scores == scores.max(axis=1, keepdims=True)
    if (
        not np.array_equal(MONOTONE[scores.argmax(axis=1)], mono)
        or not np.array_equal(indicators(unrestricted), d > 0)
        or (abs(d) > n).any()
        or ((d - n) % 2).any()
    ):
        raise ValueError("Incompatible audit counts")
    m = indicators(mono)
    a = d > 0
    shared = np.where(d == 0, m, a)
    predictions = {
        "monotone": m.mean(axis=0),
        "unrestricted": a.mean(axis=0),
        "completed": shared.mean(axis=0),
        "margin_two": (d >= 2).mean(axis=0),
        "count_two": ((n >= 2) & a).mean(axis=0),
    }
    for name, odds in ODDS.items():
        x, y = probabilities(d, opts, odds)
        predictions[name + "_monotone"] = x.mean(axis=0)
        predictions[name + "_free"] = y.mean(axis=0)
    changed = a != m
    direction = np.where(d > 0, -1, 1)
    terms = [n == 0, (d == 0) & (n > 0), d == 1, d > 1, d == -1, d < -1]
    selected = np.stack([changed & test for test in terms])
    if not np.array_equal(selected.sum(axis=0), changed):
        raise ArithmeticError("Missing disagreements")
    gain = (direction * selected).mean(axis=1)
    spent = (abs(d) * selected).mean(axis=1)
    agree(gain.sum(axis=0), predictions["monotone"] - predictions["unrestricted"])
    agree(gain[:2].sum(axis=0), predictions["completed"] - predictions["unrestricted"])
    agree(spent.sum(), (np.maximum(d, 0).sum(axis=1) - scores.max(axis=1)).mean())
    return predictions, gain, spent


def breakdown(gain, spent, mass, correct):
    """Split accuracy changes into edits, recoveries and harms on new pairs."""
    contributions = {}
    for tag, subset in (("one", slice(0, 5)), ("two", slice(5, 15))):
        for i, label in enumerate(STRATA):
            q = gain[i, subset]
            gap = q @ correct[subset]
            flips = abs(q) @ mass[subset]
            if abs(gap) > flips + 1e-10:
                raise ArithmeticError("Excess corrections")
            contributions[tag, label] = np.array(
                [
                    abs(q).sum(),
                    spent[i, subset].sum(),
                    flips,
                    (flips + gap) / 2,
                    (flips - gap) / 2,
                    gap,
                ]
            )
    return contributions


def intervals(results, groups):
    tests = [
        ("monotone", "unrestricted"),
        ("completed", "unrestricted"),
        ("monotone", "completed"),
        ("monotone", "margin_two"),
        ("monotone", "count_two"),
        *[(o + "_monotone", o + "_free") for o in ODDS],
    ]
    deltas = {f"{a} vs {b}": results[a] - results[b] for a, b in tests}
    deltas["strict minus unresolved"] = (results["monotone"] - results["completed"]) - (
        results["completed"] - results["unrestricted"]
    )
    matrix = np.column_stack(list(deltas.values()))
    lo, hi = bootstrap(matrix, groups, SEED)
    return [
        {
            "difference": name,
            "estimate_pp": matrix[:, i].mean(),
            "lower": lo[i],
            "upper": hi[i],
            "groups": len(set(groups)),
            "draws": BOOTS,
            "seed": SEED,
        }
        for i, name in enumerate(deltas)
    ]


def run(raw, out):
    idx, _, v, y, _, teams, _ = source()
    _, _, pv, target = load(DOC / "votes", "pilot")
    pilot = pv[:, :, 1] - pv[:, :, 0]
    votes = paired_votes(v, y)
    frozen = packet(raw, only=25)[25]
    effects = {}
    parts = {}
    for j, team in enumerate(teams):
        pat, sign = design(pilot[:, team], 2 * target - 1)
        ids = samples(len(pat), 100, DRAWS, np.random.default_rng([FIT_SEED, j]))[
            :, :25
        ]
        d = counts(pat, sign, ids)
        n = counts(pat, np.ones_like(sign), ids)
        pred, gain, spent = support(n, d, frozen[j, 0], frozen[j, 1])
        x = votes[:, :, team]
        base, g = decompose(x)
        code, _ = patterns(x)
        prob = np.bincount(code.ravel(), minlength=16)[1:] * (100 / code.size)
        for name, frac in pred.items():
            effects.setdefault(name, np.zeros(len(y)))[:] += (base + g @ frac) / len(
                teams
            )
        for key, value in breakdown(gain, spent, prob, g.mean(axis=0)).items():
            parts.setdefault(key, np.zeros_like(value))[:] += value / len(teams)
    scores = {k: v.mean() for k, v in effects.items()}
    check = read(DOC / "results/cases.csv")
    for k in ("monotone", "unrestricted"):
        agree(effects[k], [float(r[k]) for r in check])
    agree(
        sum(r[-1] for r in parts.values()), scores["monotone"] - scores["unrestricted"]
    )
    aggregates = {("either", s): parts["one", s] + parts["two", s] for s in STRATA}
    rows = []
    for (size, stratum), row in (parts | aggregates).items():
        rows.append(
            {
                "minority_size": size,
                "pilot_result": stratum,
                "changed_patterns": row[0],
                "pilot_correct_sacrificed": row[1],
                "flips_pct": row[2],
                "recoveries_pct": row[3],
                "harms_pct": row[4],
                "net_pp": row[5],
            }
        )
    split = intervals(effects, [r["group"] for r in idx])
    out.mkdir(parents=True)
    write(out / "changes.csv", rows)
    write(
        out / "scores.csv",
        ({"method": label, "agreement_pct": v} for label, v in scores.items()),
    )
    write(out / "intervals.csv", split)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("masks", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.masks, args.out)
