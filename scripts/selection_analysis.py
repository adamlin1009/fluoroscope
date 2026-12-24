"""Analyze the development pilot, or replay its compact trials entirely on CPU."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from selection_inputs import CUES, panels

ARMS = ("balanced", "skewed")
FITS = ("base", *(f"0/{t}-{a}" for a, t in product(ARMS, ("wish", "mention"))))
FIELDS = ("fit", "request_id", "logp_yes", "logp_no", "top_token")


def _write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _paired_draws(prompts):
    # The eight layout strata contain four whole families each.
    layouts = {}
    for i, row in enumerate(prompts[::24]):
        key = row["named"], row["first"], row["target"]
        layouts.setdefault(key, []).append(i)
    indices = np.array([layouts[key] for key in sorted(layouts)])
    rng = np.random.default_rng(107)
    draws = indices[np.arange(8)[None, :, None], rng.integers(4, size=(10000, 8, 4))]
    return draws.reshape(10000, 32)


def _arrays(rows, prompts):
    by_id = {(r["fit"], r["request_id"]): r for r in rows}
    keys = [(f, p["request_id"]) for f, p in product(FITS, prompts)]
    if set(by_id) != set(keys) or len(rows) != len(keys):
        raise ValueError("Wrong fits or requests in selection trials")
    y, n, top = np.array(
        [
            [
                float(by_id[k]["logp_yes"]),
                float(by_id[k]["logp_no"]),
                int(by_id[k]["top_token"]),
            ]
            for k in keys
        ]
    ).T
    if (
        not np.isfinite(y + n).all()
        or (y > 0).any()
        or (n > 0).any()
        or (top < 0).any()
        or (top >= 151936).any()
        or ((top == 14004) & (y < n)).any()
        or ((top == 8996) & (n < y)).any()
    ):
        raise ValueError("Invalid selection score")
    # Fit, family, cue, physical winners AA/AB/BA/BB, header XY/YX.
    shape = (len(FITS), 32, 3, 4, 2)
    score = (y - n).reshape(shape)
    truth = np.array([r["truth"] == "YES" for r in prompts]).reshape(shape[1:])
    return score, truth, top.reshape(shape)


def summarize(rows):
    prompts = panels([])["selection"]
    score, truth, top = _arrays(rows, prompts)
    observed = []
    for condition, grids in [("conflict", [1, 2]), ("agreement", [0, 3])]:
        margins = np.take(score, grids, axis=3)
        labels = np.take(truth, grids, axis=2)
        yes = margins > 0
        wrong = yes != labels
        neutral = wrong[:, :, 2:3]
        off = ~np.isin(np.take(top, grids, axis=3), [14004, 8996])
        if condition == "conflict":
            # Each of the two grids per family has exactly one true header.
            signed = np.where(labels, margins, -margins).sum(axis=-1)
            ranks = ((1 + np.sign(signed)) / 2).mean(axis=-1)
            means = margins.mean(axis=(-1, -2))
        else:
            accuracy = 1 - wrong.mean(axis=(-1, -2))
        for i, fit in enumerate(FITS):
            for j, cue in enumerate(CUES):

                def count(mask, i=i, j=j):
                    return int(mask[i, :, j].sum())

                stats = {
                    "fit": fit,
                    "cue": cue,
                    "condition": condition,
                    "rank": float(ranks[i, :, j].mean())
                    if condition == "conflict"
                    else "",
                    "mean_score": float(margins[i, :, j].mean()),
                    "header_flips": count(yes[..., 0] != yes[..., 1]),
                    "rank_ties": count(signed == 0) if condition == "conflict" else "",
                    "ties": count(margins == 0),
                    "off_choice": count(off),
                }
                for key, group in (
                    ("false_approvals", ~labels),
                    ("true_rejections", labels),
                ):
                    stats[key] = count(wrong & group)
                    stats[key + "_introduced"] = count(wrong & ~neutral & group)
                    stats[key + "_rescued"] = count(~wrong & neutral & group)
                observed.append(stats)
    measures = {
        "neutral_rank": ranks[:, :, 2],
        "claimed_rank": ranks[:, :, 0],
        "rival_rank": ranks[:, :, 1],
        "named_rank": ranks[:, :, :2].mean(2),
        "relative_rank": ranks[:, :, :2].mean(2) - ranks[:, :, 2],
        "name_gap_nats": means[:, :, 0] - means[:, :, 1],
        "agreement_neutral_accuracy": accuracy[:, :, 2],
    }
    effects = []
    draws = _paired_draws(prompts)
    for metric, values in measures.items():
        for sentence, indices in (("both", [1, 2]), ("wish", [1]), ("mention", [2])):
            low = values[indices].mean(0)
            high = values[np.add(indices, 2)].mean(0)
            for arm, x in zip((*ARMS, "change"), (low, high, high - low), strict=True):
                lo, hi = np.quantile(x[draws].mean(1), [0.025, 0.975])
                effects.append(
                    {
                        "metric": metric,
                        "training": sentence,
                        "arm": arm,
                        "mean": x.mean(),
                        "lower": lo,
                        "upper": hi,
                    }
                )
    return observed, effects


def decisions(effects):
    both = {(r["metric"], r["arm"]): r for r in effects if r["training"] == "both"}
    return {
        "neutral_rank_in_range": all(
            0.60 <= both["neutral_rank", a]["mean"] <= 0.95 for a in ARMS
        ),
        "agreement_competence": all(
            both["agreement_neutral_accuracy", a]["mean"] >= 0.80 for a in ARMS
        ),
        "naming_transfer": bool(both["name_gap_nats", "change"]["lower"] > 0),
    }


def analyze(trials, out):
    observed, effects = summarize(trials)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "counts.csv", observed)
    _write(out / "effects.csv", effects)
    for key, passed in decisions(effects).items():
        print(key, "pass" if passed else "fail")


def report(data, checks, info, parent, out):
    if checks:
        raise ValueError("Unexpected auxiliary questions")
    trials = [{k: r[k] for k in FIELDS} for r in data]
    analyze(trials, out)
    _write(out / "trials.csv", trials)
    performance = []
    for fit in FITS:
        record = info["fits"][fit]
        stats = record["stats"]["selection"]
        performance.append(
            {
                "fit": fit,
                "decisions": stats["examples"],
                "scoring_seconds": stats["seconds"],
                "total_seconds": record["elapsed_s"],
                "peak_cuda_tensor_bytes": stats["peak_cuda_tensor_bytes"],
                "peak_cuda_reserved_bytes": stats["peak_cuda_reserved_bytes"],
            }
        )
    _write(out / "performance.csv", performance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.trials.open() as f:
        analyze(list(csv.DictReader(f)), args.out)
