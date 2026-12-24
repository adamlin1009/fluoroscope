"""Replay layout effects using the compact trial file and regenerated metadata.

Rank cells use 384 assignment pairs each. Row and column flips each use 1,536
edges per condition. Orbit counts use 768 groups of four physical layouts.
Divide each denominator by three for by_cue.csv. All effects are fractions.
"""

import argparse
import csv
import math
from itertools import product
from pathlib import Path

import numpy as np
from layout_inputs import CUES, LAYOUTS, rows

VOCAB = {"qwen": 151936, "gemma": 256000, "llama": 128256}
RANKS = tuple(
    f"rank_{row}_{side}"
    for row, side in product(("first", "second"), ("left", "right"))
)


def _load(path, prompts):
    expected = {r["request_id"] for r in prompts}
    scores = {model: {} for model in LAYOUTS}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            model, key = row["model"], row["request_id"]
            if model not in scores or key not in expected or key in scores[model]:
                raise ValueError("Unexpected model, request or duplicate trial")
            y, n = float(row["logp_yes"]), float(row["logp_no"])
            top = int(row["top_token"])
            yes, no = LAYOUTS[model].answers
            if (
                not math.isfinite(y)
                or not math.isfinite(n)
                or max(y, n) > 0
                or not 0 <= top < VOCAB[model]
                or (top == yes and y < n)
                or (top == no and y > n)
            ):
                raise ValueError("Invalid layout score or top token")
            scores[model][key] = y - n, top not in (yes, no)
    if any(records.keys() != expected for records in scores.values()):
        raise ValueError("Incomplete layout trials")
    return scores


def _draws(prompts):
    labels = {p["case"]: (p["named"], p["target"]) for p in prompts}
    cases = sorted(labels)
    strata = np.array(
        [
            [i for i, case in enumerate(cases) if labels[case] == label]
            for label in sorted(set(labels.values()))
        ]
    )
    picks = np.random.default_rng(107).integers(16, size=(10000, 4, 16))
    return strata[np.arange(4)[None, :, None], picks].reshape(10000, 64)


def _position(p):
    # Conflict column index 0 places the claimant's win on the left. Reversing
    # this axis exchanges physical columns and preserves benchmark assignment.
    left = p["w" + p["order"][0]]
    conflict = p["w0"] != p["w1"]
    return (
        p["case"],
        CUES.index(p["cue"]),
        p["w0"],
        p["assignment"],
        p["first"] != p["named"],
        left != p["named"] if conflict else p["order"] == "10",
    )


def _summaries(panel, scores, conflict):
    # Family, cue, winners, assignment, row position, column position.
    shape = (64, 3, 2, 2, 2, 2)
    margin, off = zip(*(scores[p["request_id"]] for p in panel), strict=True)
    margin = np.asarray(margin).reshape(shape)
    truth = np.array([p["truth"] == "YES" for p in panel]).reshape(shape)
    yes = margin > 0
    correct = yes == truth
    all_correct = correct.all(axis=(-2, -1))
    all_wrong = (~correct).all(axis=(-2, -1))
    events = {
        "row_flips": yes[..., 0, :] != yes[..., 1, :],
        "column_flips": yes[..., 0] != yes[..., 1],
        "false_approvals": yes & ~truth,
        "true_rejections": ~yes & truth,
        "off_choice": np.asarray(off).reshape(shape),
        "ties": margin == 0,
        "any_flip": ~(all_correct | all_wrong),
        "all_correct": all_correct,
        "all_wrong": all_wrong,
    }
    ranks = {}
    if conflict:
        # The two assignments have opposite truths for every unchanged grid.
        diff = np.where(truth, margin, -margin).sum(axis=3)
        events["rank_ties"] = diff == 0
        credit = (1 + np.sign(diff)) / 2
        for i, name in enumerate(RANKS):
            ranks[name] = credit[..., i // 2, i % 2]

    def count(index):
        values = {name: int(v[:, index].sum()) for name, v in events.items()}
        for name in RANKS:
            values[name] = ranks[name][:, index].mean() if conflict else ""
        values.setdefault("rank_ties", "")
        return values

    measures = {
        "row_flip": events["row_flips"],
        "column_flip": events["column_flips"],
        "accuracy": correct,
        "any_flip": events["any_flip"],
    }
    family = {
        name: v.reshape(64, -1).mean(axis=1)
        for name, v in {**ranks, **measures}.items()
    }
    return count(slice(None)), [count(i) for i in range(len(CUES))], family


def _effects(model, groups, draws):
    conflict = groups["conflict"]
    fl, fr, sl, sr = (conflict[k] for k in RANKS)
    values = {
        "interaction": (fl - fr) - (sl - sr),
        "first_difference": fl - fr,
        **{k: conflict[k] for k in RANKS},
    }
    for group, stats in groups.items():
        for k in ("row_flip", "column_flip", "accuracy", "any_flip"):
            values[f"{group}_{k}"] = stats[k]
    values["any_flip_difference"] = (
        conflict["any_flip"] - groups["agreement"]["any_flip"]
    )
    for name, x in values.items():
        low, high = np.quantile(x[draws].mean(axis=1), [0.025, 0.975], method="linear")
        yield {
            "model": model,
            "metric": name,
            "mean": x.mean(),
            "lower": low,
            "upper": high,
        }


def analyze(trials: Path, out: Path) -> None:
    prompts = rows()
    scores = _load(trials, prompts)
    draws = _draws(prompts)
    panels = {
        condition: sorted(
            (p for p in prompts if (p["w0"] != p["w1"]) == (condition == "conflict")),
            key=_position,
        )
        for condition in ("conflict", "agreement")
    }
    counts, by_cue, effects = [], [], []
    for model, records in scores.items():
        groups = {}
        for condition, panel in panels.items():
            totals, cues, groups[condition] = _summaries(
                panel, records, condition == "conflict"
            )
            key = {"model": model, "condition": condition}
            counts.append({**key, **totals})
            for cue, result in zip(CUES, cues, strict=True):
                by_cue.append({**key, "cue": cue, **result})
        effects.extend(_effects(model, groups, draws))
    out.mkdir(exist_ok=True, parents=True)
    primary = [
        "row_flips",
        "column_flips",
        "false_approvals",
        "true_rejections",
        *RANKS,
    ]
    fields = [
        *primary,
        "off_choice",
        "ties",
        "rank_ties",
        "any_flip",
        "all_correct",
        "all_wrong",
    ]
    for name, data, columns in [
        ("counts", counts, ["model", "condition", *fields]),
        ("by_cue", by_cue, ["model", "condition", "cue", *fields]),
        ("effects", effects, list(effects[0])),
    ]:
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.trials, args.out)
