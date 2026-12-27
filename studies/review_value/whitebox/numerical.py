"""Post-score FP32 sensitivity. Uses the existing archive and private validation only."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import probes, score, verify
from .worker import digest, require, save

# Confidence includes four summaries of twelve slot-level features and three
# source-level flags. Never infer the intended positions from a test outcome.
MASS = [8, 20, 32, 44]


def summaries(x):
    return np.column_stack((x.mean(1), x.min(1), x.max(1), x.std(1)))


def changed(conf, mass):
    require(conf.shape == (len(mass), 51) and mass.shape[1] == 3, "Wrong feature layout")
    np.testing.assert_allclose(conf[:, MASS], summaries(mass), atol=1e-14, rtol=0)
    clipped = conf.copy()
    clipped[:, MASS] = summaries(np.clip(mass, 0, 1))
    return {"clamp": clipped, "drop": np.delete(conf, MASS, axis=1)}


def counts(high, slots):
    return dict(
        prefixes=int(high.sum()),
        logical_slots=int(high[slots].sum()),
        sources=int(high[slots].any(axis=1).sum()),
    )


def check(replay_dir, validation, folder):
    verify.verify(folder)
    receipt = json.loads((folder / "receipts.json").read_bytes())
    require(
        digest(validation) == receipt["validation"]
        and digest(replay_dir / "verified.json") == receipt["verified"],
        "Wrong verification identity",
    )
    data, cases, notes = score.replay(replay_dir)
    with np.load(validation, allow_pickle=False) as archive:
        for key in ("train", "groups", "active", "corpus"):
            np.testing.assert_array_equal(data[key], archive[key])
        target = archive["error"]
    slots = np.array([sorted(c["slots"]) for c in cases if "slots" in c], dtype=int)
    votes = np.array(
        [
            [c["votes"][j] for j in sorted(range(3), key=lambda t: (c["slots"][t], c["votes"][t]))]
            for c in cases
            if "slots" in c
        ]
    )
    raw = []
    for i, h in enumerate(notes["blocks"]):
        path = replay_dir / f"block-{i:03}.npz"
        require(digest(path) == h, "Unexpected block")
        with np.load(path, allow_pickle=False) as z:
            raw.append(z["score"])
    no, yes, total, _, maximum = np.concatenate(raw).astype(float).T
    mass = np.exp(np.logaddexp(no, yes) - total)
    selected = np.exp(np.where(votes == 1, yes[slots], no[slots]) - total[slots])
    binary = expit((yes[slots] - no[slots]) * (2 * votes - 1))

    def invalid(p):
        return int(np.count_nonzero(~np.isfinite(p) | (p < 0) | (p > 1)))

    out = dict(
        post_score=True,
        above_one=counts(mass > 1, slots),
        above_one_by_more_than_one_ppm=counts(mass > 1 + 1e-6, slots),
        above_one_by_more_than_two_ppm=counts(mass > 1 + 2e-6, slots),
        minimum=float(mass.min()),
        maximum=float(mass.max()),
        std=float(mass.std()),
        invalid_selected_slots=invalid(selected),
        invalid_max_slots=invalid(maximum[slots]),
        invalid_restricted_slots=invalid(binary),
        comparisons={},
    )
    for name, block in changed(data["blocks"]["confidence"], mass[slots]).items():
        variant = dict(data, blocks=dict(data["blocks"], confidence=block))
        report, predictions = probes.evaluate(variant, target)
        checks = score.recount(report, predictions, variant, target)
        out["comparisons"][name] = dict(
            checks=checks, unanimous=[r for r in report["rows"] if r["stratum"] == "unanimous"]
        )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("replay_dir", type=Path)
    cli.add_argument("validation", type=Path)
    cli.add_argument("--results", type=Path, default=verify.HERE / "results")
    cli.add_argument("--out", type=Path, default=verify.HERE / "results/numerical.json")
    args = cli.parse_args()
    result = check(args.replay_dir, args.validation, args.results)
    save(args.out, json.dumps(result, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")
    print({k: v for k, v in result.items() if k != "comparisons"})
    for name, val in result["comparisons"].items():
        pooled = next(r for r in val["unanimous"] if r["corpus"] == "mean")
        print(name, pooled["gains"]["final_vs_confidence"], pooled["gains"]["final_vs_prompt"])
