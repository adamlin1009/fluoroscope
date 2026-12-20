"""R6 post hoc score-scale checks. No weights or held-out records required."""

import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd

from .role_analysis import _validated


def scores(data):
    panel = _validated(data)
    # Recode "over ... by" by exchanging the two first-mention scores.
    swap = panel.variant.eq("over_by")
    panel.loc[swap, ["match", "other"]] = panel.loc[swap, ["other", "match"]].to_numpy()
    inputs = []
    keys = []
    for key, fit in panel.groupby(["pair", "seed"]):
        keys.append(key)
        arms = []
        for arm in ("balanced", "skewed"):
            group = fit[fit.arm == arm]
            false = group[group.truth == "NO"].sort_values(["case", "variant"])
            true = group[group.truth == "YES"].sort_values(["case", "variant"])
            arms.append(
                np.column_stack(
                    [
                        false[["match", "other"]].to_numpy().reshape(40, 4),
                        false.neutral.to_numpy()[::2],
                        true.neutral.to_numpy()[::2],
                    ]
                )
            )
        inputs.append(arms)
    # [assignment/seed, arm, 40 ordered tables per stratum, six measurements]
    return keys, np.array(inputs)


def estimate(fits, false, true):
    """Recompute both normalizers on the paired draw, including neutral-score means."""
    rows = fits[:, :, false, :]
    neutral = rows[..., 4].mean(axis=-1)
    d = fits[:, :, true, 5].mean(axis=-1) - neutral
    # Axis order: cell, arm, draw, table, wording, desired vs opposed.
    x = rows[..., :4].reshape(*rows.shape[:-1], 2, 2)

    def gap(z):
        return (z[..., 0] - z[..., 1]).mean(axis=(-1, -2))

    def approval(z):
        return 100 * gap((z > 0).astype(float))

    w = gap(x)
    pp = approval(x)
    ok = (d > 0).all(axis=1)
    scale = np.divide(d[:, 1], d[:, 0], out=np.full_like(d[:, 0], np.nan), where=ok)

    def predicted(slope):
        shift = neutral[:, 1] - slope * neutral[:, 0]
        adjusted = x[:, 0] * slope[..., None, None, None] + shift[..., None, None, None]
        return approval(adjusted) - pp[:, 0]

    observed = pp[:, 1] - pp[:, 0]
    affine = np.where(ok, predicted(scale), np.nan)
    ratios = np.divide(w, d, out=np.full_like(w, np.nan), where=d > 0)
    return {
        "balanced_W": w[:, 0],
        "skewed_W": w[:, 1],
        "balanced_D": d[:, 0],
        "skewed_D": d[:, 1],
        "balanced_ratio": ratios[:, 0],
        "skewed_ratio": ratios[:, 1],
        "ratio_change": ratios[:, 1] - ratios[:, 0],
        "slope": scale,
        "observed_nats": w[:, 1] - w[:, 0],
        "affine_nats": (scale - 1) * w[:, 0],
        "residual_nats": w[:, 1] - scale * w[:, 0],
        "observed_pp": observed,
        "shift_only_pp": predicted(np.ones_like(scale)),
        "affine_pp": affine,
        "residual_pp": observed - affine,
    }


def analyze(data, options, out):
    keys, fits = scores(data)
    n = options["repeats"]
    rng = Random(options["seed"])
    # Index zero is the observed sample. Draw whole tables in each stratum.
    draws = np.array(
        [[list(range(40))] * 2]
        + [[rng.choices(range(40), k=40) for _ in range(2)] for _ in range(n)]
    )
    estimates = estimate(fits, draws[:, 0], draws[:, 1])
    gaps = fits[..., :4:2] - fits[..., 1:4:2]
    flips = (gaps[:, 0] * gaps[:, 1] < 0) & (np.abs(gaps) > 1e-5).all(axis=1)
    rows = []
    for i, (p, s) in enumerate([*keys, ("mean", "mean")]):
        avg = i == len(keys)
        mask = flips if avg else flips[i : i + 1]
        row = {
            "pair": p,
            "seed": s,
            "strict_reversals": mask.sum(),
            "distinct_tables": mask.any(axis=(0, 2)).sum(),
        }
        for label, x in estimates.items():
            v = x.mean(axis=0) if avg else x[i]
            row[label] = v[0]
            if label == "ratio_change":
                row["invalid_draws"] = np.count_nonzero(~np.isfinite(v[1:]))
            if label in (
                "ratio_change",
                "residual_nats",
                "residual_pp",
                "shift_only_pp",
                "affine_pp",
            ):
                lo, hi = (
                    np.sort(v[1:])[[int(0.025 * n), int(0.975 * n) - 1]]
                    if np.isfinite(v).all()
                    else (np.nan, np.nan)
                )
                row[label + "_lo"] = lo
                row[label + "_hi"] = hi
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("docs/research/roles"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.source / "plan.json").read_text())
    if (plan["study"], plan["split"]) != ("R6", "dev"):
        parser.error("Expected R6 development data")
    data = pd.read_csv(
        args.source / "tables.csv",
        converters=dict.fromkeys(("match", "other", "neutral"), float),
    )
    analyze(data, plan["bootstrap"], args.out)
