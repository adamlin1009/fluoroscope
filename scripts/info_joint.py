"""Resample pilot and evaluation posts, refitting the vote and the local bound."""

import argparse
from pathlib import Path

import numpy as np
from committee_source import write
from info_fit import MEMBER, B, distribution, frame, frozen
from info_math import (
    BUDGET,
    DOC,
    ceilings,
    design,
    law,
    local_actions,
    outcomes,
    same,
    totals,
)
from mono_joint import sample_positions

SEED = 97103
DRAWS = 128
RESAMPLES = 500


def refit(code, sign, rng, draws=DRAWS):
    """Uniform samples of eligible positions. Copies of one post stay distinct."""
    if code.shape != sign.shape or code.ndim != 2 or draws < 1:
        raise ValueError("Incompatible refit inputs")
    t, n = code.shape
    eligible = code > 0
    sizes = eligible.sum(axis=1)
    if sizes.min() < BUDGET:
        raise ValueError("A team has too few disagreements for this sensitivity")
    slots = sample_positions(sizes, rng, k=BUDGET, reps=draws)
    team, at = np.nonzero(eligible)
    positions = np.zeros((t, n), dtype=int)
    positions[team, np.arange(len(at)) - (sizes.cumsum() - sizes)[team]] = at
    r = np.arange(t)[:, None, None]
    pos = positions[r, slots]
    pattern = code[r, pos] - 1
    if pattern.min() < 0 or pattern.max() >= 15:
        raise ValueError("Bad minority pattern")
    offset = 15 * np.arange(t * draws).reshape(t, draws, 1)
    d = np.bincount(
        (pattern + offset).ravel(),
        weights=sign[r, pos].ravel(),
        minlength=t * draws * 15,
    ).reshape(-1, 15)
    a = distribution(d) @ B
    gain = d @ MEMBER.T
    best = gain == gain.max(axis=1, keepdims=True)
    single = (best @ MEMBER) / best.sum(axis=1, keepdims=True)
    result = {}
    for k, v in (("weighted", a), ("single", single)):
        result[k] = v.reshape(t, draws, 15).mean(axis=1)
    return result


def joint(code, sign, gains, maps, rng, replicates=RESAMPLES, draws=DRAWS):
    if gains.shape[1:] != (len(code), 15) or replicates < 1:
        raise ValueError("Misaligned pilot and evaluation")
    pilots = rng.integers(code.shape[1], size=(replicates, code.shape[1]))
    evals = rng.integers(len(gains), size=(replicates, len(gains)))
    f = np.asarray([np.bincount(i, minlength=len(gains)) for i in evals]) / len(gains)
    g = (f @ gains.reshape(len(gains), -1)).reshape(replicates, len(code), 15)
    result = []
    for j, idx in enumerate(pilots):
        cd = code[:, idx]
        sg = sign[:, idx]
        n, w = totals(cd, sg)
        q = law(n, w, len(idx))
        bounds = ceilings(g[j], q)
        fit = refit(cd, sg, rng, draws)
        fit.update(local_actions(q, *maps))
        values = {k: (v * g[j]).sum(axis=1).mean() for k, v in fit.items()}
        same(
            values["weighted"], np.einsum("tp,tp->", fit["weighted"], g[j]) / len(code)
        )
        values.update(bounds)
        best = values.pop("weighted")
        result.append(
            {
                "replicate": j,
                "min_eligible": n.sum(axis=1).min(),
                "vs_majority": best,
                **{"vs_" + name: best - v for name, v in values.items()},
            }
        )
    return result


def run(out):
    _, names, v, target = frame(DOC / "votes", "pilot")
    _, order, x, y = frame(DOC / "votes", "evaluation")
    if names != order:
        raise ValueError("Inconsistent teams")
    panels, maps, _ = frozen(DOC / "prior", names)
    code, sign = design(v, target, panels)
    _, _, gain = outcomes(x, y, panels)
    rows = joint(code, sign, gain, maps, np.random.default_rng(SEED))
    quantiles = []
    for key in rows[0]:
        if key.startswith("vs_"):
            v = [r[key] for r in rows]
            lo, mid, hi = np.quantile(v, [0.025, 0.5, 0.975])
            quantiles.append(
                {
                    "comparator": key.removeprefix("vs_"),
                    "joint_low": lo,
                    "median": mid,
                    "joint_high": hi,
                    "seed": SEED,
                    "replicates": RESAMPLES,
                    "draws_per_team": DRAWS,
                    "min_eligible": min(r["min_eligible"] for r in rows),
                }
            )
    out.mkdir(parents=True)
    write(out / "draws.csv", rows)
    write(out / "joint.csv", quantiles)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
