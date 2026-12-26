"""Outcome-blind review questions, answered retrospectively on frozen Qwen scores."""

import argparse
import csv
from itertools import product
from pathlib import Path

import calibration_analysis as study
import calibration_intervals as primary
import numpy as np
import replay_calibration as replay
from placement_calibration import fit_parameters
from transfer_uncertainty import resample

GROUPS = {"adapters": slice(1, None), "base": slice(0, 1)}
SIZE_SEED = 97701
REPS = 1000


def data():
    prompts, records, _ = replay.verify_files(replay.PUBLIC)
    if set(records) != {*study.FITS, "screen"}:
        raise ValueError(
            "Expected Qwen records and the separately verified eligibility screen"
        )
    del records["screen"]
    raw = study.margins(prompts, records)
    panels = study.sources()
    original = [study.apply_source(raw, fit_parameters(p)) for p in panels]
    effects = [study.advantage(v) for v in original]
    replay.verify_estimate(prompts, records, panels, effects)
    with (study.DOC / "results/contrasts.csv").open() as f:
        actual = {
            (r["contrast"], r["group"]): float(r["mean_pp"]) for r in csv.DictReader(f)
        }
    summaries = primary.table([x[1:] for x in effects]).mean(axis=0)
    for i, k in enumerate(primary.CONTRASTS):
        for j, label in enumerate(primary.LABELS):
            if abs(actual[k, label] - summaries[i, j]) > 1e-10:
                raise ArithmeticError("The original contrast was not reproduced")
    return raw, panels, original


def separation(lo, hi):
    """Minima/maxima with two classes on the last axis and no missing labels."""
    if lo.shape != hi.shape or lo.shape[-1] != 2 or (lo > hi).any():
        raise ValueError("Expected ranges of both classes")
    spread = np.maximum(lo[..., 1] - hi[..., 0], lo[..., 0] - hi[..., 1])
    constant = lo.min(axis=-1) == hi.max(axis=-1)
    return np.stack([spread > 0, (spread == 0) & ~constant, constant], axis=-1)


def fewest_errors(x):
    """Best of both threshold directions, including always predicting one class."""
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("Expected paired margins")
    a, b = (np.sort(col) for col in x.T)
    edges = np.unique(x)
    balance = np.searchsorted(a, edges, side="right") - np.searchsorted(
        b, edges, side="right"
    )
    return int(len(x) - np.max(abs(balance)))


def source_diagnostics(raw, panels):
    for source, panel in zip(study.SOURCES, panels, strict=True):
        coeff, bias = fit_parameters(panel)
        for i, fit in enumerate(study.FITS):
            for j, opening in enumerate(study.SOURCE_CUES):
                x = panel[i, :, :, j].reshape(-1, 2)
                if j == 4:
                    target = raw[i, ..., 4, :].reshape(-1, 2)
                else:
                    frame = j // 2
                    # Include both wordings mapped to this original calibration.
                    target = raw[
                        i, 120 * frame : 120 * (frame + 1), :, :, j % 2 : 4 : 2, :
                    ].reshape(-1, 2)
                lo, hi = x.min(axis=0), x.max(axis=0)
                sep, quasi, const = separation(lo, hi)
                outside = (target < lo.min()) | (target > hi.max())
                conditional = (target < lo) | (target > hi)
                yield {
                    "source": source,
                    "fit": fit,
                    "opening": opening,
                    "observations": x.size,
                    "strict": int(sep),
                    "quasi": int(quasi),
                    "constant": int(const),
                    "raw_errors": int((x[:, 0] > 0).sum() + (x[:, 1] <= 0).sum()),
                    "best_cut_errors": fewest_errors(x),
                    "max_no": hi[0],
                    "min_yes": lo[1],
                    "min_no": lo[0],
                    "max_yes": hi[1],
                    "slope": coeff[i, j],
                    "intercept": bias[i, j],
                    "slope_times_sd": coeff[i, j] * x.std(),
                    "target_scores": target.size,
                    "outside_pct": 100 * outside.mean(),
                    "outside_given_truth_pct": 100 * conditional.mean(),
                    "abs_log_odds_above_hint_pct": 100
                    * (np.abs(coeff[i, j] * target + bias[i, j]) > np.log(3)).mean(),
                }


def boot_separation(panels, reps=primary.DRAWS):
    # Collapse the two repeated gaps within a family only after taking
    # per-class extrema. Preserve repeated displays in the other source.
    ranges = [(x.min(axis=2), x.max(axis=2)) for x in panels]
    rng = np.random.default_rng(primary.SEED)
    tallies = np.zeros((2, 25, 5, 3), dtype=int)
    tested = np.zeros(25, dtype=int)
    for _ in range(reps):
        blocks, m, p = resample(rng)
        primary.target_sample(rng)  # preserve the complete primary RNG sequence
        chosen = np.unique(blocks)
        fits = 1 + (4 * chosen[:, None] + np.arange(4)).ravel()
        tested[fits] += 1
        for i, ((low, high), ids) in enumerate(zip(ranges, (m, p), strict=True)):
            mins = low[:, ids].min(axis=1)
            maxs = high[:, ids].max(axis=1)
            tallies[i, fits] += separation(mins[fits], maxs[fits])
    for i, src in enumerate(study.SOURCES):
        for j in range(1, 25):
            for k, cue in enumerate(study.SOURCE_CUES):
                a, b, c = tallies[i, j, k]
                yield {
                    "source": src,
                    "fit": study.FITS[j],
                    "opening": cue,
                    "resamples": reps,
                    "seed": primary.SEED,
                    "tested": tested[j],
                    "strict": a,
                    "quasi": b,
                    "constant": c,
                }


def scaled_fit(panel, lam, standardized):
    """Penalize the coefficient in the requested units without penalizing the offset."""
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("Positive penalty required")
    if standardized:
        center = panel.mean(axis=(1, 2, 4), keepdims=True)
        sd = panel.std(axis=(1, 2, 4), keepdims=True)
        scale = np.where(sd == 0, 1.0, sd) * np.sqrt(lam)
    else:
        shape = (len(panel), 1, 1, 5, 1)
        center, scale = np.zeros(shape), np.full(shape, np.sqrt(lam))
    a, b = fit_parameters((panel - center) / scale)
    slope = a / scale[:, 0, 0, :, 0]
    return slope, b - slope * center[:, 0, 0, :, 0]


def penalties(raw, panels):
    for std, lb in product([False, True], [0.1, 1, 10]):
        vs = [study.apply_source(raw, scaled_fit(x, lb, std)) for x in panels]
        for group, sel in GROUPS.items():
            m, p = (study.advantage(z[sel]).mean(axis=(0, 1, 2, 3)) for z in vs)
            yield {
                "scale": "standardized" if std else "raw",
                "lambda": lb,
                "group": group,
                "measurement_A_pp": m.mean(),
                "synthetic_A_pp": p.mean(),
                "C_pp": (m - p).mean(),
                "original_C_pp": m[0] - p[0],
                "paraphrase_C_pp": m[1] - p[1],
            }


def subsamples(raw, panels, original, reps=REPS):
    rng = np.random.default_rng(SIZE_SEED)
    full = [study.advantage(z).mean(axis=(1, 2, 3, 4)) for z in original]
    for j in range(reps):
        idx = rng.choice(144, size=105, replace=False)
        gap = rng.integers(2, size=105)
        train = panels[1][:, idx, gap][:, :, None]
        if train.shape != panels[0].shape:
            raise ArithmeticError("Subsample shape differs from measurement panel")
        small = study.advantage(study.apply_source(raw, fit_parameters(train)))
        for group, sel in GROUPS.items():
            delta = full[0][sel].mean() - small[sel].mean()
            yield {
                "replicate": j,
                "seed": SIZE_SEED,
                "group": group,
                "families": len(idx),
                "gap9": gap.sum(),
                "C_pp": delta,
                "minus_full_pp": delta - (full[0][sel] - full[1][sel]).mean(),
            }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    path = cli.parse_args().out
    path.mkdir(parents=True)
    raw, panels, original = data()
    for key, rows in [
        ("fits", source_diagnostics(raw, panels)),
        ("bootstrap", boot_separation(panels)),
        ("penalty", penalties(raw, panels)),
        ("size", subsamples(raw, panels, original)),
    ]:
        study.save(path / f"{key}.csv", rows)
        print("Saved", key, flush=True)


if __name__ == "__main__":
    main()
