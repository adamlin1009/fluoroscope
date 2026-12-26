"""Score paired evidence decisions using conversions learned only on the old panels."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
from calibration_inputs import FAMILIES, FRAMES
from placement_analysis import CUES as SOURCE_CUES
from placement_analysis import FITS, _margins
from placement_calibration import fit_parameters
from replay_placement import DOC as OLD
from replay_placement import verify
from reviewer_value import measurement_margins

DOC = Path("docs/research/calibration")
SOURCES = ("measurements", "synthetic")
# The two directions repeat for familiar and paraphrased openings.
DIRECTION = np.array([1, -1, 1, -1])[:, None]
TRUTH = np.array([-1, 1])
PRIOR = DIRECTION * np.log(3)
# Frequencies sum to one after averaging the two directions.
WEIGHTS = np.where(DIRECTION == TRUTH, 1.5, 0.5)
GROUPS = {
    "adapters": slice(1, None),
    "training50": slice(1, None, 2),
    "training90": slice(2, None, 2),
    "base": slice(0, 1),
}


def save(path, records):
    records = list(records)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def sources():
    synthetic, _ = _margins(*verify(OLD / "observations"))
    return measurement_margins(), synthetic


def coefficients(panels):
    for name, raw in zip(SOURCES, panels, strict=True):
        a, b = fit_parameters(raw)
        for i, fit in enumerate(FITS):
            for j, opening in enumerate(SOURCE_CUES):
                yield {
                    "source": name,
                    "fit": fit,
                    "opening": opening,
                    "slope": a[i, j],
                    "offset": b[i, j],
                }


def order(prompts):
    """Sort by speech act, remaining strata and family ID. Five siblings per stratum."""

    def design(i):
        p = prompts[i * 40]
        return (
            FRAMES.index(p["frame"]),
            p["order"],
            p["first"],
            p["named"],
            p["family"],
        )

    return sorted(range(FAMILIES), key=design)


def margins(prompts, records, fits=FITS):
    """Call only after verifying the exact prompt order and matching response IDs."""
    values = np.array(
        [[r["logp_yes"] - r["logp_no"] for r in records[f]] for f in fits]
    )
    if values.shape != (len(fits), FAMILIES * 40) or not np.isfinite(values).all():
        raise ValueError("Missing margins")
    return values.reshape(len(fits), FAMILIES, 2, 2, 5, 2)[:, order(prompts)]


def apply_source(raw, parameters):
    # The original direction calibration is reused for the corresponding paraphrase.
    out = np.empty_like(raw)
    for frame, (start, stop) in enumerate(((0, 120), (120, 240))):
        col = [2 * frame, 2 * frame + 1] * 2 + [4]
        a, b = [p[:, None, None, None, col, None] for p in parameters]
        out[:, start:stop] = a * raw[:, start:stop] + b
    return out


def advantage(adjusted):
    """Accuracy advantage in points by fit, family, majority, gap and wording."""
    neutral = (adjusted[..., 4:, :] + PRIOR > 0) == (TRUTH > 0)
    shown = (adjusted[..., :4, :] + PRIOR > 0) == (TRUTH > 0)
    delta = (neutral.astype(float) - shown) * WEIGHTS
    return 100 * delta.reshape(*delta.shape[:-2], 2, 2, 2).mean(axis=(-1, -2))


def policies(raw, panels):
    """All decisions, with the same joint distribution over cue and truth."""
    yield "none", "raw_neutral", raw[..., 4:, :]
    yield "none", "raw_shown", raw[..., :4, :]
    yield "none", "follow_name", np.broadcast_to(PRIOR, raw[..., :4, :].shape)
    for name, source in zip(SOURCES, panels, strict=True):
        z = apply_source(raw, fit_parameters(source))
        yield name, "neutral", z[..., 4:, :]
        yield name, "separate", z[..., 4:, :] + PRIOR
        yield name, "shown", z[..., :4, :] + PRIOR


def overall(raw, panels):
    for name, rule, z in policies(raw, panels):
        # The last axis is false then true. Keep the two error types separate.
        error = (100 * WEIGHTS * ((z > 0) != (TRUTH > 0))).mean(axis=(1, 2, 3, 4))
        loss = (WEIGHTS * np.logaddexp(0, -z * TRUTH)).mean(axis=(1, 2, 3, 4, 5))
        for label, k in GROUPS.items():
            fa, tr = error[k].mean(axis=0)
            yield {
                "group": label,
                "source": name,
                "rule": rule,
                "accuracy_pct": 100 - (fa + tr) / 2,
                "false_approval_pct": fa,
                "true_rejection_pct": tr,
                "log_loss_nats": loss[k].mean(),
            }


def heuristic_checks(prompts):
    """Count one copy of each distinct display. Hint-only error is handled above."""
    from audit_calibration import parse

    def credit(x):
        return float(x > 0) + 0.5 * (x == 0)

    counts = []
    for p in prompts[::10]:
        *_, high, low = parse(p["prompt"])
        d = np.subtract(high, low)
        top = d[np.abs(d) == np.abs(d).max()]
        counts.append(
            {
                "majority": float((d > 0).sum() > 1),
                "exact": credit(d.sum()),
                "largest": (top > 0).mean(),
                **{f"run_{j + 1}": credit(x) for j, x in enumerate(d)},
            }
        )
    for k in counts[0]:
        yield {
            "rule": k,
            "displays": len(counts),
            "accuracy_pct": 100 * np.mean([r[k] for r in counts]),
        }


def ranking(z):
    """Estimate P(true > false), fixed cue direction, matched or distinct families."""
    matched = z[..., 1] - z[..., 0]
    credit = (matched > 0) + 0.5 * (matched == 0)
    n = z.shape[1]
    cross = z[:, :, None, :, 1] - z[:, None, :, :, 0]
    win = (cross > 0) + 0.5 * (cross == 0)
    return np.array([credit.mean(), win[:, ~np.eye(n, dtype=bool)].mean()]) * 100


def rank_cells(raw, effects):
    """One row per fixed opening type, wording, majority and gap, adapted fits only."""
    for frame, maj, gap, word in product(range(2), repeat=4):
        group = slice(frame * 120, (frame + 1) * 120)
        z = raw[1:, group, maj, gap]
        named = z[:, :, 2 * word : 2 * word + 2]
        matched, across = ranking(named) - ranking(z[:, :, 4:])
        result = {
            "frame": FRAMES[frame],
            "majority_correct": maj,
            "gap": (1, 9)[gap],
            "wording": ("original", "new")[word],
            "matched_shown_minus_neutral_pp": matched,
            "across_shown_minus_neutral_pp": across,
        }
        for label, table in zip(SOURCES, effects, strict=True):
            effect = table[1:, group, maj, gap, word].mean()
            result[label + "_A_pp"] = effect
            for tag, delta in (("matched", matched), ("across", across)):
                result[label + "_" + tag + "_correct"] = (
                    "" if abs(delta * effect) < 1e-12 else int(delta * effect < 0)
                )
        yield result


def score_tables(out, raw, panels, prompts):
    effects = [advantage(apply_source(raw, fit_parameters(s))) for s in panels]
    save(out / "performance.csv", overall(raw, panels))
    save(out / "ranks.csv", rank_cells(raw, effects))
    save(out / "heuristics.csv", heuristic_checks(prompts))
    return effects
