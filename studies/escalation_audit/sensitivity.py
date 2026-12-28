"""Scorer-only falsification. No raw tokens, labels or cases are written."""

import argparse
import csv
from collections import Counter

import numpy as np

from .bank import OUT, ROLES, fetch, public
from .feedback import NEW, OLD, TWENTY
from .planning import development
from .run import RESULTS, save, verify_aggregate

DEST = RESULTS / "sensitivity"


def verify_flags(b):
    names = ROLES[b.roster]
    with fetch(b.task).open(encoding="utf-8-sig", newline="") as f:
        x = np.array(
            [[float(r["label_" + m]) for m in names] for r in csv.DictReader(f)]
        )
    if x.shape != b.votes.shape or not np.isin(x, (0, 1)).all():
        raise ValueError("unexpected upstream judgments")
    different = x != (b.votes != b.truth[:, None])
    valid = b.votes >= 0
    row = {
        "votes": x.size,
        "valid": int(valid.sum()),
        "valid_mismatches": int((different & valid).sum()),
        "invalid_scored_correct": int((different & ~valid).sum()),
    }
    for key, roles in (("old", OLD), ("new", NEW)):
        release = b.actions(roles) >= 0
        err = x[:, roles]
        fixed = b.wrong(roles)
        row[key + "_releases"] = int(release.sum())
        row[key + "_inconsistent"] = int((release & (err.max(1) != err.min(1))).sum())
        row[key + "_changed"] = int((release & (err != fixed[:, None]).any(1)).sum())
        row[key + "_wrong_low"] = int(release @ err.min(1))
        row[key + "_wrong_high"] = int(release @ err.max(1))
    return row


def contributions(actions, key, which):
    """Integer units for the point and the sharp per-question extremes.

    An accepted answer z contributes a_z times its error. Changing a reference
    can move all panels publishing the same token at once.
    """
    if which == "uniform_mix":
        weights = (-9, -9) + (1,) * 18
    elif which in ("both_votes", "either_handoff"):
        if which == "either_handoff" and min(actions[:2]) >= 0:
            return (0, 0, 0, 0, 0)
        weights = (-1, 1)
        actions = actions[:2]
    else:
        raise KeyError(which)
    a = Counter()
    for v, w in zip(actions, weights, strict=True):
        if v >= 0:
            a[v] += w
    base = sum(a.values())
    point = base - a[key]
    # A three-voter agreement consumes at least three of six slots, hence
    # there are at most two distinct released names. A third truth may be absent.
    lo = base - max([0, *a.values()])
    hi = base - min([0, *a.values()])
    expanded = [v for k, v in a.items() if k != key]
    return (
        point,
        lo,
        hi,
        sum(min(0, v) for v in expanded),
        sum(max(0, v) for v in expanded),
    )


def cross(margin, adverse):
    if margin <= 0:
        return 0
    gain = np.cumsum(np.sort(adverse)[::-1])
    k = int(np.searchsorted(gain, margin))
    return k + 1 if k < len(gain) else None


def changing(b):
    a = np.array([b.actions(r) for r in TWENTY]).T
    for target in ("both_votes", "either_handoff", "uniform_mix"):
        mult = 36 if target == "uniform_mix" else 1
        u = (
            int(((a[:, 0] >= 0) & (a[:, 1] >= 0) & (a[:, 0] != a[:, 1])).sum())
            if target == "either_handoff"
            else 0
        )
        d, lo, hi, alo, ahi = np.array(
            [contributions(v, y, target) for v, y in zip(a, b.truth, strict=True)]
        ).T
        # If both binary tokens are released, adding a third truth producing
        # 'base' need not be possible. For the signed comparisons here the only
        # such cases have two opposite endpoint releases. Recompute exactly.
        if b.classes == 2:
            flipped = np.asarray(
                [
                    contributions(v, 1 - y, target)[0]
                    for v, y in zip(a, b.truth, strict=True)
                ]
            )
            lo, hi = np.minimum(d, flipped), np.maximum(d, flipped)
        ref = int(d.sum())
        for model, low, high in (("replace", lo, hi), ("add_valid", alo, ahi)):
            down = d - low
            up = high - d
            if min(down.min(), up.min()) < 0:
                raise ArithmeticError("reference excluded")
            for unit in ("items", "groups"):
                if unit == "groups":
                    down = np.bincount(b.group, weights=down).astype(int)
                    up = np.bincount(b.group, weights=up).astype(int)
                scale = mult * b.n

                def radius(gain, frac):
                    return np.sort(gain)[::-1][: int(frac * len(gain))].sum()

                yield {
                    "target": target,
                    "adversary": model,
                    "unit": unit,
                    "n": len(down),
                    "known": ref / scale,
                    "unknown": u,
                    "margin": (abs(ref) - u) / scale,
                    "min_to_remove": cross(abs(ref) - u, down if ref > 0 else up),
                    "low_1pct": (ref - u - radius(down, 0.01)) / scale,
                    "high_1pct": (ref + u + radius(up, 0.01)) / scale,
                }


def results():
    flags = []
    robust = []
    for b in list(development()) + [
        public(t, r) for r in ("turnover", "composition") for t in OUT
    ]:
        meta = {"task": b.task, "roster": b.roster}
        flags.append({**meta, "rule": "locked", **verify_flags(b)})
        if b.task == "jigsaw":
            flags.append(
                {
                    **meta,
                    "rule": "strict",
                    **verify_flags(public("jigsaw", b.roster, strict=True)),
                }
            )
        robust.extend({**meta, **r} for r in changing(b))
    return {"scores": flags, "robust": robust}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--aggregates", action="store_true")
    args = parser.parse_args()
    if args.aggregates:
        verify_aggregate(DEST)
    else:
        save(results(), DEST, args.check)
