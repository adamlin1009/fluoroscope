"""Fit voting policies on isolated pilot packets. No evaluation inputs."""

import argparse
import hashlib
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import info_fit
import info_math
import mono_fit
import mono_query
import numpy as np
from committee_source import read, write
from mono_rules import (
    IDENTITY,
    MONOTONE,
    PATTERNS,
    counts,
    indicators,
    placebos,
    ridge,
    samples,
)

ROOT = Path("docs/research/judge-ties")
SOURCES = ("rb2", "shp")
BUDGETS = (25, 50, 100, "all")
REPRESENTATIVES = np.r_[0, info_math.LOW]
B = indicators(MONOTONE).astype(float)
NEX = B.sum(axis=1).astype(int)
SEATS = np.flatnonzero(np.isin(MONOTONE, IDENTITY))
PANELS = np.flatnonzero(~np.isin(MONOTONE, IDENTITY))
MEMBERS = B[SEATS]
if (
    not np.array_equal(MONOTONE[SEATS], IDENTITY)
    or NEX[PANELS].max() != 4
    or not (NEX[SEATS] == 5).all()
    or not np.array_equal(PATTERNS[REPRESENTATIVES], np.arange(16))
):
    raise ArithmeticError("Unexpected five-judge convention")


@dataclass
class Pilot:
    source: str
    members: list[tuple[str, ...]]
    code: np.ndarray
    sign: np.ndarray

    @property
    def uniform(self):
        return self.source == "shp"

    @property
    def teams(self):
        return len(self.members)


def pilot(root, source, order=None):
    if source == "rb2":
        _, _, v, y = mono_fit.load(root, "pilot")
        names = [r["model"] for r in read(root / "pilot_votes.csv")]
        rosters = np.array(list(combinations(range(len(names)), 5)))
        x = (v[:, :, 1] > v[:, :, 0]).astype(int)
    elif source == "shp":
        _, names, x, y = info_fit.frame(root, "pilot")
        prior = [
            r["model"] for r in read(order if order is not None else root / "order.csv")
        ]
        rosters = info_math.teams(names, prior)
    else:
        raise ValueError("Expected rb2 or shp")
    members = [tuple(names[i] for i in group) for group in rosters]
    code, sign = info_math.design(x, y, rosters)
    if any(len({m.split("/")[0] for m in team}) != 5 for team in members):
        raise ValueError("Duplicate source in team")
    return Pilot(source, members, code, sign)


def costs(totals, n):
    """Double both orientations so every tie is decided on exact integer counts."""
    if (
        totals.ndim != 2
        or totals.shape[1] != 15
        or (totals < 0).any()
        or (totals.sum(axis=1) > n).any()
    ):
        raise ValueError("Invalid pilot")
    hist = np.column_stack([n - totals.sum(axis=1), totals])
    best, raw, _ = mono_query.policy(hist[:, PATTERNS])
    twice = raw[:, :, REPRESENTATIVES] + raw[:, :, 31 - REPRESENTATIVES]
    if (
        not np.array_equal(np.einsum("trp,tp->tr", twice, hist), best)
        or not (twice[:, SEATS] == 2).all()
        or (twice[:, PANELS] < 4).any()
    ):
        raise ArithmeticError("Invalid tree costs")
    return best, twice.astype(np.uint8)


@dataclass
class Policies:
    eligible: np.ndarray
    weighted: np.ndarray
    cheap: np.ndarray
    single: np.ndarray
    ridge: np.ndarray
    # 0 single strictly better, 1 tie, 2 panel strictly better
    status: np.ndarray
    close: np.ndarray
    remaining: np.ndarray


def first(mask):
    if not mask.any(axis=-1).all():
        raise ValueError("No eligible decision")
    return np.arange(mask.shape[-1]) == mask.argmax(axis=-1)[..., None]


def fit(m, d, price, full, n, uniform):
    """Fit arrays indexed by team, audit and minority pattern."""
    t, r, k = m.shape
    if (
        d.shape != m.shape
        or full.shape != (t, 2, 15)
        or k != 15
        or price.shape != (t, len(B))
        or (abs(d) > m).any()
        or np.any((full[:, 0] - full[:, 1]) % 2)
        or np.any((m - d) % 2)
        or (m > full[:, None, 0]).any()
        or (np.abs(full[:, None, 1] - d) > full[:, None, 0] - m).any()
    ):
        raise ValueError("Invalid fit inputs")
    size = full[:, 0].sum(axis=1)[:, None]
    b = m.sum(axis=2)
    if (b <= 0).any() or (size > n).any() or (b > size).any():
        raise ValueError("Invalid sample size")
    score = d @ B.T
    single = score[:, :, SEATS]
    top = single.max(axis=-1)
    status = (1 + np.sign(score[:, :, PANELS].max(axis=-1) - top)).astype(np.uint8)
    eligible = score == score.max(axis=-1, keepdims=True)
    sparse = eligible & (NEX == np.where(eligible, NEX, 99).min(axis=-1, keepdims=True))
    # Cost has priority among maximizers, then sparsity, then the archive tie convention.
    priority = price[:, None, :] * 6 + NEX
    cheapest = eligible & (
        priority
        == np.where(eligible, priority, np.iinfo(np.int64).max).min(
            axis=-1, keepdims=True
        )
    )
    one = single == top[..., None]
    if not uniform:
        sparse, cheapest, one = map(first, (sparse, cheapest, one))
    for chosen, delegate in [(sparse, status == 0), (cheapest, status != 2)]:
        if not np.array_equal(chosen[:, :, SEATS], one & delegate[..., None]):
            raise ArithmeticError("Wrong decision in a tie")
    # Integer comparison with 0.10 on the whole pilot, including unanimous items.
    close = 10 * size * np.ptp(single, axis=-1) <= n * b
    other = full[:, 1] @ MEMBERS.T
    rem = (size > b) & (
        10 * size * np.ptp(other[:, None, :] - single, axis=-1) <= n * (size - b)
    )
    other_rule = ridge(m.reshape(-1, 15), d.reshape(-1, 15)).reshape(t, r).astype("<u2")
    return Policies(eligible, sparse, cheapest, one, other_rule, status, close, rem)


def pack(p):
    """Lossless bit sets, including all ERM ties, to permit later checks."""
    sets = [
        np.packbits(v, axis=-1) for v in (p.eligible, p.weighted, p.cheap, p.single)
    ]
    flag = (p.status + 4 * p.close + 8 * p.remaining).astype(np.uint8)
    return np.concatenate(
        [*sets, p.ridge[..., None].view(np.uint8), flag[..., None]], axis=-1
    )


def unpack(a):
    if (
        a.ndim != 3
        or a.shape[-1] != 37
        or a.dtype != np.uint8
        or (a[..., -1] >= 16).any()
    ):
        raise ValueError("Invalid policy bytes")
    v = [
        np.unpackbits(a[..., i : i + 11], axis=-1, count=81).astype(bool)
        for i in [0, 11, 22]
    ]
    one = np.unpackbits(a[..., 33:34], axis=-1, count=5).astype(bool)
    other = a[..., 34:36].copy().view("<u2")[..., 0]
    status = a[..., -1]
    p = Policies(*v, one, other, status % 4, (status & 4) > 0, (status & 8) > 0)
    if (p.status > 2).any() or not np.array_equal(pack(p), a):
        raise ValueError("Unexpected policy structure")
    return p


def totals(code, sign):
    n, w = info_math.totals(code, sign)
    return np.stack([n, 2 * w - n], axis=1)


def signature(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def freeze(root, out):
    out.mkdir(parents=True)
    records = []
    signatures = []
    for src in SOURCES:
        dataset = pilot(root / src, src)
        full = totals(dataset.code, dataset.sign)
        n = dataset.code.shape[1]
        best, twice = costs(full[:, 0], n)
        np.save(out / f"{src}-calls.npy", twice, allow_pickle=False)
        stream = {k: hashlib.sha256() for k in BUDGETS}
        raw_ids = hashlib.sha256()
        reps = info_fit.DRAWS if dataset.uniform else mono_fit.DRAWS
        seed = info_fit.SEED if dataset.uniform else mono_fit.SEED
        _, placebo = placebos()
        for j, team in enumerate(dataset.members):
            code = dataset.code[j]
            pat = code[code > 0] - 1
            sign = dataset.sign[j, code > 0]
            if len(pat) < 100:
                raise ValueError("Short pilot")
            ids = samples(len(pat), 100, reps, np.random.default_rng([seed, j])).copy()
            raw_ids.update(ids[:, :25].astype("<u2").tobytes())
            for budget in BUDGETS:
                if budget == "all":
                    m, d = full[j, :, None, :]
                else:
                    draws = ids[:, :budget]
                    m = counts(pat, np.ones_like(sign), draws).astype(int)
                    d = counts(pat, sign, draws).astype(int)
                fitted = fit(
                    m[None],
                    d[None],
                    best[j : j + 1],
                    full[j : j + 1],
                    n,
                    dataset.uniform,
                )
                if src == "rb2":
                    idx = (
                        draws
                        if budget != "all"
                        else np.broadcast_to(np.arange(len(pat)), (64, len(pat)))
                    )
                    original = mono_fit.trial(pat, sign, idx, placebo)
                    stream[budget].update(original.tobytes())
                    for expected, actual in [
                        (original[0], MONOTONE[fitted.weighted[0].argmax(axis=1)]),
                        (original[4], IDENTITY[fitted.single[0].argmax(axis=1)]),
                        (original[5], fitted.ridge[0]),
                    ]:
                        info_math.same(expected, actual)
                if src == "shp" and budget == 25:
                    avg, w, _ = info_fit.trained(d, m)
                    for expected, sel, fun in [
                        (avg[0], fitted.weighted, B),
                        (avg[1], fitted.single, MEMBERS),
                    ]:
                        dist = sel[0] / sel[0].sum(axis=1, keepdims=True)
                        info_math.same(expected, dist.mean(axis=0) @ fun)
                    info_math.same(
                        w,
                        (
                            fitted.weighted[0]
                            / fitted.weighted[0].sum(axis=1, keepdims=True)
                        ).mean(axis=0),
                    )
                a = pack(fitted)
                np.savez_compressed(out / f"{src}-{j}-{budget}.npz", a=a)
                records.append(
                    {
                        "source": src,
                        "team": j,
                        "budget": budget,
                        "draws": len(m),
                        "eligible": len(pat),
                        "labels": int(m[0].sum()),
                        "audit_ids_sha256": signature(ids[:, :25].astype("<u2")),
                        "policies_sha256": signature(a),
                    }
                )
            if (j + 1) % 50 == 0 or j + 1 == dataset.teams:
                print(src, "teams sealed", j + 1, flush=True)
        signatures.append(
            {
                "source": src,
                "seed": seed,
                "calls_sha256": signature(twice),
                "ids_sha256": raw_ids.hexdigest(),
                **{
                    f"original_{b}": stream[b].hexdigest() if src == "rb2" else ""
                    for b in BUDGETS
                },
            }
        )
    write(out / "policies.csv", records)
    write(out / "sources.csv", signatures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    freeze(args.pilot, args.out)
