"""Sharp joint binary-fill bounds for the two signed comparisons on the fixed roster.

One free bit per unavailable reader×writer-slot in a six-slot bank. Writer
eligibility stays fixed. No missing vote is redrawn when starts overlap.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .design import A, B, U, W, LATER, EARLIER, TOTAL, RADIX, counts, index, require
from .estimates import SUITES, WRITER_SETS


def moments(h):
    """On binary completions U is common and majority differences are twice ΔW."""
    require((np.ptp(h[..., :4, U], axis=-1) == 0).all(), "Completion left failures")
    return np.stack(
        [h[..., A, U], h[..., A, W] - h[..., B, W], h[..., LATER, W] - h[..., EARLIER, W]], axis=-1
    )


def joint(rows, slots):
    """Distinct sufficient statistics across consistent fills for one writer on one source."""
    where, reader, pos = np.nonzero(rows == 2)
    free, inverse = np.unique(6 * reader + slots[where, pos], return_inverse=True)
    basis = np.zeros((len(free), len(rows)), np.int32)
    np.add.at(basis, (inverse.reshape(-1), where), RADIX[3 * reader + pos])
    base = index(np.where(rows == 2, 0, rows))
    require(0 < len(free) <= 18, "Expected between one and eighteen free cells")
    n = 1 << len(free)
    chunks = []
    for start in range(0, n, 4096):
        bits = (
            np.arange(start, min(n, start + 4096), dtype=np.int32)[:, None] >> np.arange(len(free))
            & 1
        )
        keys = base + bits @ basis
        vals = moments(counts()[keys]).sum(1)
        chunks.append(np.unique(vals, axis=0))
    return np.unique(np.concatenate(chunks), axis=0), n


@dataclass
class Completion:
    size: int
    splits: int
    missing: int
    stops: int
    fixed: np.ndarray
    choices: list
    world_counts: list
    loose: np.ndarray


def summarize(b):
    choices = []
    sizes = []
    loose = np.zeros((2, 3))
    for i in np.unique(b.source[~b.good]):
        use = (b.source == i) & ~b.good
        v, n = joint(b.grid[use], b.slots[use])
        choices.append(v)
        sizes.append(n)
    # Deliberately loose check by breaking the six-slot consistency constraint.
    for key, visits in zip(*np.unique(b.key[~b.good], return_counts=True), strict=True):
        m = np.flatnonzero(b.key == key)[:1]
        v, _ = joint(b.grid[m], b.slots[m])
        loose += visits * np.stack((v.min(0), v.max(0)))
    return Completion(
        len(b.drafts),
        len(b.source),
        int((~b.good).sum()),
        int(b.stop.sum()),
        moments(b.hist[b.good]).sum(0),
        choices,
        sizes,
        loose,
    )


def ratio_bounds(base, x, start, j):
    """Min and max of a ratio of sums using the two separable support functions."""
    if not len(x):
        return [base[j] / base[0]] * 2 if base[0] else [None, None]
    # A completion yielding zero denominator would make an unconditional claim undefined.
    if base[0] + np.minimum.reduceat(x[:, 0], start).sum() <= 1e-13:
        return [None, None]
    ans = []
    for op in (np.minimum, np.maximum):
        lo, hi = -1.0, 1.0
        for _ in range(54):
            mid = (lo + hi) / 2
            value = base[j] - mid * base[0] + op.reduceat(x[:, j] - mid * x[:, 0], start).sum()
            if value > 0:
                lo = mid
            else:
                hi = mid
        ans.append((lo + hi) / 2)
    return ans


def combined(summaries, scope, writer):
    parts = [summaries[t, w] for t, w in product(SUITES[scope], WRITER_SETS[writer])]
    weight = np.array(
        [1 / p.size / 20 / len(parts) for p in parts]
    )  # each start's unconditioned mass
    opts = [v * mass / TOTAL for p, mass in zip(parts, weight, strict=True) for v in p.choices]
    x = np.vstack(opts) if opts else np.empty((0, 3))
    ix = np.cumsum([0] + list(map(len, opts)))[:-1].astype(int)
    fixed = weight @ np.stack([p.fixed for p in parts]) / TOTAL
    stops = weight @ [p.stops for p in parts]
    loose = sum(p.loose * w / TOTAL for p, w in zip(parts, weight, strict=True))
    bounds = np.zeros((2, 3))
    if len(x):
        bounds = np.stack([op.reduceat(x, ix, axis=0).sum(0) for op in (np.minimum, np.maximum)])
    require(
        (bounds[0] >= loose[0] - 1e-12).all() and (bounds[1] <= loose[1] + 1e-12).all(),
        "Common fills cannot widen unlinked limits",
    )
    missing = weight @ [p.missing for p in parts]
    split = weight @ [p.splits for p in parts]
    for stage, den in [
        ("split", split),
        ("incomplete", missing),
        ("screened", 1.0),
        ("service", 1.0),
    ]:
        base = fixed.copy() if stage != "incomplete" else np.zeros(3)
        if stage == "service":
            base[0] += stops
        for j, law in enumerate(("A_minus_B", "later_minus_earlier"), 1):
            meta = dict(scope=scope, writer=writer, stage=stage, comparison=law, denominator=den)
            low, high = ratio_bounds(base, x, ix, j)
            yield dict(
                **meta, metric="risk", minimum=low, maximum=high, outer_low=None, outer_high=None
            )
            for name, s in (
                ("correct", 2),
                ("wrong", -2),
                ("unsafe", 1),
                ("coverage", 0),
                ("defer", 0),
                ("matched_unsafe", 1),
                ("issued", 0),
            ):

                def limits(b, den=den, s=s, j=j, base=base):
                    return sorted(s * (base[j] + b[:, j]) / den) if den > 0 else [None, None]

                a, z = limits(bounds)
                c, d = limits(loose)
                yield dict(**meta, metric=name, minimum=a, maximum=z, outer_low=c, outer_high=d)


def complete(banks):
    summaries = {(t, w): summarize(bank) for (t, w, mode), bank in banks.items() if not mode}
    census = [
        dict(
            task=t,
            writer=w,
            affected_banks=len(s.choices),
            incomplete=s.missing,
            max_free_cells=max(s.world_counts, default=1).bit_length() - 1,
            local_worlds_visited=sum(s.world_counts),
        )
        for (t, w), s in summaries.items()
    ]
    rows = [
        r
        for scope, w in product(SUITES, WRITER_SETS)
        if w == "both" or not scope.startswith("without_")
        for r in combined(summaries, scope, w)
    ]
    return dict(completions=rows, fill_census=census)
