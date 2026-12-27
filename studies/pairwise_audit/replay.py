"""Integrate events within split, then across the 20 starts of each writer-input."""

from dataclasses import dataclass
from functools import cache
from itertools import permutations, product

import numpy as np

from studies.review_or_resample.analysis import READERS
from .design import (
    A,
    B,
    C,
    CCF,
    E,
    F,
    U,
    W,
    FFF,
    EARLIER,
    LATER,
    SHARED,
    DISTRIBUTED,
    STARTS,
    SLOTS,
    WEIGHTS,
    TOTAL,
    NAMES,
    counts,
    tables,
    index,
    pair_action,
    require,
)

BLIND = tuple("blind_" + r for r in READERS)
COPIES = tuple("copy_" + r for r in READERS)


@dataclass
class Bank:
    drafts: np.ndarray  # n x 6, correctness codes 0, 1 or missing 2
    reads: np.ndarray  # n x 3 x 6
    blind: np.ndarray  # n x 3
    label: np.ndarray  # original reference for YES/NO disaggregation only

    def __post_init__(self):
        n = len(self.drafts)
        for x, shape in ((self.drafts, (n, 6)), (self.reads, (n, 3, 6)), (self.blind, (n, 3))):
            require(
                x.shape == shape and x.dtype.kind in "iu" and np.isin(x, [0, 1, 2]).all(),
                "Invalid ballots",
            )
        require(self.label.shape == (n,) and np.isin(self.label, [0, 1]).all(), "Missing reference")
        require(((self.reads == 2) | (self.drafts[:, None, :] != 2)).all(), "Read absent draft")
        d = self.drafts[:, STARTS]
        valid = (d != 2).all(-1)
        self.invalid = ~valid
        self.stop = valid & (np.ptp(d, axis=-1) == 0)
        self.trigger = valid & ~self.stop
        self.source, self.start = np.nonzero(self.trigger)
        self.slots = STARTS[self.start]
        self.votes = d[self.trigger]
        self.right = self.votes.sum(-1) == 2
        self.grid = np.stack(
            [self.reads[self.source[:, None], r, self.slots] for r in range(3)], axis=1
        )
        self.good = (self.grid != 2).all(axis=(1, 2))
        self.key = index(self.grid)
        self.hist = counts()[self.key]
        self.gap = self.hist[:, A] - self.hist[:, B]
        self.cycle = self.hist[:, LATER] - self.hist[:, EARLIER]

    def average(self, x):
        """Sum across eligible starts and divide by 20, even for nonsplitting inputs."""
        x = np.asarray(x)
        require(len(x) == len(self.source), "Start alignment")
        shape = (len(self.drafts), *x.shape[1:])
        result = np.zeros(shape, float)
        np.add.at(result, self.source, x)
        return result / len(STARTS)

    def common(self):
        first = self.drafts[:, STARTS[:, 0]]
        right = (self.stop & (first == 1)).mean(1)
        wrong = (self.stop & (first == 0)).mean(1)
        return np.stack([right, wrong, self.invalid.mean(1), right + wrong, wrong], axis=1)

    def actions(self):
        """Columns are correct, wrong, deferred, automatically accepted, accepted wrong."""
        h = {nm: self.hist[:, k, :5] for k, nm in enumerate(NAMES)}
        blind = self.blind[self.source]
        for r, name in enumerate(BLIND):
            x = self.grid.copy()
            x[:, r, :] = blind[:, r, None]
            vals = counts()[index(x)]
            require(np.array_equal(vals[:, A], vals[:, B]), "One blind reader comparison")
            h[name] = vals[:, A, :5]
        h["blind_random"] = sum(h[key] for key in BLIND) / 3
        constant = np.repeat(blind[:, :, None], 3, axis=-1)
        h["unaided"] = counts()[index(constant), A, :5]
        h["gemma"] = single(blind[:, READERS.index("gemma")])
        h["writer"] = single(self.right.astype(int))
        h["pair"] = pair_action(self.grid)
        h["copy_A"], h["copy_B"] = move(np.repeat(self.votes[:, None, :], 3, axis=1))
        for name, x in h.items():
            require(
                (x[:, :3].sum(1) == TOTAL).all()
                and (x[:, U] <= TOTAL - x[:, F]).all()
                and (x[:, W] <= x[:, E]).all(),
                f"Invalid outcome for {name}",
            )
        return h


def single(v):
    """A singleton or already-computed writer majority accepts every valid decision."""
    return TOTAL * np.stack((v == 1, v == 0, v == 2, v != 2, v == 0), axis=1)


def move(g):
    vals = counts()[index(g)]
    return vals[:, A, :5], vals[:, B, :5]


@cache
def shuffle_readers():
    """Conditional on per-slot vote counts, average independent row permutations per slot."""
    sorted_grids, rev = np.unique(np.sort(tables(), axis=1), axis=0, return_inverse=True)
    total = np.zeros((len(sorted_grids), 5), dtype=np.int64)
    for cols in product(permutations(range(3)), repeat=3):
        a, b = move(sorted_grids[:, np.array(cols).T, np.arange(3)])
        total += a - b
    return total[rev.reshape(-1)] / 216


def within_verdict(bank):
    """Randomize each reader's two same-verdict exposures independently.

    Swapping the two columns together leaves A and B unchanged. Average all
    eight transformations anyway. Check against the centered triple product.
    """
    g = bank.grid
    majority = bank.votes == bank.right[:, None]
    order = np.argsort(majority, kind="stable")
    x = np.take_along_axis(g, order[:, None, :], axis=2)
    z = x.copy()
    total = np.zeros((len(x), 5), np.int64)
    for bits in product((0, 1), repeat=3):
        for r, k in enumerate(bits):
            z[:, r] = x[:, r, [0, 1 + k, 2 - k]]
        a, b = move(z)
        total += a - b
    # z_i indicates an issued error. k=2(minority - majority mean), h=left-right.
    z = (x == 0).astype(np.int32)
    k = 2 * z[:, :, 0] - z[:, :, 1] - z[:, :, 2]
    h = z[:, :, 1] - z[:, :, 2]
    # ΔW = product(k)/72 - Σ k_i h_j h_l /24  (units of probability).
    product_term = k.prod(axis=1)
    cov = sum(k[:, i] * h[:, i - 1] * h[:, i - 2] for i in range(3))
    require(np.array_equal(total[:, W], 6 * product_term), "Within-verdict shuffle")
    require(
        np.array_equal(4 * bank.gap[:, W], 3 * product_term - 9 * cov), "Within-verdict alignment"
    )
    return total / 8


def source_masses(bank, diagnostics=True):
    """A dict of arrays on *all* original inputs, ready for joint resampling."""
    h = bank.actions()
    all_splits = np.ones(len(bank.source), dtype=bool)
    strata = {"split": all_splits, "complete": bank.good, "incomplete": ~bank.good}
    d = bank.gap
    cycle = bank.cycle
    copies = (bank.grid == bank.votes[:, None, :]).all(axis=2)
    classes = copies.sum(axis=1)
    changed = d[:, C] != 0
    old = bank.hist[:, DISTRIBUTED, C] != bank.hist[:, SHARED, C]
    movement = bank.good & changed
    if diagnostics:
        strata.update(
            majority_right=bank.right,
            majority_wrong=~bank.right,
            exact_copy=classes == 3,
            noncopy=classes < 3,
            no_copy_rows=classes == 0,
            one_copy=classes == 1,
            two_copy=classes == 2,
            complete_noncopy=bank.good & (classes < 3),
            **{f"departs_{r}": ~copies[:, i] for i, r in enumerate(READERS)},
            missed=movement & ~old,
        )
    out = {"common": bank.common()}
    for name, mask in strata.items():
        prefix = name + "/"
        out[prefix + "n"] = bank.average(mask)
        for key, vals in h.items():
            if name == "split" or key in {"A", "B", "later", "earlier"}:
                out[prefix + key] = bank.average(mask[:, None] * vals) / TOTAL
    if not diagnostics:
        return out
    # These are additive diagnostics. Their denominator is specified separately.
    y = bank.label[bank.source]
    yes = np.where(y, d[:, C], d[:, E])
    same = bank.votes == bank.right[:, None]
    side = bank.grid[
        np.arange(len(bank.source))[:, None, None],
        np.arange(3)[:, None],
        np.argsort(same, kind="stable")[:, None, 1:],
    ]
    any_difference = np.any(side[:, :, 0] != side[:, :, 1], axis=1)
    require((cycle[~any_difference] == 0).all(), "Changed cycle without within-verdict variation")
    varying = (np.ptp(bank.grid, axis=-1) > 0).all(-1)
    votes = bank.grid[:, np.arange(3), SLOTS]
    joint_fails = ((votes == 2).sum(-1) >= 2) & (votes != 0).all(-1)
    residual = joint_fails @ (WEIGHTS[A] - WEIGHTS[B])
    require(np.array_equal(residual, d[:, C] - 2 * d[:, W] + d[:, U]), "Joint failure remainder")
    nfail = (bank.grid == 2).sum(-1)
    pair_fail = sum(nfail[:, i] * nfail[:, j] for i, j in ((0, 1), (0, 2), (1, 2))) / 9
    require((abs(residual) / TOTAL <= pair_fail + 1e-12).all(), "Pair failure bound")
    scalar = {
        "joint_failure_residual": residual / TOTAL,
        "pair_failure_bound": pair_fail,
        "binary_violation": d[:, C] != 2 * d[:, W],
        "unanimity_mismatch": d[:, U] != 0,
        "operational_abs_yes": abs(yes) / TOTAL,
        "operational_cycle_abs_yes": abs(np.where(y, cycle[:, C], cycle[:, E])) / TOTAL,
        "moved": movement,
        "old_missed": movement & ~old,
        "old_moved": old & bank.good,
        "abs_yes": bank.good * abs(yes) / TOTAL,
        "oracle": (bank.good & varying) * (2 / 9),
        "cycle_abs_yes": bank.good * abs(cycle[:, C]) / TOTAL,
        "cycle_abs_unsafe": abs(cycle[:, W]) / TOTAL,
        "abs_unsafe": abs(d[:, W]) / TOTAL,
        "positive": d[:, W] > 0,
        "negative": d[:, W] < 0,
        "any_sameside": any_difference,
        "any_vary": varying,
        "all_three_vary_in_issued_error": d[:, W] != 0,
        "any_fail": ~bank.good,
        "positive_mass": np.maximum(0, d[:, W]) / TOTAL,
        "negative_mass": np.minimum(0, d[:, W]) / TOTAL,
        "wrong_yes": (1 - y) * d[:, W] / TOTAL,
        "wrong_no": y * d[:, W] / TOTAL,
        "ccf": d[:, CCF] / TOTAL,
        "fff": d[:, FFF] / TOTAL,
    }
    require(np.array_equal(movement & ~old, bank.good & (cycle[:, C] != 0)), "Missed cycle")
    for i, r in enumerate(READERS):
        scalar["fail_" + r] = (bank.grid[:, i, :] == 2).any(axis=-1)
        scalar["row_copy_" + r] = copies[:, i]
    for k, q in scalar.items():
        out["diagnostic/" + k] = bank.average(q)
    # Control contrasts retain the main denominator. Never score a test-selected orientation.
    controls = {"column_shuffle": shuffle_readers()[bank.key], "same_side": within_verdict(bank)}
    for r, key in enumerate(COPIES):
        x = bank.grid.copy()
        x[:, r] = bank.votes
        a, b = move(x)
        controls[key] = a - b
    controls["copy"] = h["copy_A"] - h["copy_B"]
    require(np.array_equal(controls["copy"][:, W], np.where(bank.right, 6, -6)), "Copy law")
    for key, v in controls.items():
        out["control/" + key] = bank.average(v) / TOTAL
    for tag, mask in (("right", bank.right), ("wrong", ~bank.right), ("complete", bank.good)):
        for nm in ("same_side", "copy", "column_shuffle"):
            out["control/" + nm + "_" + tag] = bank.average(mask[:, None] * controls[nm]) / TOTAL
    return out
