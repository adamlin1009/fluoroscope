"""Post-assessment stress test on archived records. Independent arm per group."""

import argparse
import itertools

import numpy as np

from .bank import OUT, archive, public
from .batch import STAKES, combine, factors
from .comparators import paired_data
from .completion import exact_cost
from .conditional import recount
from .design import plans
from .group_sign import BETS, exact_support, targeted
from .planning import config, development
from .profiles import service
from .run import RESULTS, save, verify_aggregate

DEST = RESULTS / "batch"
SEED = 741010
DRAWS = 5000


def grouped(group, values):
    counts = np.zeros(
        (group.max() + 1, len(values)), dtype=np.result_type(values.dtype, np.int64)
    )
    np.add.at(counts, group, values.T)
    return counts.T


def laws(group, z, p, bound, d, mode=None, kind=None):
    """Simulator validates expectation rowwise; tests never see d."""
    size = np.bincount(group)
    radius = np.zeros(len(group), int)
    kwargs = {}
    if mode:
        if not np.isin(z, (-2, 0, 2)).all():
            raise ValueError("unexpected emitted sign")
        if kind is not None:
            radius = (kind == 3).astype(int)
            kwargs["caps"] = tuple(
                np.bincount(group[kind == i], minlength=len(size)) for i in (2, 1)
            )
        kwargs.update(
            mode=mode,
            arms=np.arange(len(p))[:, None],
            plus=grouped(group, (z == 2).astype(int)),
            minus=grouped(group, (z == -2).astype(int)),
        )
        np.testing.assert_allclose(p @ abs(z), abs(d) * (1 - radius), atol=1e-12)
    np.testing.assert_allclose(p @ z, d * (1 - radius), atol=1e-12)
    rr = np.bincount(group, weights=radius)
    methods, logs = factors(grouped(group, z), size, bound, rr, **kwargs)
    # Every fixed group's expectation must comply even for a nonzero group effect.
    mu = np.einsum("a,gamsl->gmsl", p, np.exp(logs))
    x = np.bincount(group, weights=d)[:, None, None, None]
    lambdas = np.tile(STAKES, (len(methods), 1))
    lambdas[methods.index("generic")] = BETS / (bound * size.max())
    limit = np.exp(x * np.array([1, -1])[:, None] * lambdas[:, None, :])
    if np.any(mu > limit * (1 + 1e-10)):
        raise ArithmeticError("group e-factor expectation failed")
    return methods, logs


def draws(logs, p, reps, seed):
    """Group identical potential factor profiles for exact multinomial sampling.

    No inactive group is dropped. Apply the same source lottery across tests.
    Zero factors stay absorbing even when other sources have positive log payoffs.
    """
    rng = np.random.default_rng(seed)
    g, a, *shape = logs.shape
    profiles = np.ascontiguousarray(logs).reshape(g, -1)
    signatures = profiles.view(np.dtype((np.void, profiles.strides[0]))).ravel()
    _, idx, num = np.unique(signatures, return_index=True, return_counts=True)
    res = np.zeros((reps, np.prod(shape)))
    for i, n in zip(idx, num, strict=True):
        L = logs[i].reshape(a, -1)
        counts = rng.multinomial(int(n), p, size=reps)
        zero = ~np.isfinite(L)
        if zero.any():
            res += counts @ np.where(zero, 0, L)
            res[counts @ zero > 0] = -np.inf
        else:
            res += counts @ L
    return combine(res.reshape(reps, *shape))


def settings(bank, cfg):
    row, z = exact_cost(bank, shared=True)
    yield (
        "common_finish",
        z,
        np.array([0.5, 0.5]),
        2,
        "endpoint",
        None,
        row["expected_calls"],
        row["review"],
    )
    if bank.roster == "archive":
        return
    for name in ("bridge", "pairs_fit", "pairs_bal", "lean"):
        rule = plans(cfg)[name]
        prof = service(bank, rule)
        yield (
            name,
            prof.value / prof.p[:, None],
            prof.p,
            exact_support(rule),
            None,
            None,
            rule.expected_calls,
            prof.resources()["labels"],
        )
    for name, p, lo, hi, b, expense in targeted(bank):
        if name not in ("paired_half", "live_bounds_all"):
            continue
        kind = None if name == "paired_half" else paired_data(bank)[-1]
        mode = "paired" if kind is None else "endpoint"
        yield name, (lo + hi) / 2, p, b, mode, kind, expense["calls"], expense["labels"]
    for random in (False, True):
        row, z = exact_cost(bank, random=random)
        yield (
            row["policy"],
            z,
            np.full(len(z), 1 / len(z)),
            2,
            "coin",
            None,
            row["expected_calls"],
            row["review"],
        )


def experiment(banks, cfg, reps=DRAWS):
    for i, bank in enumerate(banks):
        for j, (name, z, p, b, mode, kind, calls, labels) in enumerate(
            settings(bank, cfg)
        ):
            d = (
                bank.change(bank.shared_new)
                if name == "common_finish"
                else bank.change()
            )
            seed = SEED + 100 * i + j
            methods, logs = laws(bank.group, z, p, b, d, mode, kind)
            res = draws(logs, p, reps, seed)
            for method, r in zip(methods, res.T, strict=True):
                chosen = r != 0
                true = r == np.sign(d.sum())
                yield {
                    "task": bank.task,
                    "roster": bank.roster,
                    "policy": name,
                    "test": method,
                    "seed": seed,
                    "reps": reps,
                    "n": bank.n,
                    "groups": bank.g,
                    "calls": calls,
                    "labels": labels,
                    "delta": d.mean(),
                    "correct": (true & chosen).mean(),
                    "wrong": (~true & chosen).mean(),
                    "undecided": (~chosen).mean(),
                    "retain_old_regret": abs(d.mean())
                    * ((r != -1).mean() if d.sum() < 0 else (r == -1).mean()),
                }


def witness():
    # One adverse group contains seven adverse outcomes and one tie.
    g = np.repeat(np.arange(467), [1] * 7 + [8] + [1] * 233 + [2] * 226)
    d = np.r_[np.ones(7), -np.ones(7), np.zeros(686)]
    z = np.array([2 * d, np.zeros_like(d)])
    names, L = laws(g, z, np.array([0.5, 0.5]), 2, d, "paired")
    # The original witness has 459 further inactive groups, 233 singletons
    # and 226 pairs. Their factors can differ from one but are deterministic.
    ix = np.array(list(itertools.product(range(2), repeat=8)))
    np.testing.assert_allclose(L[8:, 0], L[8:, 1])
    scores = L[np.arange(8), ix].sum(1) + L[8:, 0].sum(0)
    ds = combine(scores)
    for j, k in enumerate(names):
        yield {
            "test": k,
            "assignments": len(ix),
            "positive": (ds[:, j] == 1).mean(),
            "negative": (ds[:, j] == -1).mean(),
            "e_plus": np.exp(scores[:, j, 0]).mean(),
            "e_minus": np.exp(scores[:, j, 1]).mean(),
        }


def replay(skip=False):
    banks = list(development()) + [
        public(t, r) for r in ("turnover", "composition") for t in OUT
    ]
    if not skip:
        banks.extend(archive())
    return {
        "decisions": list(experiment(banks, config())),
        "witness": list(witness()),
        "singleton": list(recount(banks)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--public", action="store_true")
    opt.add_argument("--check", action="store_true")
    opt.add_argument("--aggregates", action="store_true")
    args = parser.parse_args()
    if args.aggregates:
        verify_aggregate(DEST)
    else:
        save(replay(args.public), DEST, args.public or args.check, args.public)
