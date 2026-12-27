"""Enumerate all ternary reader grids on three slots and sample panels for six."""

from itertools import product, permutations
import numpy as np
from studies.review_or_resample.publication import external as e
import random

rng = random.Random(41857249)


def decision(seq, truth):
    if None in seq:
        return (0, 0, 1)
    plus = seq.count(1)
    if 2 * plus == len(seq):
        return (0.5, 0.5, 0)
    if (2 * plus > len(seq)) == truth:
        return (1, 0, 0)
    return (0, 1, 0)


def events(w, y, p):
    z = decision(w[:3], y)
    valid = int(None not in w[:3])
    split = bool(valid and len(set(w[:3])) > 1)
    transitions = (z[1] * p[0], z[0] * p[1], z[0] * p[2])
    return [
        *z,
        valid,
        split,
        *(x - t for x, t in zip(p, z, strict=False)),
        *transitions,
        *(a if not split else 0 for a in transitions),
        valid,
    ]


def code(v, y):
    return [-1 if x is None else (1 if x == y else 0) for x in v]


def check(w, r, gold, t3, t6):
    totals, base, valid, split, gains = e.integrate(np.array(w), np.array(r))
    out = np.column_stack((base, valid, split, gains))
    expected = np.array(t3)
    assert out.shape == expected.shape
    err = np.max(abs(out - expected))
    assert err < 1e-12
    if t6 is not None:
        estimates = np.column_stack((totals["review"], totals["sample6"]))
        err = max(err, np.max(abs(estimates - np.array(t6))))
        assert err < 1e-12
    else:
        assert not totals
    return err


def six():
    w, r, y, t, u = [], [], [], [], []
    for bank in product((0, 1, None), repeat=6):
        for truth in (0, 1):
            reads = [
                [
                    None if k is None else rng.choice((0, 0, 1, 1, None) if truth else (0, 1))
                    for k in bank
                ]
                for _ in range(3)
            ]
            dist = []
            all6 = []
            first = []
            for i, j, k in permutations(range(6), 3):
                triple = (bank[i], bank[j], bank[k])
                stop = decision(triple, truth)
                panel = decision((reads[0][i], reads[1][j], reads[2][k]), truth)
                if {i, j, k} == {0, 1, 2}:
                    first.append(panel)
                if set(triple) == {0, 1}:
                    dist.append(panel)
                    all6.append(decision(bank, truth))
                else:
                    dist.append(stop)
                    all6.append(stop)
            w.append(code(bank, truth))
            r.append([code(v, truth) for v in reads])
            y.append(truth)
            t.append(events(bank, truth, np.mean(first, axis=0)))
            u.append([*np.mean(dist, axis=0), *np.mean(all6, axis=0)])
    print(
        "six",
        len(w),
        "assignments",
        len(w) * 120,
        "parameters",
        len(w) * (len(t[0]) + len(u[0])),
        "maxerr",
        check(w, r, y, t, u),
        flush=True,
    )


def three():
    grids = [(g[0:3], g[3:6], g[6:]) for g in product((0, 1, None), repeat=9)]
    err = 0
    n = 0
    for truth in (0, 1):
        r = [[code(row, truth) for row in grid] for grid in grids]
        outcomes = []
        for grid in grids:
            mass = [0, 0, 0]
            for a, b, c in permutations(range(3)):
                d = decision((grid[0][a], grid[1][b], grid[2][c]), truth)
                mass[d.index(1)] += 1
            outcomes.append([v / 6 for v in mass])
        for bank in product((0, 1), repeat=3):
            t = [events(bank, truth, p) for p in outcomes]
            w = [code(bank, truth)] * len(grids)
            err = max(err, check(w, r, truth, t, None))
            n += len(grids)
    print("three", n, "assignments", n * 6, "parameters", n * len(t[0]), "maxerr", err, flush=True)


if __name__ == "__main__":
    six()
    three()
