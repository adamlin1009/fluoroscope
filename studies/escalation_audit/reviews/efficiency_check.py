"""Deterministic synthetic checks for efficiency.md. No dataset or file I/O."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, permutations, product

import numpy as np
from scipy.stats import binom

INVALID = -1
PAIRS = ((0, 1), (1, 2), (2, 0))


def release(votes):
    return votes[0] != INVALID and len(set(votes)) == 1


def pair_wrong(x, z, truth):
    return int(x == z and x != INVALID and x != truth)


def signed_bit(kind, votes, observed_truth):
    """Takes a selected panel only. None is the sealed label on a release."""
    if kind in ("AO", "AN"):
        assert len(votes) == 2 and observed_truth is not None
        bit = pair_wrong(*votes, observed_truth)
    elif observed_truth is None:
        assert len(votes) == 3 and release(votes)
        bit = 0
    elif kind in ("O", "N"):
        assert not release(votes)
        bit = sum(pair_wrong(votes[i], votes[j], observed_truth) for i, j in PAIRS)
    else:
        assert kind in ("M", "R") and not release(votes)
        x, y, z = votes
        cross = int(not (x == z == observed_truth))
        bit = cross - pair_wrong(x, y, observed_truth)
    assert bit in (0, 1)
    return (2 * bit - 1) * (1 if kind in ("O", "M", "AN") else -1)


def potential_bits(old, new, truth):
    def visible(kind, votes):
        return signed_bit(kind, votes, None if release(votes) else truth)

    endpoints = visible("O", old) + visible("N", new)
    mixed = abstain = endpoints
    for i, j in PAIRS:
        mixed += visible("M", (old[i], old[j], new[i]))
        mixed += visible("R", (new[i], new[j], old[i]))
        abstain += signed_bit("AO", (old[i], old[j]), truth)
        abstain += signed_bit("AN", (new[i], new[j]), truth)
    return mixed, abstain


def contrast(old, new, truth):
    return int(release(new) and new[0] != truth) - int(release(old) and old[0] != truth)


def check_upper():
    checked = 0
    for row in product(range(INVALID, 4), repeat=6):
        for truth in range(4):
            old, new = row[:3], row[3:]
            total = 6 * contrast(old, new, truth)
            assert potential_bits(old, new, truth) == (total, total)
            checked += 1
    assert checked == 62_500
    return checked


def adversary():
    """Rows with mass m * (1 + slope * t) before a common normalization."""
    for old, new, mass, slope in (
        ((0, 0, 0), (1, 1, 1), 3, 1),
        ((1, 1, 1), (1, 1, 2), 1, -3),
        ((1, 1, 1), (1, 2, 2), 2, -3),
        ((1, 1, 2), (1, 1, 2), 3, 0),
    ):
        for x, z, h in ((old, new, slope), (new, old, -slope)):
            # Keep repeated permutations. Each latent cell has the same multiplicity.
            for a, b, labels in product(
                permutations(x), permutations(z), permutations(range(3))
            ):
                yield tuple(labels[i] for i in a + b), labels[0], mass, h


def check_lower():
    rows = list(adversary())
    total = sum(m for _, _, m, _ in rows)
    assert sum(m * h for _, _, m, h in rows) == 0
    assert sum(m * contrast(x[:3], x[3:], y) for x, y, m, _ in rows) == 0
    derivative = sum(m * h * contrast(x[:3], x[3:], y) for x, y, m, h in rows)
    assert 3 * derivative == 4 * total

    counted = defaultdict(int)
    for size in range(4):
        for arm in combinations(range(6), size):
            old = tuple(i for i in arm if i < 3)
            new = tuple(i for i in arm if i >= 3)
            kind = ("N", "R", "M", "O")[len(old)]
            ordered = new + old if kind == "R" else old + new
            for reveal_all in (True, False) if size == 3 else (True,):
                cells = defaultdict(lambda: [0, 0])
                for row, truth, mass, slope in rows:
                    votes = tuple(row[i] for i in ordered)
                    observed = truth if reveal_all or not release(votes) else None
                    cell = cells[votes, observed]
                    cell[0] += mass
                    cell[1] += mass * slope
                assert sum(a for a, _ in cells.values()) == total
                assert sum(b for _, b in cells.values()) == 0
                if not reveal_all:
                    for (votes, y), (a, b) in cells.items():
                        assert b == a * signed_bit(kind, votes, y)
                    counted["routine_triple_signals"] += len(cells)
                    counted["triples"] += 1
                elif size == 3 and kind in ("O", "N"):
                    # Fully auditing an endpoint breaks this particular lower bound.
                    assert max(Q(abs(b), a) for a, b in cells.values()) == 2
                    counted["excluded_fully_audited_endpoints"] += 1
                else:
                    assert all(abs(b) <= a for a, b in cells.values())
                    counted["dominated_fully_labeled_subsets"] += 1
    assert counted["triples"] == 20
    assert counted["dominated_fully_labeled_subsets"] == 40
    return dict(counted)


def gate(n: int, delta: float = 0.01, alpha: float = 0.05) -> dict:
    """Two-sided binomial sign decision. At zero any declaration is wrong."""
    if n < 1 or not 0 < alpha < 1 or abs(delta) > 1:
        raise ValueError("Expected positive n, 0 < alpha < 1, and |delta| <= 1")
    cutoff = int(binom.isf(alpha / 2, n, 0.5))
    tail = float(binom.sf(cutoff, n, 0.5))
    rho = float((alpha / 2 - tail) / binom.pmf(cutoff, n, 0.5))
    assert -1e-8 <= rho <= 1 + 1e-8
    rho = min(1.0, max(0.0, rho))
    p = 0.5 + 0.375 * abs(delta)

    def outcomes(boundary):
        def upper(prob):
            return float(
                binom.sf(cutoff, n, prob) + boundary * binom.pmf(cutoff, n, prob)
            )

        if not delta:
            return 0.0, 2 * upper(0.5)
        return upper(p), upper(1 - p)

    correct, wrong = outcomes(rho)
    strict_correct, strict_wrong = outcomes(0)
    return {
        "n": n,
        "delta": delta,
        "alpha": alpha,
        "cutoff": cutoff,
        "boundary_probability": rho,
        "correct": correct,
        "wrong": wrong,
        "inconclusive": 1 - correct - wrong,
        "strict_correct": strict_correct,
        "strict_wrong": strict_wrong,
        "strict_null": 2 * tail,
    }


def minimum_n(delta: float = 0.01, alpha: float = 0.05, power: float = 0.8) -> int:
    """Optimal randomized sign-test power is nondecreasing by discarding data."""
    if not 0 < abs(delta) <= 1 or not 0 < power < 1:
        raise ValueError("Expected 0 < |delta| <= 1 and 0 < power < 1")
    lo, hi = 0, 1
    while gate(hi, delta, alpha)["correct"] < power:
        lo, hi = hi, hi * 2
    while hi > lo + 1:
        mid = (lo + hi) // 2
        if gate(mid, delta, alpha)["correct"] >= power:
            hi = mid
        else:
            lo = mid
    return hi


def check_gate():
    ns = {str(d): minimum_n(d) for d in (0.005, 0.01, 0.02)}
    assert list(ns.values()) == [558_141, 139_534, 34_883]
    n = ns["0.01"]
    assert gate(n - 1)["correct"] < 0.8 <= gate(n)["correct"]
    strict = next(j for j in range(n, n + 1000) if gate(j)["strict_correct"] >= 0.8)
    assert strict == 139_670
    return {
        "minimum_randomized": ns,
        "previous": gate(n - 1),
        "optimal": gate(n),
        "first_strict_equal_tail": gate(strict),
        "rounded": [gate(140_000, d) for d in (0.0, 0.005, 0.01, 0.02)],
    }


def binary_basis(r, s):
    """Unscaled O, N, M, R terms. N and R signs do not affect their variances."""
    old, new = [1] * r + [0] * (3 - r), [1] * s + [0] * (3 - s)

    def same(i, j, reverse):
        return np.array([i * j, (not reverse) * (i != j), reverse * (i != j), 0, 0])

    def cross(i, j):
        return np.array([i * j, 0, 0, (1 - i) * j, i * (1 - j)])

    def endpoint(x, reverse):
        a = 2 * sum(same(i, j, reverse) for i, j in combinations(x, 2))
        a[0] -= 6 * int(sum(x) == 3)
        return np.tile(a, (9, 1))

    def mixed(x, z, reverse):
        def g(i, k):
            return cross(k, i) if reverse else cross(i, k)

        return np.array(
            [
                3 * (g(i, k) + g(j, k)) - 6 * same(i, j, reverse)
                for i, j in combinations(x, 2)
                for k in z
            ]
        )

    terms = np.stack(
        [
            endpoint(old, False),
            endpoint(new, True),
            mixed(old, new, False),
            mixed(new, old, True),
        ]
    )
    total = np.array([1, -1, 1, -1]) @ terms.sum(axis=1)
    assert total.tolist() == [54 * (int(s == 3) - int(r == 3)), 0, 0, 0, 0]
    return terms


def check_binary():
    """Rational regular-variance certificates for binary tasks, with or without invalids."""
    states = list(product(range(4), repeat=2))
    features = np.stack([binary_basis(r, s) for r, s in states])
    tie = np.eye(3, dtype=int)[[0, 1, 1, 2, 2]]
    arrays = features @ tie
    reduced = np.array([Q(int(x), 6) for x in arrays.flat], dtype=object).reshape(
        arrays.shape
    )
    p = Q("0.255960648577495")
    w = [Q(x) for x in ("0.360884596762475", "0.170010832329133", "0.344034833748961")]
    w.append(1 - sum(w))
    pi = [Q(0)] * len(states)
    for (r, s), weight in zip(((0, 3), (1, 3), (2, 2), (2, 3)), w, strict=True):
        pi[states.index((r, s))] += weight / 2
        pi[states.index((s, r))] += weight / 2

    def covariance(arm):
        mat = reduced[:, arm].reshape(-1, 3)
        masses = np.repeat(np.array(pi, dtype=object), 9) / 9
        centered = mat - masses @ mat
        return centered.T @ (masses[:, None] * centered)

    a, b = covariance(0), covariance(2)
    gram = a / p + b / (1 - p)
    h, j, k = gram[1, 1], gram[1, 2], gram[2, 2]
    det = h * k - j * j
    assert det > 0
    u, v = gram[1, 0], gram[2, 0]
    x = np.array([Q(1), (j * v - k * u) / det, (j * u - h * v) / det], dtype=object)
    assert (gram @ x)[1:].tolist() == [0, 0]
    denominator = max((x @ a @ x) / p**2, (x @ b @ x) / (1 - p) ** 2)
    lower = 4 * (x @ gram @ x) ** 2 / denominator
    centers = np.array([Q("0.135967963822096")] * 2 + [Q("0.400323690648559")] * 2)
    weights = np.array([2 / p] * 2 + [2 / (1 - p)] * 2)
    upper = max(((reduced @ x - centers[:, None]) ** 2).sum(axis=-1) @ weights / 9)
    assert Q("1.644349678615") < lower <= upper < Q("1.644349678616")
    invalid_upper = check_invalid_binary(x[1], x[2], centers, weights)
    assert invalid_upper < lower
    return {
        "regular_lower": float(lower),
        "regular_upper": float(upper),
        "same_constant": float(x[1]),
        "cross_constant": float(x[2]),
        "endpoint_fraction": float(p),
        "max_with_any_invalid": float(invalid_upper),
        "asymmetric_example": check_asymmetry(features, states),
    }


def check_invalid_binary(c, k, centers, weights):
    """All 84 additional count cells. Use truth 0, wrong 1, and invalid -1."""

    def score(i, j, cross=False):
        if INVALID in (i, j):
            if 1 in (i, j):
                return Q(5, 6) if cross else Q(-1, 50)
            return Q(1, 5)
        if i == j:
            return Q(i)
        return k if cross else c

    def terms(x, y):
        same = sum(score(i, j) for i, j in combinations(x, 2)) / 3
        endpoint = same - int(x == (1, 1, 1))
        mixed = [
            (score(i, z, True) + score(j, z, True)) / 2 - score(i, j)
            for i, j in combinations(x, 2)
            for z in y
        ]
        return endpoint, mixed

    triples = list(combinations_with_replacement((INVALID, 0, 1), 3))
    bounds = []
    for old, new in product(triples, repeat=2):
        if INVALID not in old + new:
            continue
        o, m = terms(old, new)
        n, r = terms(new, old)
        assert o - n + (sum(m) - sum(r)) / 9 == contrast(old, new, 0)
        arms = np.array([[o] * 9, [n] * 9, m, r], dtype=object)
        bounds.append(((arms - centers[:, None]) ** 2).sum(axis=-1) @ weights / 9)
    assert len(bounds) == 84
    return max(bounds)


def check_asymmetry(features, states):
    """Illustrative hand-picked law, deliberately asymmetric. No outcomes fitted."""
    pi = np.array([0.01 / 16 + 0.495 * (state in ((0, 2), (1, 2))) for state in states])
    means = np.einsum("ijkl,i->jl", features, pi) / 9
    centered = (features - means[None, :, None, :]) / 6
    inv = np.array([8, 8, 8 / 3, 8 / 3])
    gram = np.einsum("ijkl,ijkm,i,j->lm", centered, centered, pi, inv) / 9

    def optimum(indices):
        basis = np.eye(max(indices) + 1)[indices]
        projected = basis.T @ gram @ basis
        controls = np.linalg.solve(projected[1:, 1:], -projected[1:, 0])
        x = basis @ np.r_[1.0, controls]
        return float(x @ gram @ x)

    tied = optimum([0, 1, 1, 2, 2])
    separate = optimum([0, 1, 2, 3, 3])
    oriented = optimum([0, 1, 2, 3, 4])
    assert oriented < separate < tied
    return {"tied": tied, "separate": separate, "oriented": oriented}


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "full_rows": check_upper(),
                "adversary": check_lower(),
                "binomial": check_gate(),
                "valid_binary": check_binary(),
            },
            indent=2,
        )
    )
