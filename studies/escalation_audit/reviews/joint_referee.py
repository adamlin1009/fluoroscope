"""EA1 joint frontier. Floating searches propose rational certificates.

Run under Python 3.12 with NumPy and SciPy >=1.16. No replay inputs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import combinations, combinations_with_replacement, product
from math import sqrt

import numpy as np
from scipy.optimize import brentq, minimize


def canon(left, right):
    """Forget wrong-answer names, preserving 0 for truth and -1 for invalid."""
    names = {v for v in left + right if v > 0}
    ordered = sorted(names, key=lambda v: (-left.count(v), -right.count(v)))
    ids = {v: i + 1 for i, v in enumerate(ordered)}
    return tuple(sorted(ids.get(v, v) for v in left)), tuple(
        sorted(ids.get(v, v) for v in right)
    )


def rows(wrong, invalid):
    sides = list(combinations_with_replacement(range(-int(invalid), wrong + 1), 3))
    return sorted(
        {
            min(canon(a, b), canon(b, a))
            for a, b in combinations_with_replacement(sides, 2)
        }
    )


def release(votes):
    return votes[0] != -1 and len(set(votes)) == 1


def miss(votes):
    return int(release(votes) and votes[0] != 0)


def signal(majority, other):
    if release(majority + other):
        return (), ()
    return canon(majority, other)


def counts(a, b):
    """18 times old-majority probabilities conditional on the type."""
    cells = Counter({(0, signal(a, ())): 9})
    for pair, third in product(combinations(a, 2), b):
        cells[1, signal(pair, (third,))] += 1
    return cells


def rank_modulo(matrix, prime=1009):
    """Certified lower bound on rank over Q from a prime field."""
    a = matrix.copy() % prime
    i = 0
    for col in range(a.shape[1]):
        pivots = np.flatnonzero(a[i:, col])
        if len(pivots):
            j = i + pivots[0]
            a[[i, j]] = a[[j, i]]
            a[i] = a[i] * pow(int(a[i, col]), -1, prime) % prime
            a[i + 1 :] = (a[i + 1 :] - np.outer(a[i + 1 :, col], a[i])) % prime
            i += 1
    return i


def pair_rule(labels, coeff):
    """Three times type-weighted scores, excluding the orientation sign."""
    if len(coeff) == 4:
        endpoint, mixed, fc, gc = coeff
        fw, gw = fc, gc
    else:
        endpoint, mixed, fc, fw, gc, gw = coeff

    def pair(x, y, c, w):
        if x == y and x != -1:
            return int(x != 0)
        return c if x * y == 0 else w

    values = []
    for typ, (a, b) in labels:
        v = -6 * (mixed if typ else endpoint)
        if a and typ:
            x, y = a
            v += 3 * (
                pair(x, b[0], gc, gw) + pair(y, b[0], gc, gw) - 2 * pair(x, y, fc, fw)
            )
        elif a:
            v += 2 * sum(pair(x, y, fc, fw) for x, y in combinations(a, 2))
        values.append(v)
    return np.array(values)


@dataclass
class Program:
    latent: list
    labels: list
    A: np.ndarray
    B: np.ndarray
    H: np.ndarray
    D: np.ndarray
    typ: np.ndarray
    start: np.ndarray
    basis: np.ndarray


@cache
def program(wrong, invalid=False, common=False):
    """Integer matrices 18A, 18B, 18H and affine coordinates for 3u."""
    latent = rows(wrong, invalid)
    plus = [counts(a, b) for a, b in latent]
    minus = [counts(b, a) for a, b in latent]
    labels = sorted(set().union(*plus, *minus))
    pos = np.array([[cell[k] for k in labels] for cell in plus])
    neg = np.array([[cell[k] for k in labels] for cell in minus])
    A, B = pos - neg, pos + neg
    typ = np.array([j for j, _ in labels])
    H = B @ np.array(
        [[int(j == i and bool(s[0])) for i in range(2)] for j, s in labels]
    )
    D = np.array([miss(b) - miss(a) for a, b in latent])
    dim = 4 if common else 6
    start = pair_rule(labels, np.zeros(dim, dtype=int))
    basis = np.stack(
        [pair_rule(labels, axis) - start for axis in np.eye(dim, dtype=int)], axis=1
    )
    assert np.all(A @ start == 54 * D) and not np.any(A @ basis)
    assert rank_modulo(basis) == dim
    if not common and not invalid:
        assert rank_modulo(A) + dim == len(labels)
    return Program(latent, labels, A, B, H, D, typ, start, basis)


def propose(h, m, pr):
    """Use the solver solely for candidate parameter and population values."""
    B, H, typ = pr.B / 18, pr.H / 18, pr.typ
    start, basis = pr.start / 3, pr.basis / 3
    dim = basis.shape[1]
    x = np.r_[0.0, 2.0, 1 / m, min(0.5, m), 0.0, 0.0, 0.5 * np.ones(dim - 2)]
    objective = np.r_[1.0, h, h, 0.0, np.zeros(dim)]

    def unpack(x):
        r = x[3]
        return np.where(typ, r, 1 - r), start + basis @ x[4:]

    def constraint(x):
        p, u = unpack(x)
        return x[0] + H @ x[1:3] - B @ (u * u / p)

    def jacobian(x):
        p, u = unpack(x)
        return np.column_stack(
            (
                np.ones(len(B)),
                H,
                B @ ((2 * typ - 1) * (u / p) ** 2),
                -2 * (B * (u / p)) @ basis,
            )
        )

    return minimize(
        lambda z: objective @ z,
        x,
        jac=lambda _: objective,
        bounds=[(None, None), (0, None), (0, None), (1e-8, min(m, 1 - 1e-8))]
        + [(None, None)] * dim,
        method="SLSQP",
        constraints={"type": "ineq", "fun": constraint, "jac": jacobian},
        options={"ftol": 1e-13, "maxiter": 1000},
    )


def rational(values):
    return np.array([F(f"{x:.14f}") for x in values], dtype=object)


def upper(h, m, pr, candidate):
    """Take the exact smallest epigraph intercept for this rounded score."""
    x = rational(candidate.x)
    prices = np.maximum(x[1:3], F(0))
    r = min(x[3], m)
    assert 0 < r < 1
    p = np.where(pr.typ, r, 1 - r)
    u = (pr.start + pr.basis @ x[4:]) / 3
    assert np.all(pr.A @ u == 18 * pr.D)
    intercept = max(pr.B @ (u * u / p) - pr.H @ prices) / 18
    return intercept + h * sum(prices)


def exact_solve(a, b):
    """Solve a small positive definite system over the rationals."""
    z = np.column_stack((a, b)) * F(1)
    for i in range(len(b)):
        z[i] = z[i] / z[i, i]
        for j in range(len(b)):
            if j != i:
                z[j] -= z[i] * z[j, i]
    return z[:, -1]


def lower(h, m, pr, candidate):
    """An exact feasible population and a vector orthogonal to every score change."""
    assert pr.latent[0] == ((0, 0, 0), (0, 0, 0))
    pop = np.maximum(rational(candidate.multipliers), F(1, 10**18))
    pop /= sum(pop)
    # Make near-binding caps exact by nudging large masses if possible.
    active = candidate.x[1:3] > 1e-7
    balance = np.vstack((np.ones(len(pop), dtype=int), pr.H.T[active]))
    target = np.array([F(1)] + [18 * h] * int(sum(active)), dtype=object)
    pivots = []
    for i in np.argsort(-candidate.multipliers):
        if rank_modulo(balance[:, pivots + [i]]) > len(pivots):
            pivots.append(i)
        if len(pivots) == len(target):
            cut = balance[:, pivots]
            adjusted = pop.copy()
            adjusted[pivots] += cut.T @ exact_solve(cut @ cut.T, target - balance @ pop)
            if min(adjusted) > 0:
                pop = adjusted
            break
    pop *= min(F(1), 18 * h / max(pr.H.T @ pop))
    pop[0] += 1 - sum(pop)
    assert all(isinstance(x, F) for x in pop)
    assert min(pop) > 0 and sum(pop) == 1 and max(pr.H.T @ pop) <= 18 * h
    prob = (pr.B.T @ pop) / 18
    r = min(m, F(f"{candidate.x[3]:.14f}"))
    w = prob / np.where(pr.typ, r, 1 - r)
    basis = pr.basis
    coeff = exact_solve(basis.T @ (basis * w[:, None]), -basis.T @ (pr.start * w))
    u = (pr.start + basis @ coeff) / 3
    q = w * u
    assert not np.any(basis.T @ q)
    info = [sum((q * q / prob)[pr.typ == t]) for t in (0, 1)]
    return (q @ u) ** 2 / max(info[0], (1 - m) * info[0] + m * info[1])


def certificate(h, m, common=False):
    """Sandwich every eligible alphabet from three valid names upwards."""
    h, m = F(str(h)), F(str(m))
    small = program(2, common=common)
    big = program(6, common=common)
    trial = propose(float(h), float(m), small)
    low = lower(h, m, small, trial)
    candidates = [trial, propose(float(h), float(m), big)]
    candidate = min(candidates, key=lambda x: upper(h, m, big, x))
    high = upper(h, m, big, candidate)
    enlarged = upper(h, m, program(6, invalid=True, common=common), candidate)
    assert high == enlarged and isinstance(high, F) and isinstance(low, F)
    assert 0 <= high - low < F(1, 10**6)
    print(
        f"{float(h):.2f} {float(m):.2f} {float(low):.12f} {float(high):.12f} gap {float(high - low):.2g}",
        "common" if common else "",
    )
    return low, high


@dataclass
class Point:
    h: float
    v: float
    e: float
    t: float
    g: float
    A: float
    r: float
    ie: float
    im: float
    K: float


def point(h, v):
    """Parameterization of the second analytic branch."""

    def t_at(e):
        return min(0.5, e * v / (3 * (1 - h)))

    def slope(e):
        return (2.5 - t_at(e) - 2 * v) * (1 - 2 * e) / 3 - 2 * (1 - e) * (
            0.25 - v * v
        ) / (3 * v)

    u = min(h, 0.5)
    e = u if slope(u) >= 0 else brentq(slope, 0, u, xtol=1e-15)
    t = t_at(e)
    g = min(h, 1 - 2 * e * v / 3)
    A = (2.5 - t - 2 * v) / 3
    r = v / (v + A * (1 - e))
    ie = e / (1 - e)
    im = e * e / (9 * (1 - g)) + (g - 2 * e / 3) / (4 * v * v) + 2 * e / 3
    K = (g + 2 * e * (5 * v - 1) / 3) / r
    return Point(h, v, e, t, g, A, r, ie, im, K)


def transition(h):
    def diff(v):
        z = point(h, v)
        return z.im - z.ie

    return 0.5 if diff(0.5) >= 0 else brentq(diff, 0.25, 0.5, xtol=1e-15)


def verify_point(z):
    """Reconstruct the witness and check the score, cap and row inequalities."""
    h, v, e, t, g, A, r = z.h, z.v, z.e, z.t, z.g, z.A, z.r
    pr = program(2)
    pop = np.zeros(len(pr.latent))
    deriv = np.zeros_like(pop)
    b = g - 2 * e * (1 + v) / 3
    for left, right, mass, rate in [
        ("112", "112", e / 2, 0),
        ("112", "122", e / 2, 0),
        ("111", "222", 2 * e * v / 3 - e / 6, 0),
        ("000", "111", b, b / (4 * v)),
        ("000", "000", 1 - g - e / 6, 0),
        ("112", "111", 0, e),
    ]:
        a, c = tuple(map(int, left)), tuple(map(int, right))
        fwd, rev = canon(a, c), canon(c, a)
        index = pr.latent.index(min(fwd, rev))
        pop[index] += mass
        deriv[index] += 2 * rate if fwd < rev else -2 * rate
    assert min(pop) >= -1e-13 and abs(sum(pop) - 1) < 1e-13
    assert max(abs(pop @ pr.H / 18 - [e, g])) < 1e-13
    prob, flow = pop @ pr.B / 18, deriv @ pr.A / 18
    coeff = [e * A, t, 0.75 - t / 2 - v, 0.5 + t]
    score = pair_rule(pr.labels, coeff) / 3 / np.where(pr.typ, r, 1 - r)
    assert max(abs(prob * score - 2 * v * flow / r)) < 1e-12
    assert abs(2 * v / r * (deriv @ pr.D) - z.K) < 1e-12
    assert z.im >= z.ie - 1e-12
    assert abs((2 * v / r) ** 2 * ((1 - r) * z.ie + r * z.im) - z.K) < 1e-12

    full = program(6, invalid=True)
    u = pair_rule(full.labels, coeff) / 3
    cost = full.B @ (u * u / np.where(full.typ, r, 1 - r)) / 18
    intercept = 4 * ((A * e) ** 2 / (1 - r) + t * t / r)
    price = [
        4 * (A * A * (1 - 2 * e) / (1 - r) - 2 * (0.25 - v * v) / (3 * r)),
        (1 - 4 * t * t) / r,
    ]
    assert min(price) > -1e-12 and abs(intercept + h * sum(price) - z.K) < 1e-12
    assert max(cost - intercept - full.H @ price / 18) < 1e-12


def check_small_shares():
    """On multiplying risk by r only r/(1-r) remains, increasing through 9/32."""
    pr = program(6, invalid=True)
    u = pair_rule(pr.labels, [F(0), F(0), F(1, 2), F(1, 2)]) / 3
    assert np.all(pr.A @ u == 18 * pr.D)
    paid = pr.B @ (u * u * np.where(pr.typ, F(1), F(9, 32)))
    assert np.all(paid <= pr.H[:, 1])
    for other in [(0, 0, 0), (1, 1, 1)]:
        index = pr.latent.index(tuple(sorted(((0, 1, 1), other))))
        assert paid[index] == pr.H[index, 1]


def check_scalar():
    caps = [
        1e-5,
        (37 - sqrt(601)) / 64,
        5 / 6,
        0.99999,
        *np.arange(1, 100) / 100,
    ]
    for h in caps:
        end = transition(h)
        assert abs(point(h, end).ie - point(h, end).im) < 1e-12
        left = point(h, 0.25).r
        assert 3 / 11 <= left <= 1 / 3
        last = 0
        for v in np.linspace(0.25, end, 17):
            z = point(h, v)
            assert z.r > last
            last = z.r
            verify_point(z)
            if h <= (37 - sqrt(601)) / 64:
                assert abs(left - 9 / (33 - 25 * h)) < 1e-12
                closed = h / (3 * z.r) + 25 * h * (1 - h) / (9 - (3 + 5 * h) * z.r)
                assert abs(closed - z.K) < 1e-12
        if h <= (37 - sqrt(601)) / 64:
            assert (
                abs(last - 9 / (3 + 5 * h + 5 * sqrt(3 * (1 - h) * (3 + 5 * h))))
                < 1e-12
            )
    print(
        f"Verified {17 * len(caps)} branch points against {len(program(6, True).latent)} latent groups each."
    )


if __name__ == "__main__":
    check_small_shares()
    check_scalar()
    full = {}
    for cap in [0.10, 0.23, 0.25, 0.28, 0.30, 0.40, 0.80]:
        full[cap] = certificate(0.05, cap)
    low, high = full[0.25]
    assert F(".21171092") < low <= high < F(".21171094")
    low, high = certificate(0.05, 0.25, common=True)
    assert F(".21238446") < low <= high < F(".21238449")
    assert full[0.1][0] <= F(1, 2) <= full[0.1][1]
    for h, m in [(0.30, 0.25), (0.60, 0.38), (0.80, 0.35), (0.99, 0.30)]:
        certificate(h, m)
