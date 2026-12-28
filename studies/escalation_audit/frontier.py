"""Sharp regular variance limit indexed by a common handoff ceiling (≥3 answers)."""

from collections import defaultdict
from itertools import permutations

import numpy as np
from scipy.optimize import brentq

from .feedback import NEW, OLD, TWENTY, pair_features


def parameters(cap):
    if not 0 < cap <= 1:
        raise ValueError("cap in (0,1] required")
    h = min(5 / 6, cap)

    def fun(e):
        v = np.sqrt((h / 4 - e / 6) / (e / (1 - e) - 2 * e / 3 - e * e / (9 * (1 - h))))
        t = e * v / (3 * (1 - h))
        c = 0.75 - t / 2 - v
        a = (1 + 2 * c) / 3
        derivative = a * (1 - 2 * e) - 2 * (1 - e) * (0.25 - v * v) / (3 * v)
        return v, t, c, a, derivative

    end = min(0.5, h)
    e = end
    if fun(end)[-1] < -1e-13:
        start = (
            brentq(lambda x: fun(x)[0] - 0.5, end / 2, end, xtol=1e-15)
            if fun(end / 2)[0] > 0.5
            else brentq(lambda x: fun(x)[0] - 0.5, end / 10, end, xtol=1e-15)
        )
        e = brentq(lambda x: fun(x)[-1], start, end, xtol=1e-15)
    v, t, c, a, d = fun(e)
    se = a * np.sqrt(e * (1 - e))
    sm = v * np.sqrt(e / (1 - e))
    p = se / (se + sm)
    b = h - 2 * e * (1 + v) / 3
    w = e * (2 * v / 3 - 1 / 9)
    if min(c, b, w, 1 - b - e - w, 0.5 - t, v - 0.25, 0.5 - v, d) < -2e-11:
        raise ArithmeticError("infeasible certificate")
    upper = 4 * (se + sm) ** 2
    lower = 4 * (b / (4 * v) + e) ** 2 * (1 - e) / e
    if not np.isclose(upper, lower, rtol=1e-11, atol=1e-13):
        raise ArithmeticError("gap between upper and lower")
    return {
        "cap": cap,
        "h": h,
        "e": e,
        "v": v,
        "t": t,
        "F": c,
        "G": 0.5 + t,
        "A": a,
        "p": p,
        "b": b,
        "w": w,
        "coefficient": upper,
        "lower": lower,
    }


def design(cap):
    r = parameters(cap)
    p = r["p"]
    return (p / 2, p / 2) + ((1 - p) / 18,) * 18, (1.0,) + (r["F"],) * 10 + (
        r["G"],
    ) * 8


def law(r):
    """Orbit representative, probability, signed tangent. Truth 0 before permutations."""
    b, w, e, v = (r[k] for k in ("b", "w", "e", "v"))
    for word, mass, der in (
        ("112112", e, 0.0),
        ("111222", w, 0.0),
        ("000111", b, b / (4 * v)),
        ("000000", 1 - e - w - b, 0.0),
        ("111112", 0.0, -e),
    ):
        for sign in (1, -1):
            s = word if sign == 1 else word[3:] + word[:3]
            for left in permutations(s[:3]):
                for right in permutations(s[3:]):
                    for labels in permutations(range(3)):
                        yield (
                            tuple(labels[int(a)] for a in left + right),
                            labels[0],
                            mass / 432,
                            sign * der / 216,
                        )


def certificate(cap):
    """Direct induced signal distributions. Does not assume a symmetric estimator."""
    r = parameters(cap)
    pi, w = design(cap)
    states = list(law(r))
    x = np.array([row[0] for row in states])
    y = np.array([row[1] for row in states])
    q = np.array([row[2] for row in states])
    dq = np.array([row[3] for row in states])
    variance = 0.0
    gradient = 0.0
    for i, arm in enumerate(TWENTY):
        v = x[:, arm]
        esc = np.any(v != v[:, :1], axis=1)
        tab = defaultdict(lambda: np.zeros(2))
        for votes, truth, mass, der in zip(v, np.where(esc, y, -1), q, dq, strict=True):
            tab[(*votes, truth)] += (mass, der)
        info = 0.0
        for mass, der in tab.values():
            if mass > 1e-13:
                info += der**2 / mass
            elif abs(der) > 1e-13:
                raise ArithmeticError("singular observed derivative")
        if not np.isclose(info, r["e"] / (1 - r["e"]), rtol=1e-10, atol=1e-12):
            raise ArithmeticError("triple information")
        endpoint = arm in (OLD, NEW)
        if abs(q @ esc - r["e" if endpoint else "h"]) > 1e-11:
            raise ArithmeticError("incompatible handoff")
        if endpoint:
            gradient += (1 if arm == NEW else -1) * float(
                dq @ ((~esc) & (y != v[:, 0]))
            )
        from .feedback import Feedback

        obs = Feedback(arm, v, np.where(esc, y, -1))
        z = (pair_features(obs) @ w) / (1 if endpoint else 9)
        variance += float(q @ ((z - q @ z) ** 2)) / pi[i]
    if not np.allclose(
        [gradient, variance],
        [2 * (r["e"] + r["b"] / (4 * r["v"])), r["coefficient"]],
        atol=1e-10,
        rtol=1e-10,
    ):
        raise ArithmeticError("unsaturated lower bound")
    return r
