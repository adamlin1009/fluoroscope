"""Check the majority bound using every raw binary response table up to n=7.

The optimizer has no access to the analytic constants or the construction.
Variable i is the fraction of items using table i. Each side receives both
orientations. Constraints on individual judges and joint tables are explicit.
"""

import argparse
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

import numpy as np
from consensus_data import write
from scipy import sparse
from scipy.optimize import linprog

from fluoroscope.order_limits import (
    bound_rows,
    check_rows,
    count_certificate,
    profile_seven,
    proper_limit,
    reversal_limit,
)


def optimize(p, reversed_count, mode):
    """Maximize B minus A over distributions on the full 2^(2n) table set."""
    n = len(p)
    if n not in (3, 5, 7) or not 0 < reversed_count < n:
        raise ValueError("Use 3, 5 or 7 judges with a nontrivial reversal")
    if mode not in ("pairs", "profile", "proper"):
        raise ValueError("Unknown constraints")
    # Binary 1 means correct here. No count compression or block symmetry.
    size = 4**n
    base = np.array(list(product((0, 1), repeat=2 * n)), dtype=np.int8).reshape(
        size, 2, n
    )
    alternative = base.copy()
    alternative[:, :, :reversed_count] = base[:, ::-1, :reversed_count]
    before = base.sum(axis=2)
    after = alternative.sum(axis=2)
    objective = (after > n // 2).mean(1) - (before > n // 2).mean(1)
    rows = [np.ones(size)]
    rhs = [1.0]
    for j in range(n):
        rows.append(base[:, :, j].mean(axis=1))
        rhs.append(float(p[j]))
    for i, j in combinations(range(n), 2):
        # A single joint cell fixes the table given both individual means.
        rows.append(
            (
                base[:, :, i] * base[:, :, j]
                - alternative[:, :, i] * alternative[:, :, j]
            ).mean(1)
        )
        rhs.append(0.0)
    for threshold in [n] if mode == "pairs" else range(n // 2 + 2, n + 1):
        rows.append(
            (np.maximum(before, n - before) >= threshold).mean(1)
            - (np.maximum(after, n - after) >= threshold).mean(1)
        )
        rhs.append(0.0)
    eq = [sparse.csr_matrix(np.array(rows))]
    if mode == "proper":
        # Joint mass at each binary configuration after omitting any one judge.
        for j in range(n):

            def indicator(x, index=j):
                bits = np.delete(x, index, axis=2)
                row = (bits @ (1 << np.arange(n - 1))).ravel()
                return sparse.csr_matrix(
                    (np.repeat(0.5, 2 * size), (row, np.repeat(np.arange(size), 2))),
                    shape=(2 ** (n - 1), size),
                )

            eq.append(indicator(base) - indicator(alternative))
            rhs.extend([0.0] * (2 ** (n - 1)))
    a = sparse.vstack(eq, format="csr")
    r = linprog(-objective, A_eq=a, b_eq=rhs, method="highs")
    if not r.success or np.max(abs(a @ r.x - rhs)) > 1e-8 or r.x.min() < -1e-9:
        raise ArithmeticError("Invalid optimization")
    return float(-r.fun)


def verify():
    output = []
    for n in (3, 5, 7):
        p = F(3, 4)
        for mode in ("pairs", "profile"):
            profile = mode == "profile"
            rows = profile_seven() if profile and n == 7 else bound_rows(n, p)
            ma, mb, u, a, b = check_rows(n, p, rows, full_profile=profile)
            claimed = F(21, 68) if profile and n == 7 else reversal_limit(n, p)
            if mb - ma != claimed:
                raise ArithmeticError("Failed exact construction")
            optima = [optimize([p] * n, h, mode) for h in range(1, n // 2 + 1)]
            if abs(max(optima) - float(claimed)) > 1e-9:
                raise ArithmeticError("Direct optimum differs")
            output.append(
                {
                    "n": n,
                    "mode": mode,
                    "accuracy": str(p),
                    "before": str(ma),
                    "after": str(mb),
                    "gain": str(claimed),
                    "unanimity": str(u),
                    "wrong_before": str(a),
                    "wrong_after": str(b),
                    "risk_before": str(a / u),
                    "risk_after": str(b / u),
                    "response_tables": 4**n,
                    "per_cut_lp": " ".join(
                        str(F(v).limit_denominator(10**6)) for v in optima
                    ),
                }
            )
        for probs in [[p] * n, [F(2, 3), F(4, 5)] + [F(1, 2)] * (n - 2)]:
            observed = optimize(probs, 1, "proper")
            if abs(observed - float(proper_limit(probs))) > 1e-9:
                raise ArithmeticError("Proper marginals incorrect")
        for k in range(17):
            p = F(k, 16)
            a, b, *_ = check_rows(n, p, bound_rows(n, p))
            if b - a != reversal_limit(n, p):
                raise ArithmeticError("Boundary accuracy failure")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    counts = [{"n": n, "count_pairs": count_certificate(n)} for n in range(3, 52, 2)]
    print(sum(r["count_pairs"] for r in counts), "orientation count pairs checked")
    table = verify()
    write(out / "extrema.csv", table)
    write(out / "verification.csv", counts)
    for r in table:
        print(r["n"], r["mode"], r["gain"], r["per_cut_lp"])
