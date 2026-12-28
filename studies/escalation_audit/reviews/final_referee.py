"""Synthetic adversarial checks for final_referee.md. No replay inputs."""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import prod

import numpy as np

from .. import group_sign, protection, veto
from ..bank import Bank
from ..safety import complete_excess, parts


def release(votes):
    return votes[0] if votes[0] >= 0 and len(set(votes)) == 1 else -1


def loss(action, truth):
    return int(action >= 0 and action != truth)


def canonical(row=()):
    if len(row) == 6:
        yield row
        return
    for token in range(-1, max((0, *row)) + 2):
        yield from canonical(row + (token,))


def design(dense):
    """Represent the conditional mixed distribution by 18 equal slots."""
    for i, j in product(range(3), repeat=2):
        u = 1 if dense else (2, 1, 0)[(j - i) % 3]
        for side in [0] * u + [1] * (2 - u):
            if side == 0:
                yield (*(t for t in range(3) if t != i), 3 + j)
            else:
                yield (*(3 + t for t in range(3) if t != j), i)


def profile(row, arms, binary):
    """Count responses by observable code. Fix truth 0 before masking."""
    counts = Counter()
    for a in (row[:3], row[3:]):
        decision = release(a)
        counts["end_auto"] += int(decision >= 0)
        counts["end_loss"] += loss(decision, 0)
        if binary:
            counts["E" + str(a.count(1) % 3)] += 1
        else:
            pair = any(release(pair) > 0 for pair in combinations(a, 2))
            counts["E" + str(int(decision < 0 and pair))] += 1
    for arm in arms:
        a, b, c = (row[i] for i in arm)
        decision = release((a, b, c))
        counts["mix_auto"] += int(decision >= 0)
        counts["mix_loss"] += loss(decision, 0)
        if binary:
            pair = int(a == 1) + int(b == 1)
            code = ("R", "A", "T", "W", "B", "R")[2 * pair + int(c == 1)]
        else:
            code = "B" if decision < 0 and a == b and a > 0 else "R"
        counts[code] += 1
    return tuple(sorted(counts.items()))


def widths(profiles, binary, m):
    """Check the strict and full-completion constructions exactly."""
    ratio = m / (1 - m)
    gap = F(1, 2) if binary else F(1)
    beta = 2 * m / (9 - 2 * m)
    t = max(F(0), min(F(1, 4), 5 * m / (6 - 2 * m) - gap))
    c = (1 - m) * gap
    if binary:
        scores = {
            "E0": -ratio * c,
            "E1": ratio * ((gap - 2 * t) / 3 - c),
            "E2": ratio * ((3 * gap - 2 * t) / 3 - c),
            "R": c,
            "A": c - gap,
            "B": c - gap,
            "T": c + t,
            "W": c + t - gap,
        }
    else:
        scores = {"E0": -ratio * m / 3, "E1": m / 3, "R": m / 3, "B": m / 3 - 1}
    observed = {-ratio * c, c}
    for cells in profiles:
        n = dict(cells)
        cost = m * (F(n["mix_loss"], 18) - F(n["end_loss"], 2))
        mean = sum(
            value * n.get(code, 0) * ((1 - m) / 2 if code[0] == "E" else m / 18)
            for code, value in scores.items()
        )
        assert mean == cost
        au = (1 - m) * n["end_auto"] / 2
        bu = m * n["mix_auto"] / 18
        q = 1 - au - bu
        residual = cost - (bu - ratio * au) * c
        if q:
            observed.add(residual / q)
        else:
            assert not residual
    strict = max(gap, ratio / 3, 5 * m / (6 - 2 * m) if binary else 0)
    complete = max(gap, m * gap + beta * (1 - c))
    assert max(scores.values()) - min(scores.values()) == strict
    assert max(observed) - min(observed) == complete


def check_widths():
    rows = list(canonical())
    assert len(rows) == 3263
    grid = {F(j, 100) for j in range(1, 100)} | {F(9, 13), F(9, 11)}
    for binary in (False, True):
        for dense in (False, True):
            arms = tuple(design(dense))
            assert len(set(arms)) == (18 if dense else 12)
            cells = {
                profile(row, arms, binary)
                for row in rows
                if not binary or max(row) <= 1
            }
            for m in grid:
                widths(cells, binary, m)
    print("Sharp width constructions verified for both designs at", len(grid), "shares")


def check_information():
    """Same early transcript, different full-completion excess score."""
    rows = np.array([[0, 1, 1, 0, 1, 1], [0, 1, 1, 0, 0, 0]])
    for row in rows:
        requested = []

        def ask(i, row=row, requested=requested):
            requested.append(i)
            return row[i]

        assert parts((0, 1, 2), tuple(row[:3]), 0, ask) == (0, 0, 0)
        assert requested == [3]
    full = complete_excess(rows, np.array([0, 0]), 0.5)
    np.testing.assert_allclose(full, [1 / 8, 0], atol=1e-13)


def check_group_test():
    sizes = np.array([3] * 7 + [2])
    signs = Counter()
    for bits in product((-1, 1), repeat=8):
        z = sizes * np.array(bits)
        e = [np.prod(1 + s * group_sign.BETS[:, None] * z / 3, 1) for s in (1, -1)]
        direct = int(e[0].mean() >= 40) - int(e[1].mean() >= 40)
        assert group_sign.decide(z, z, 3) == direct
        signs[direct] += 1
    assert signs == {-1: 1, 0: 254, 1: 1}


def check_buys(bank):
    """Enumerate possible keys on unpurchased rows and every group coin."""
    actions = [(release(x[:3]), release(x[3:])) for x in bank.votes]
    for row in protection.certificates(bank):
        f, conflict = row["rate"], row["buy"] == "conflict"
        decisive = labels = 0
        for bits in product((0, 1), repeat=bank.g):
            p = prod(f if bit else 1 - f for bit in bits)
            low = high = 0
            for (a, b), g, y in zip(actions, bank.group, bank.truth, strict=True):
                bought = (conflict and min(a, b) < 0) or (a != b and bits[g])
                labels += p * bought
                possible = (y,) if bought else range(bank.classes)
                values = [loss(b, k) - loss(a, k) for k in possible]
                low += min(values)
                high += max(values)
            assert low <= bank.change().sum() <= high
            decisive += p * (low > 0 or high < 0)
        np.testing.assert_allclose(
            [row["correct"], row["paid_labels"]], [decisive, labels], atol=1e-13
        )


def check_signs(bank):
    """Allow every compatible key and missing vote for each observed log."""
    for complete, brief in zip(veto.certify(bank), veto.minimal(bank), strict=True):
        r = complete["r"]
        arms = list(combinations(range(3, 6), r))
        counts = np.zeros(3)
        for assignment in product(arms, repeat=bank.g):
            low = high = upper = 0
            for row, g, key in zip(bank.votes, bank.group, bank.truth, strict=True):
                a = release(row[:3])
                v = tuple(row[i] for i in assignment[g])
                h = a < 0 or release(v) != a
                possible = [
                    loss(release(v + extra), y) - loss(a, y)
                    for y in ((key,) if h else range(bank.classes))
                    for extra in product(range(-1, bank.classes), repeat=3 - r)
                ]
                upper += max(possible)
                if h:
                    possible = [loss(release(row[3:]), key) - loss(a, key)]
                low += min(possible)
                high += max(possible)
            counts += (low > 0, high < 0, upper < 0)
        np.testing.assert_allclose(
            [complete["choose_old"], complete["choose_new"], brief["p_certifies_new"]],
            counts / len(arms) ** bank.g,
        )


def check_veto(bank):
    """Integrate the joint assignment lottery, preserving within-group covariance."""
    for r, weight in product(range(4), (1.0, 0.2)):
        reference = veto.profile(bank, r, weight)
        choices = list(combinations(range(3, 6), r))
        arms = [(a, weight / len(choices)) for a in choices]
        if weight < 1:
            arms.append((None, 1 - weight))
        draws = []
        for allocation in product(arms, repeat=bank.g):
            prob = prod(p for _, p in allocation)
            z = calls = added = caught = 0
            for row, g, y in zip(bank.votes, bank.group, bank.truth, strict=True):
                a, b = release(row[:3]), release(row[3:])
                live = allocation[g][0]

                def hit(arm, row=row, a=a):
                    return arm is not None and (
                        not arm or any(row[i] != a for i in arm)
                    )

                h = a < 0 or hit(live)
                calls += 3 + (3 if h else len(live or ()))
                added += int(a >= 0 and h)
                caught += int(h and loss(a, y))
                if h:
                    q = sum(p for arm, p in arms if a < 0 or hit(arm))
                    z += (loss(b, y) - loss(a, y)) / q
            draws.append((prob, z, calls, added, caught))
        p, z, calls, added, caught = np.array(draws).T
        expected = np.array(
            [p @ z, p @ calls, p @ added, p @ caught, np.sqrt(p @ (z - p @ z) ** 2)]
        )
        fields = ("delta", "calls", "added_reviews", "prevented", "assignment_sd")
        np.testing.assert_allclose(
            [reference[f] for f in fields], expected / bank.n, atol=1e-13
        )
    for row in veto.prices(bank):
        if row["match"] == "self" or not row["feasible"]:
            continue
        field = row["match"]
        t = 0.1 if row["comparison"] == "one_10" else 1.0
        assert abs(row[field] - veto.profile(bank, 1, t)[field]) < 1e-12


def check_reversal():
    """Holding both bills and the cases fixed, change only shared assignments."""
    rows = ["111110", "000111", "111000", "000111", "111000", "000111", "000111"]
    rows += ["000001"] * 5 + ["000000"] * 4
    x = np.array([list(map(int, row)) for row in rows])
    paired = np.r_[0, 0, 1, 1, 2, 2, np.arange(3, 13)]
    for g, expected in [(np.arange(16), (11, 14)), (paired, (5, 2))]:
        bank = Bank("synthetic", "turnover", x, np.zeros(16, int), g, 2)
        one, full = veto.profile(bank, 1, 0.5), veto.profile(bank, 3, 1 / 3)
        for row, variance in zip((one, full), expected, strict=True):
            np.testing.assert_allclose(
                [row["delta"], row["calls"], row["added_reviews"]],
                [1 / 16, 4, 1 / 4],
            )
            assert abs((16 * row["assignment_sd"]) ** 2 - variance) < 1e-12


def check_groups():
    check_group_test()
    check_reversal()
    x = np.array(
        [
            [1, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 1],
            [1, 1, 1, 0, 1, 1],
            [-1, 1, 0, 1, 1, 1],
            [1, 1, 1, 2, 2, 2],
            [0, 0, 0, 0, 0, 1],
        ]
    )
    groups = np.array([0, 1, 1, 2, 2, 2])
    for i, sign in enumerate((0, 1, -1)):
        key = np.zeros(6, dtype=int)
        if i:
            key[i - 1] = 1
        bank = Bank("synthetic", "turnover", x, key, groups, 3)
        assert np.sign(bank.change().sum()) == sign
        check_buys(bank)
        check_signs(bank)
        check_veto(bank)
    print("Checked information, grouped signs, purchases, ties and veto pricing")


if __name__ == "__main__":
    check_widths()
    check_information()
    check_groups()
