"""EA1 synthetic checks. Run with Python 3.12 from the repository root.

Uses only the standard library. No input files, random draws, or data access.
The calculations below are population identities, not performance estimates.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod
from typing import NamedTuple


class Panel(NamedTuple):
    roles: tuple[int, ...]
    k: int


def project(v, roles):
    return tuple(v[r] for r in roles)


def action(votes, k):
    if None in votes:
        return None
    winner, count = Counter(votes).most_common(1)[0]
    return winner if count >= k else None


def loss(answer, truth):
    return int(answer is not None and answer != truth)


def edge(a, b):
    t = max(len(p.roles) - p.k for p in (a, b))
    return len(set(a.roles).intersection(b.roles)) > 2 * t


def unique_threshold(votes, k):
    qualified = [x for x, count in Counter(votes).items() if count >= k]
    return qualified[0] if len(qualified) == 1 else None


def in_signal_span(panels, classes=2):
    return all(truth_column_test(panels, classes, y) for y in range(1, classes))


def truth_column_test(panels, classes, y):
    """Exact row reduction for valid votes, truth y compared with zero.

    The unknowns multiply indicators of escalated vote patterns. Taking the
    difference between the two truth columns removes arbitrary vote-only terms.
    """
    d = 1 + max(max(p.roles) for p in panels)
    pivots = {}
    for v in product(range(classes), repeat=d):
        votes = [project(v, p.roles) for p in panels]
        a = [unique_threshold(w, p.k) for w, p in zip(votes, panels, strict=True)]
        row = {(i, votes[i]): F(1) for i, x in enumerate(a) if x is None}
        rhs = F(sum((-1) ** i * (loss(x, y) - loss(x, 0)) for i, x in enumerate(a[:2])))
        while row:
            j = min(row)
            scale = row.pop(j)
            if j not in pivots:
                pivots[j] = ({k: x / scale for k, x in row.items()}, rhs / scale)
                break
            basis, val = pivots[j]
            for k, x in basis.items():
                row[k] = row.get(k, F(0)) - scale * x
                if not row[k]:
                    del row[k]
            rhs -= scale * val
        else:
            if rhs:
                return False
    return True


def graph_checks():
    count = 0
    for n, m in product(range(1, 6), repeat=2):
        for t, u, s in product(
            range((n + 1) // 2), range((m + 1) // 2), range(min(n, m) + 1)
        ):
            a = Panel(tuple(range(n)), n - t)
            b = Panel(tuple(range(n - s, n - s + m)), m - u)
            assert in_signal_span([a, b]) == edge(a, b), (a, b)
            count += 1
    print(f"Binary two-arm designs (sizes 1–5): {count}")
    arms = [Panel(r, 3) for r in combinations(range(6), 4)]
    count = 0
    for a, b, c in combinations(arms, 3):
        for x, y, z in ((a, b, c), (a, c, b), (b, c, a)):
            connected = edge(x, y) or (edge(x, z) and edge(y, z))
            assert in_signal_span([x, y, z]) == connected
            count += 1
    print(f"Binary three-arm contrasts (3-of-4 on six roles): {count}")


def minimum_overlap(n, k, classes):
    return 1 + min(n - 1, classes * (k - 1), 2 * (n - k))


def submajority_check():
    profiles = 0
    pairs = 0
    for classes in (2, 3, 4):
        for n in range(1, 8):
            for k in range(1, n + 1):
                q = minimum_overlap(n, k, classes)
                possible = defaultdict(set)
                for v in product(range(classes), repeat=n):
                    x = unique_threshold(v, k)
                    if x is not None:
                        possible[v[: q - 1]].add(x)
                        tallies = Counter(v[:q])
                        assert tallies[x] > max(
                            tallies[j] for j in range(classes) if j != x
                        )
                assert any(len(xs) > 1 for xs in possible.values())
                profiles += 1
        if classes <= 3:
            configs = [(n, k) for n in range(1, 5) for k in range(1, n + 1)]
            for (n, k), (m, other) in product(configs, repeat=2):
                for s in range(min(n, m) + 1):
                    a = Panel(tuple(range(n)), k)
                    b = Panel(tuple(range(n - s, n - s + m)), other)
                    need = max(
                        minimum_overlap(n, k, classes),
                        minimum_overlap(m, other, classes),
                    )
                    assert in_signal_span([a, b], classes) == (s >= need)
                    pairs += 1
    print(
        f"Unique-threshold projections: {profiles} configurations, {pairs} two-arm designs"
    )


def mixed_check():
    p = Panel((0, 2, 4, 6), 3)
    h = Panel((0, 1, 2, 3, 4, 5), 4)
    q = [
        Panel(r, len(r)) for r in ((1, 2, 4, 5), (1, 3, 4, 5), (0, 3, 4, 5), (0, 2, 5))
    ]
    assert all(not edge(p, a) for a in [h, *q])
    assert all(not edge(h, a) for a in q)
    assert all(edge(a, b) for a, b in combinations(q, 2))
    assert in_signal_span([p, *q, h])
    assert not in_signal_span([p, *q])
    terms = []
    for i, j, k in product((0, 1), repeat=3):
        triple = (i, 2 + j, 4 + k)
        owner = next((l for l, a in enumerate(q) if set(triple) <= set(a.roles)), None)
        assert (owner is None) == (i == j == k == 0)
        terms.append((triple, (-1) ** (i + j + k), owner))

    count = 0
    for v in product((None, 0, 1, 2, 3), repeat=7):
        ap, ah, *aq = [action(project(v, a.roles), a.k) for a in (p, h, *q)]
        triples = [(action(project(v, r), 2), s, owner) for r, s, owner in terms]
        for y in range(4):
            f = [loss(answer, y) for answer, _, _ in triples]
            common = loss(v[5], y)
            alt = sum(s * f[l] for l, (_, s, _) in enumerate(triples))
            assert ah is None or alt == 0
            estimate = alt if ah is None else 0
            for l, (_, s, owner) in enumerate(triples):
                if owner is not None and aq[owner] is None:
                    estimate -= s * (f[l] - common)
            estimate -= (ap is None) * f[0]
            estimate += (aq[0] is None) * common
            assert estimate == loss(ap, y) - loss(aq[0], y)
            count += 1
    print(f"Mixed-threshold identity (four answers plus invalid): {count} states")


def signed_table(d, h):
    """Uniform within each selected Hamming layer, positive-side sum one."""
    layers = [*range(h + 1), *range(d - h, d + 1)]
    weight = {j: F(1, prod(j - k for k in layers if k != j)) for j in layers}
    z = sum(weight[j] for j in range(h + 1))
    return {
        v: weight.get(sum(v), F(0)) / (z * comb(d, sum(v)))
        for v in product((0, 1), repeat=d)
    }


def marginal(table, roles):
    result = defaultdict(F)
    for v, m in table.items():
        result[project(v, roles)] += m
    return dict(result)


def cut_check(h):
    c = 2 * h + 1
    d = c + 3
    panels = [
        Panel((*range(c), c), h + 2),
        Panel((*range(c), c + 1), h + 2),
        Panel((*range(c - 2), c, c + 1, c + 2), h + 2),
        Panel((*range(1, c - 1), c, c + 1, c + 2), h + 2),
    ]
    nu = signed_table(d, h)
    for r in combinations(range(d), 2 * h):
        assert not any(marginal(nu, r).values())
    remainder = nu.copy()
    for p in panels[:2]:
        m = marginal(remainder, p.roles)
        for v in remainder:
            remainder[v] -= m[project(v, p.roles)] / 2 ** (d - len(p.roles))
    mu = {v: nu[v] - remainder[v] for v in nu}
    for i, p in enumerate(panels):
        m = marginal(mu, p.roles)
        if i < 2:
            assert m == marginal(nu, p.roles)
        else:
            assert not any(m.values())

    def world(sign):
        feedback = defaultdict(F)
        risks = [F(0)] * len(panels)
        base = F(1, 2 ** (d + 1))
        eps = base / (2 * max(map(abs, mu.values())))
        for v, m in mu.items():
            for y in (0, 1):
                prob = base + sign * (2 * y - 1) * eps * m
                assert prob > 0
                for i, p in enumerate(panels):
                    w = project(v, p.roles)
                    a = action(w, p.k)
                    feedback[i, w, y if a is None else None] += prob
                    risks[i] += prob * loss(a, y)
        assert sum(feedback.values()) == len(panels)
        assert risks[0] - risks[2] == 2 * sign * eps
        return feedback, risks[0] - risks[2]

    left, x = world(1)
    right, y = world(-1)
    assert left == right and x == -y and x > 0
    print(f"Equal-budget cut t={h}, identical logs, contrasts +/−{x}")


def split_check():
    """No conflicting simultaneous releases, yet opposite endpoint rankings."""

    def world(flip):
        logs = defaultdict(F)
        risks = [F(0), F(0)]
        for v, y in [((0, 1, r, r), r ^ flip) for r in (0, 1)] + [((0, 0, 1, 1), 1)]:
            for i, (votes, k) in enumerate(((v[:2], 2), (v, 3))):
                a = action(votes, k)
                logs[i, votes, y if a is None else None] += F(1, 3)
                risks[i] += F(loss(a, y), 3)
        return logs, risks[1] - risks[0]

    first, low = world(0)
    second, high = world(1)
    assert first == second and high == -low == F(1, 3)
    print(f"No conflicting simultaneous releases, contrasts +/−{high}")


def pair_extension_check():
    """One-dissent arms can match any marked roles' required pair shifts."""
    count = 0
    for d in range(3, 8):
        for marked in product((0, 1), repeat=d):
            table = defaultdict(F)
            for i, active in enumerate(marked):
                one = tuple(int(i == j) for j in range(d))
                table[one] += F(active, 2)
                table[tuple(1 - v for v in one)] -= F(active, 2)
                table[(0,) * d] -= F(active, 2)
                table[(1,) * d] += F(active, 2)
            assert not sum(table.values())
            assert all(action(v, d - 1) is not None for v in table)
            for a, b in combinations(range(d), 2):
                m = marginal(table, (a, b))
                for x, y in product((0, 1), repeat=2):
                    expected = F((2 * x - 1) * marked[a] + (2 * y - 1) * marked[b], 2)
                    assert m.get((x, y), 0) == expected
            count += 1
    print(f"Pairwise compatibility extensions: {count}")


def marginal_stability_check():
    """Three shared roles in two 4-of-5 panels, only pairwise stability."""
    nu = signed_table(5, 1)
    for r in combinations(range(3), 2):
        assert not any(marginal(nu, r).values())
    assert any(marginal(nu, range(3)).values())

    def arm(sign):
        feedback = defaultdict(F)
        risk = F(0)
        for v, m in nu.items():
            a = action(v, 4)
            for y in (0, 1):
                prob = F(1, 64) + sign * (2 * y - 1) * m / 128
                assert prob > 0
                feedback[v, y if a is None else None] += prob
                risk += prob * loss(a, y)
        return feedback, risk

    first, high = arm(1)
    second, low = arm(-1)
    reference, base = arm(0)
    assert first == second == reference and high - base == base - low > 0
    print(f"Stable truth and pair marginals only, contrasts +/−{high - base}")


def bridge_check():
    def world(drift=False, noise=False, noisy_design=False):
        logs = defaultdict(F)
        risks = [F(0)] * 3
        bias_terms = [F(0)] * 3
        for name, q in (("shared", 87), ("review", 10), ("one", 1), ("hidden", 2)):
            for y in (0, 1):
                z = 1 - y
                a, c, b, d = (y,) * 4
                if name == "review":
                    a, c, b, d = y, z, z, y
                if name == "one":
                    a, c, b, d = (y, y, z, z) if noisy_design else (z, y, z, z)
                votes = [(a, c), (b, d), (a, b)]
                if drift and name == "hidden":
                    votes[0] = (z, z)
                truth = z if name == "one" and noise else y
                w = F(q, 200)
                for i, v in enumerate(votes):
                    answer = action(v, 2)
                    logs[name, i, v, y if answer is None else None] += w
                    risks[i] += w * loss(answer, truth)
                    if answer is None:
                        scores = (
                            loss(v[0], y),
                            -loss(v[0], y),
                            loss(v[1], y) - loss(v[0], y),
                        )
                        bias_terms[i] += w * scores[i]
        return logs, risks[1] - risks[0], sum(bias_terms)

    for mode in ("drift", "noise"):
        a, b, c = world(noisy_design=mode == "noise")
        x, y, z = world(
            drift=mode == "drift", noise=mode == "noise", noisy_design=mode == "noise"
        )
        assert a == x and b == c == z == -y == F(1, 100)
        print(f"Identical logs with {mode}, contrasts +/−{b}, bridge estimate {c}")


if __name__ == "__main__":
    graph_checks()
    submajority_check()
    mixed_check()
    for budget in (1, 2, 3):
        cut_check(budget)
    split_check()
    pair_extension_check()
    marginal_stability_check()
    bridge_check()
