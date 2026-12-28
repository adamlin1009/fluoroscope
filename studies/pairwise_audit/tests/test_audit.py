"""Auditing from co-assigned pair summaries, with exhaustive and adversarial fixtures."""

from collections import Counter, defaultdict
from itertools import product
import pytest
from studies.pairwise_audit import audit
from studies.pairwise_audit.reviews import direct


def test_all_pair_reconstructions():
    distinct = {}
    ordinary = defaultdict(set)
    for row in product(audit.OUTCOMES, repeat=3):
        p = audit.aligned(row)
        if p not in distinct:
            distinct[p] = audit.reconstruct(p)
        counts = distinct[p]
        for name, law in direct.LAWS.items():
            if name in counts:
                hist = Counter(direct.votes(row, law))
                assert tuple(hist[x] for x in audit.OUTCOMES) == counts[name]
        # Recover the entire signed joint shift by a centered product of indicators.
        for target, a, b in zip(audit.OUTCOMES, counts["A"], counts["B"], strict=True):
            factors = [
                [3 * int(v == t) - r.count(t) for v in r] for t, r in zip(target, row, strict=True)
            ]
            assert sum(i * j * k for i, j, k in zip(*factors, strict=True)) == 3 * (2 * a - b)
        signature = tuple(r.count(v) for r in row for v in audit.VOTES)
        ordinary[signature].add(2 * counts["A"][0] - counts["B"][0])
    assert len(distinct) == 3654
    assert len(ordinary) == 1000
    # The wrong-NO mass varies iff all three NO-indicator rows vary.
    for sig, gaps in ordinary.items():
        vary = all(0 < sig[i] < 3 for i in (0, 3, 6))
        assert (min(gaps) < 0 < max(gaps)) == vary
        if not vary:
            assert gaps == {0}


def test_limits_of_alignment():
    # The first two pairs (12,13) and all single marginals agree.
    x = ((0, 1, 1), (1, 0, 1), (1, 0, 1))
    y = (*x[:2], (1, 1, 0))
    assert audit.aligned(x)[:2] == audit.aligned(y)[:2]
    assert audit.change(audit.aligned(x))["unanimous_no"] == -1
    assert audit.change(audit.aligned(y))["unanimous_no"] == 2
    # Common relabeling loses the orientation of an indexed cycle.
    z = tuple((r[1], r[0], r[2]) for r in x)
    assert audit.aligned(x) == audit.aligned(z)
    assert direct.panel(x, 1)["B+"] != direct.panel(z, 1)["B+"]
    # Four equally weighted positions have a parity counterexample already.
    even, odd = tuple(
        tuple(s for s in product(range(2), repeat=3) if sum(s) % 2 == k) for k in (0, 1)
    )
    for i, j in audit.PAIRS:
        assert Counter((v[i], v[j]) for v in even) == Counter((v[i], v[j]) for v in odd)
    assert (0, 0, 0) in even and (0, 0, 0) not in odd


def test_corrupt_margins_fail_closed():
    with pytest.raises(ValueError):
        audit.aligned(((1, 0, True),) * 3)
    with pytest.raises(ValueError):
        audit.reconstruct([[0] * 9] * 3)
    equal = (1, 0, 0, 0, 2, 0, 0, 0, 0)
    different = (0, 1, 0, 1, 1, 0, 0, 0, 0)
    with pytest.raises(ValueError):
        audit.reconstruct([equal, equal, different])
    assert audit.change(audit.aligned(((1, 1, 0),) * 3)) == dict(
        yes=4, no=-4, deferred=0, unanimous_no=2, unanimous_yes=-2
    )


def test_label_free_bounds_combine_both_writers_first():
    from studies.pairwise_audit.estimates import PUBLIC, WRITERS
    from studies.pairwise_audit.coassignment import bounds

    # The two writers take complementary positions on every valid split.
    # The labels matter to individual writers but cancel in the paired difference.
    data = []
    for t in PUBLIC:
        for i, w in enumerate(WRITERS):
            d = (i, i, 1 - i, i, i, i)
            data.append((t, 0, w, d, (d,) * 3))
    estimates = bounds(data)
    for row in estimates:
        assert row["remaining_width"] == 0
        assert row["resolved"] == 0
    assert estimates[2]["minimum"] == estimates[2]["maximum"] == 0
    with pytest.raises(ValueError):
        bounds(data[:-1])


def test_a_reference_independent_signed_contribution_with_failures():
    effect = audit.change(audit.aligned(((0, 0, 1), (0, 0, 1), (0, 1, None))))
    assert effect["unanimous_yes"] == effect["unanimous_no"] == -1


def test_no_unrealizable_pair_tables_accepted():
    """Check even consistent row marginals cannot license a fictitious joint."""
    groups = {}
    for s in product(range(9), repeat=3):
        h = tuple(s.count(i) for i in range(9))
        u = tuple(sum(h[k : k + 3]) for k in (0, 3, 6))
        v = tuple(sum(h[j::3]) for j in range(3))
        groups.setdefault((u, v), set()).add(h)
    checks = accepted = 0
    for (a, b), ab in groups.items():
        for (s, c), ac in groups.items():
            if a != s:
                continue
            for key in product(ab, ac, groups[b, c]):
                checks += 1
                try:
                    audit.reconstruct(key)
                except ValueError:
                    continue
                accepted += 1
    assert (checks, accepted) == (6102, 3654)
