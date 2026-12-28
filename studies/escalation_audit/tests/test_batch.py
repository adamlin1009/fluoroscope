"""Check genuine one-log decisions against the randomization simulator."""

import itertools

import numpy as np
import pytest

from studies.escalation_audit.bank import Bank
from studies.escalation_audit.batch import STAKES, coin, combine, decide, menu
from studies.escalation_audit.batch_replay import draws, laws, witness
from studies.escalation_audit.feedback import TWENTY
from studies.escalation_audit.reviews.coin_referee import tables
from studies.escalation_audit.sensitivity import changing, contributions


def test_select_from_realized_endpoint_logs():
    # One-sided release opportunities plus two unobserved conflicts. The
    # conflicting rows never affect signs, even if their true answers change.
    group = np.array([0, 0, 0, 1, 2, 3, 3, 4, 4, 4, 4])
    d = np.array([1, -1, 0, 1, -1, -1, 0, 0, 1, 1, -1])
    k = np.array([2, 1, 2, 3, 3, 1, 0, 1, 2, 2, 1])
    p = np.array([0.5, 0.5])
    pos = (d == 1) & (k == 2)
    neg = (d == -1) & (k == 1)
    z = 2 * np.stack([pos.astype(int), -neg.astype(int)])
    tests, L = laws(group, z, p, 2, d, "endpoint", k)
    other = d.copy()
    other[k == 3] *= -1
    np.testing.assert_array_equal(L, laws(group, z, p, 2, other, "endpoint", k)[1])
    n = np.bincount(group)

    def counts(b):
        return np.bincount(group[b], minlength=len(n))

    ix = np.arange(len(n))
    for a in itertools.product((0, 1), repeat=len(n)):
        x = z[np.array(a)[group], np.arange(len(d))]
        plus, minus = counts(x == 2), counts(x == -2)
        direct = combine(L[ix, a].sum(0))
        # Check all dissimilar cap/arm patterns independent of decisions.
        for i, t in enumerate(tests):
            chosen = decide(
                t,
                2 * (plus - minus),
                n,
                2,
                counts(k == 3),
                mode="endpoint",
                arms=a,
                plus=plus,
                minus=minus,
                caps=(counts(k == 2), counts(k == 1)),
            )
            assert chosen == direct[i]
    with pytest.raises(ValueError):
        decide(
            "direct", [2], [1], 2, [0], plus=[1], minus=[0], mode="endpoint", arms=[1]
        )


def test_group_factor_feasible_states():
    for r in (1, 2, 4, 9, 16):
        for lam in STAKES:
            u, w = tables(r, lam)
            a, b = menu(r, r, r, lam)
            for i in range(r + 1):
                for j in range(r - i + 1):
                    g, s = coin(i, j, r, lam)
                    assert g == pytest.approx(u[i] * w[j] / u[0], abs=1e-10)
                    assert g <= s + 1e-10
                    assert (a[i] + b[j]) / 2 <= np.exp(lam * (i - j)) + 1e-10
                    assert s <= 2 * np.exp(lam * (i - j)) - u[0] + 1e-10


def test_pricing_the_assignment_and_nonexchangeable_null():
    assert all(r["positive"] + r["negative"] == 0 for r in witness())
    d = np.repeat([1, -1], 48)
    g = np.repeat(np.arange(6), 16)
    tests, L = laws(g, np.stack([d * 2, d * 0]), np.array([0.5, 0.5]), 2, d, "paired")
    chosen = []
    for row in itertools.product((0, 1), repeat=6):
        k = tests.index("geometric")
        chosen.append((sum(row), combine(L[np.arange(6), row, k].sum(0))))
    assert sum(bool(x) for _, x in chosen) == 2
    assert np.mean([x != 0 for n, x in chosen if n == 3]) == 0.1
    result = draws(L, np.array([0.5, 0.5]), 50000, 53101)
    assert abs((result[:, k] != 0).mean() - 2 / 64) < 0.004


def test_sharp_label_changes_include_all_answer_tokens():
    # For three classes every integer extreme agrees with explicit key sets.
    for v in itertools.product((-1, 0, 1, 2), repeat=6):
        acts = [v[a] if v[a] == v[b] == v[c] else -1 for a, b, c in TWENTY]
        for mode in ("both_votes", "uniform_mix", "either_handoff"):

            def x(keys, mode=mode, acts=acts):
                loss = [int(y >= 0 and y not in keys) for y in acts]
                if mode == "uniform_mix":
                    return sum(loss[2:]) - 9 * sum(loss[:2])
                return (loss[1] - loss[0]) * int(
                    mode != "either_handoff" or -1 in acts[:2]
                )

            one = [x([k]) for k in range(3)]
            extra = [x(q) for q in ([0], [0, 1], [0, 2], [0, 1, 2])]
            assert contributions(acts, 0, mode) == (
                one[0],
                min(one),
                max(one),
                min(extra),
                max(extra),
            )


def test_group_attack_counts_multiple_labels_once():
    v = np.array([[0, 1, 1, 1, 1, 1]] * 2 + [[0, 0, 0, 0, 0, 0]])
    b = Bank("synth", "turnover", v, np.zeros(3, int), np.array([0, 0, 1]), 2)
    a = [
        r
        for r in changing(b)
        if r["target"] == "either_handoff" and r["adversary"] == "replace"
    ]
    assert [r["min_to_remove"] for r in a] == [2, 1]
