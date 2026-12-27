import numpy as np

from studies.pairwise_audit.design import W, C, U, F, TOTAL, tables, A, B, counts
from studies.pairwise_audit.estimates import (
    Bank,
    WRITERS,
    PUBLIC,
    bootstrap,
    raw_counts,
    source_data,
    results,
    pool,
    interval,
)
from studies.pairwise_audit.replay import source_masses, within_verdict, shuffle_readers


def copy_bank(bad=1):
    d = np.array([[1, 1, 0, 2, 2, 2], [0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]] + [[2] * 6] * bad)
    reads = np.repeat(d[:, None, :], 3, axis=1)
    return Bank(d, reads, np.zeros((len(d), 3), int), np.ones(len(d), int))


def test_binary_splits_operational_denominators():
    x = copy_bank()
    assert x.good.tolist() == [True]
    h = x.actions()
    for k in ("blind_random", "blind_llama", "blind_gemma", "blind_mistral"):
        assert h[k][0, C] == 24 and h[k][0, W] == 6
    assert h["pair"][0, W] == 6 and h["pair"][0, U] == 30
    m = source_masses(x)
    assert m["split/n"].sum() == 0.05
    assert m["common"][:, F].sum() == 1.95
    np.testing.assert_allclose(m["common"].mean(0), [0.25, 0.25, 0.4875, 0.5, 0.25])
    assert np.isclose(m["split/A"][:, W].sum(), 1 / 180)
    assert m["split/B"][:, W].sum() == 0
    assert np.isclose(m["diagnostic/oracle"].sum(), 0.05 * 2 / 9)
    assert np.isclose(m["diagnostic/positive"].sum(), 0.05)


def test_same_side_randomization_and_null():
    g = tables()
    n = len(g)
    d = np.tile([1, 0, 1, 2, 2, 2], (n, 1))
    r = np.concatenate([g, np.full_like(g, 2)], axis=2)
    bank = Bank(d, r, np.full((n, 3), 2), np.ones(n, int))
    m = source_masses(bank)
    matched = (g[:, :, 0] == g[:, :, 2]).all(1)
    assert (within_verdict(bank)[matched] == bank.gap[matched, :5]).all()
    assert (bank.cycle[matched] == 0).all()
    complete = bank.good
    assert np.isclose(m["diagnostic/abs_unsafe"][complete].mean() * 20, 1 / 32)
    assert np.isclose(m["diagnostic/abs_yes"][complete].mean() * 20, 1 / 16)
    assert int(np.count_nonzero(m["diagnostic/binary_violation"])) == 11448
    assert (m["incomplete/n"] + m["complete/n"] == m["split/n"]).all()
    copies = np.ptp(g, axis=1).max(1) == 0
    assert np.array_equal(
        shuffle_readers()[copies], (counts()[copies, A, :5] - counts()[copies, B, :5])
    )


def test_source_sampler_preserves_pairs_and_links():
    cases = {
        (t, w, r): copy_bank(4 if t == PUBLIC[0] else 1)
        for t in PUBLIC
        for w in WRITERS
        for r in (False, True)
    }
    links = {t: np.arange(len(cases[t, WRITERS[0], False].drafts)) for t in PUBLIC}
    for names in links.values():
        names[1] = names[0]
    raw = raw_counts(cases, links)
    assert all(r["splits"] == 1 and r["A_unsafe"] == 1 and r["B_unsafe"] == 0 for r in raw)
    data = source_data(cases)
    rep = bootstrap(data, links, reps=21)
    pooled = pool(rep, PUBLIC, WRITERS, False)
    assert np.isclose(pooled["split/n"][0], (1 / 7 + 4 / 4) / 100)
    a = pool(rep, PUBLIC, WRITERS[:1], True)
    np.testing.assert_allclose(a["split/A"], pooled["split/A"])
    for key in ("A", "B"):
        np.testing.assert_allclose(
            pooled["split/" + key].sum(1)
            - pooled["split/" + key][:, U]
            - pooled["split/" + key][:, W],
            pooled["split/n"],
        )
    rows = results(rep)
    choices = [
        r
        for r in rows["contrasts"]
        if r["stage"] == "split"
        and r["metric"] == "unsafe"
        and r["left"] == "A"
        and r["right"] == "B"
    ]
    assert all(np.isclose(x["estimate"], 1 / 9) for x in choices)
    undefined = interval(np.array([0.4, 0.2, np.nan, 0.7]))
    assert undefined["undefined"] == 1 and np.isnan(undefined["low"])
    assert np.isclose(pooled["split/A"][0, W] * TOTAL / pooled["split/n"][0], 6)
