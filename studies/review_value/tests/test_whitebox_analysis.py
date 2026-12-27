"""Data-free analysis checks, including repeated-prefix recovery and a primal ridge."""

from copy import deepcopy

import numpy as np
import pytest

from studies.review_value.whitebox import features as f
from studies.review_value.whitebox import probes as p
from studies.review_value.whitebox import score as s
from studies.review_value.whitebox import worker as w


def synthetic(n=120):
    """Invented tokens and activations. Include split votes following identical prefixes."""
    rng = np.random.default_rng(5342)
    rows = []
    cases = []
    for i in range(n):
        marker = "\n\nClaim: " if i % 2 == 0 else "\n\nQuestion: "
        corpus = "tabfact" if i % 2 == 0 else "boolq"
        unique = 1 + (i // 2) % 3
        offset = len(rows)
        start = [4, 10 + i]
        for j in range(unique):
            rows.append(dict(start=2, ids=start + [3 + j, 5, 1, 2, 3]))
        slots = [offset + j % unique for j in range(3)]
        y = (i // 6) % 2
        votes = [y, y, 1 - y if (i // 12) % 3 == 1 else y]
        texts = [
            f"Reason {z}.\nVERDICT " + ("YES" if vote else "NO")
            for z, vote in zip(slots, votes, strict=True)
        ]
        cases.append(
            dict(
                id=f"s{i}",
                group=f"doc{i}",
                task=f"Text {i}" + marker + "Check now",
                corpus=corpus,
                prompt_digest=w.fingerprint(start),
                prompt_tokens=len(start),
                votes=votes,
                slots=slots,
                texts=texts,
            )
        )
    first, pairs = w.indices(rows)
    layers, width = 4, 12

    def bits(shape):
        return (rng.normal(size=shape).astype("f").view(np.uint32) >> 16).astype(np.uint16)

    raw = bits((len(rows), 2, width))
    prompt = bits((len(first), width))
    distance = np.zeros((len(pairs), layers, 4, 2), dtype=np.float32)
    if pairs:
        a, b = np.array(pairs).T
        for k, layer in enumerate((1, 3)):
            v = f.bf16(raw[:, k]).astype(float)
            u = v / np.linalg.norm(v, axis=1, keepdims=True)
            distance[:, layer, 0, 0] = 1 - (u[a] * u[b]).sum(1)
            distance[:, layer, 0, 1] = np.sqrt(np.mean((v[a] - v[b]) ** 2, axis=1))
    logits = rng.normal(size=(len(rows), 6)).astype("f")
    total = np.log(np.exp(logits).sum(1))
    prob = np.exp(logits - total[:, None])
    score = np.column_stack((logits[:, :2], total, -(prob * np.log(prob)).sum(1), prob.max(1)))
    lens = rng.normal(size=(len(rows), layers)).astype("f")
    lens[:, -1] = score[:, 1] - score[:, 0]
    arrays = dict(hidden=raw, prompt=prompt, score=score, lens=lens, distance=distance)
    w.validate_arrays(arrays, w.layout(len(rows), len(first), len(pairs), layers, width))
    return rows, cases, arrays


def test_overlap_closed_through_excluded_cases():
    cases = [
        dict(group=a, corpus="tabfact", prompt_digest=d)
        for a, d in zip("zyxwc", "efghg", strict=True)
    ]
    edges = [dict(left="z", right="y"), dict(left="x", right="y"), dict(left="w", right="other")]
    groups = f.components(cases, edges)
    assert list(groups) == ["c", "c", "c", "w", "c"]
    assert np.array_equal(f.components(cases[::-1], edges[::-1])[::-1], groups)
    assert f.development_train(groups)[0] == f.development_train(groups)[4]
    cases[-1]["corpus"] = "boolq"
    with pytest.raises(ValueError, match="spans"):
        f.components(cases, edges)


def test_terminal_logits_entropy_ties_and_strict_disagreement():
    votes = np.array([[1, 1, 1], [1, 0, 0]])
    scores = np.array(
        [
            [[0, 2, 3, 1, 0.4], [0, -1, 2, 1, 0.4], [2, 2, 3, 1, 0.4]],
            [[0, 0, 2, 1, 0.4], [0, 3, 4, 1, 0.4], [1, 1, 2, 1, 0.4]],
        ],
        dtype=float,
    )
    x, report = f.confidence(scores, votes)
    assert x.shape[0] == 2
    assert report["final_conflict"].tolist() == [True, False]
    assert report["any_tie"].all()
    np.testing.assert_allclose(report["opposed_slot_rate"], [1 / 3, 1 / 3])
    prob = np.exp(2) / (1 + np.exp(2))
    q = 1 / (1 + np.exp(1))

    def h(p):
        return -p * np.log(p) - (1 - p) * np.log(1 - p)

    assert report["binary_entropy"][0] == pytest.approx((h(prob) + h(q) + np.log(2)) / 3)


def test_slot_restoration_symmetric_and_pairwise_checks():
    rows, cases, a = synthetic(20)
    result = f.restore(rows, cases, a, [])
    assert result["layers"]["cosine_1"][0, 3] == pytest.approx(1)
    assert result["layers"]["cosine_1"][2, 3] == pytest.approx(
        1 - 2 * a["distance"][0, 3, 0, 0] / 3
    )
    assert np.all(result["layers"]["cosine_prompt"] == 1)
    for rev in ([1, 0, 2], [1, 2, 0], [2, 1, 0]):
        changed = deepcopy(cases)
        for case in changed:
            for key in ("votes", "slots", "texts"):
                case[key] = [case[key][j] for j in rev]
        b = f.restore(rows, changed, a, [])
        for kind in ("blocks", "layers", "measures", "strata"):
            for key in result[kind]:
                np.testing.assert_array_equal(result[kind][key], b[kind][key])
    a["distance"][0, 1, 0, 0] += 0.1
    with pytest.raises(AssertionError):
        f.restore(rows, cases, a, [])


def test_intercept_and_rank_one_predictions_match_primal():
    rng = np.random.default_rng(271)
    train = np.arange(95) % 3 != 0
    y = rng.uniform(size=train.sum())
    x = rng.normal(size=(95, 8))
    x[:, -1] = 7
    v = p.design(x, train, True)
    assert not np.any(v[:, -1])
    np.testing.assert_allclose(v[train].mean(0), 0, atol=1e-14)
    k = p.gram(v, train)
    y0, fac, coef = p.solve(k, train, y)
    z = p.projections(x, train, rng, 8)
    fitted = p.rank_one(y0, k, fac, coef, z, train)
    for j in range(8):
        q = np.column_stack((v, z[:, j]))
        xt = q[train]
        precision = xt.T @ xt + p.PENALTY * np.eye(q.shape[1])
        weight = np.linalg.solve(precision, xt.T @ (y - y.mean()))
        np.testing.assert_allclose(fitted[:, j], y.mean() + q[~train] @ weight, atol=1e-12)


def test_train_only_scaling_and_complete_label_shuffles():
    rng = np.random.default_rng(31)
    train = np.arange(80) % 3 > 0
    blocks = {
        k: rng.normal(size=(80, 6))
        for k in ("scalar", "text", "confidence", "midpoint", "prompt", "final", "geometry")
    }
    corpus = np.where(np.arange(80) % 2, "boolq", "tabfact")
    y = rng.integers(0, 2, size=80)
    first, _ = p.fit(blocks, train, corpus, y[train], 10)
    changed = deepcopy(blocks)
    for x in changed.values():
        x[0] = 1e7
    y[~train] = 1 - y[~train]
    second, _ = p.fit(changed, train, corpus, y[train], 10)
    np.testing.assert_allclose(first[1:], second[1:], atol=1e-12)
    with pytest.raises(ValueError, match="training"):
        p.fit(blocks, train, corpus, y, 10)
    z = p.shuffled_targets(y[train], corpus[train], 20, rng)
    np.testing.assert_array_equal(z[:, 0], y[train])
    for task in p.TASKS:
        assert np.ptp(z[corpus[train] == task].sum(0)) == 0


def test_source_component_bootstrap_and_empty_cells():
    # The first two values travel together. They cannot contribute 1 or 0 in isolation.
    groups = np.array(["a", "a", "b"])
    strata = dict(
        all=np.ones(3, bool), empty=np.zeros(3, bool), sparse=np.array([True, True, False])
    )
    values = np.array([[0], [1], [0.25]])
    draws = p.task_bootstrap(values, groups, strata, np.random.default_rng(52), 1000)
    assert draws[0, 0, 0] == pytest.approx(1.25 / 3)
    assert set(draws[1:, 0, 0]) == {0.25, 1.25 / 3, 0.5}
    assert p.intervals(draws[:, 1, 0]) == dict(mean=None, low=None, high=None, defined=0)
    assert p.intervals(draws[:, 2, 0])["low"] is None
    assert p.auc(np.ones(10), np.ones(10)) is None
    assert p.auc(np.array([1, 0]), np.zeros(2)) == 0.5


def test_outcome_alignment_and_invalids():
    case = dict(id="draft", group="one", votes=[1, 1, 0])
    prior = dict(id="draft", group="one", drafts=case["votes"], label=0)
    assert s.align([case], [prior]).tolist() == [1]
    for key, bad in (("id", "wrong"), ("group", "none"), ("drafts", [1, 0, 1]), ("label", True)):
        with pytest.raises(ValueError):
            s.align([case], [dict(prior, **{key: bad})])
    prior["drafts"][1] = None
    assert s.align([case], [prior]).tolist() == [-1]
    with pytest.raises(ValueError):
        s.align([dict(case, slots=[1, 2, 3])], [prior])


def test_synthetic_screen_recount_and_locked_holdout_predictions():
    rows, cases, a = synthetic()
    data = f.restore(rows, cases, a, [])
    y = np.random.default_rng(55).integers(0, 2, size=len(cases))
    result, scores = p.evaluate(data, y, reps=90, n_controls=16)
    assert scores.shape == (np.sum(~data["train"]), 7)
    assert not result["screen"]["passed"]
    assert result["placebo"]["random_direction"]["n"] == 16
    assert len(s.exports(result)) == 2
    assert s.recount(result, scores, data, y) == 315
    layers, margins = s.diagnostics(data)
    assert len(layers) == 40 and len(margins) == 10
    counts = s.conflict_counts(data, y)
    assert len(counts) == 24
    for task in p.TASKS:
        cells = [r for r in counts if r["corpus"] == task and r["stratum"] == "unanimous"]
        assert cells[0]["n"] + cells[1]["n"] == cells[2]["n"] + cells[3]["n"]
    corrupted = dict(result, rows=deepcopy(result["rows"]))
    corrupted["rows"][0]["errors"] += 1
    with pytest.raises(ValueError, match="denominator"):
        s.recount(corrupted, scores, data, y)
    y[~data["train"]] = 1 - y[~data["train"]]
    _, again = p.evaluate(data, y, reps=90, n_controls=16)
    np.testing.assert_allclose(scores, again, rtol=0, atol=1e-12)
    data["groups"][np.flatnonzero(data["train"])[0]] = data["groups"][~data["train"]][0]
    with pytest.raises(ValueError, match="overlap"):
        p.evaluate(data, y, reps=20, n_controls=8)


def test_known_signal_passes_but_matching_prompt_blocks_specificity():
    rng = np.random.default_rng(27199)
    n = 600
    index = np.arange(n)
    y = rng.integers(0, 2, size=n)
    blocks = {
        name: rng.normal(size=(n, 12))
        for name in ("text", "scalar", "confidence", "geometry", "midpoint", "prompt", "final")
    }
    blocks["final"][:, 0] = 2 * y - 1
    data = dict(
        groups=index.astype(str),
        train=index % 5 < 3,
        corpus=np.where(index % 2, "tabfact", "boolq"),
        strata={"unanimous": np.ones(n, bool), "varying_text": index % 3 != 0},
        blocks=blocks,
    )
    result, _ = p.evaluate(data, y, reps=250, n_controls=64)
    assert result["screen"]["passed"]
    data["blocks"]["prompt"] = data["blocks"]["final"].copy()
    common, _ = p.evaluate(data, y, reps=250, n_controls=64)
    assert not common["screen"]["passed"]
    assert not common["screen"]["conditions"]["positive_lower_vs_prompt"]


def rehearsal():
    """Optional full-size timing with random features only. No external archive."""
    n = 2640
    rng = np.random.default_rng(73)
    idx = np.arange(n)
    corpus = np.where(idx < 1587, "tabfact", "boolq")
    groups = np.array([f"fixture-{i}" for i in idx])
    dimensions = {
        "text": 4096,
        "scalar": 48,
        "confidence": 51,
        "geometry": 540,
        "final": 4096,
        "midpoint": 4096,
        "prompt": 4096,
    }
    blocks = {k: rng.standard_normal((n, d)) for k, d in dimensions.items()}
    votes = rng.integers(0, 2, size=(n, 3))
    votes[idx % 10 > 0, 1:] = votes[idx % 10 > 0, 0:1]
    identical = (votes.max(1) == votes.min(1)) & (idx % 3 == 0)
    data = dict(
        blocks=blocks,
        train=f.development_train(groups),
        groups=groups,
        corpus=corpus,
        strata=f.strata(votes, identical),
    )
    y = rng.binomial(1, 0.15, size=n)
    report, scores = p.evaluate(data, y)
    count = s.recount(report, scores, data, y)
    print(
        "Artificial sources",
        n,
        "resamples",
        p.REPS,
        "controls per family",
        p.CONTROLS,
        "checks",
        count,
    )


if __name__ == "__main__":
    rehearsal()
