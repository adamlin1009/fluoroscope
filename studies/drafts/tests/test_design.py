"""Synthetic oracles. Nothing in this module reads pilot predictions or references."""

from itertools import permutations, product

import numpy as np
import pytest

from audit_inputs import audit
from common import READERS, N, lines
from design import check_reference, completion, controlled, counts, majority, shift6, valid
from prompts import fits, order, parse, render_task, request_order
from reference import fluoroscope_drafts as ref
from roster import make_requests, output, queue
from size_and_choose import reference, select
from sources import add, components, roster, sample, split


def test_every_grid_both_labels_and_policy_identity():
    x = np.array(list(product((0, 1), repeat=9)), dtype=np.int8).reshape(-1, 3, 3)
    d6 = ref.d6(x)
    policies = ref.policies(x)
    assert set(d6.tolist()) == {-2, -1, 0, 1, 2}
    for name in ("shared", "distinct", "iid"):
        np.testing.assert_allclose(policies[name].mean(1), x.mean(2))
    for i, m in enumerate(x.tolist()):
        c, p = counts(m)
        cols = list(zip(*m))
        among = sum(majority(*a) for a in cols)
        assert c == among
        assert p == sum(sum(m[j][a[j]] for j in range(3)) >= 2 for a in permutations(range(3)))
        iid = majority(*(sum(r) / 3 for r in m))
        assert iid == pytest.approx(ref.yes(policies["iid"][i : i + 1])[0])
        if sum(len(set(r)) > 1 for r in m) <= 1:
            assert p == 2 * c
        for y in [0, 1]:
            right = [[int(v == y) for v in r] for r in m]
            assert shift6(right) == (2 * y - 1) * d6[i]
    for y in [np.zeros(len(x), dtype=int), np.ones(len(x), dtype=int)]:
        d = (2 * y - 1) * d6 / 6
        ref.drivers(x, y, d)
        ref.unanimous_changes(policies, np.ones(len(x), bool), y, d)


def test_every_advice_response_by_both_reference_directions():
    x = np.array(list(product((0, 1), repeat=6)), dtype=np.int8).reshape(-1, 3, 2)
    for y in (0, 1):
        for p in (0, 0.1, 0.25, 0.4, 0.5, 0.75, 1):
            a, b = ref.stress(x, np.full(len(x), y), p)
            expected = np.array([controlled(v, y, p) for v in x.tolist()])
            np.testing.assert_allclose(a, expected[:, 0], atol=1e-14)
            np.testing.assert_allclose(b, expected[:, 1], atol=1e-14)
        for stable in (0, 1):
            grid = [[0, 1], [0, 1], [stable, stable]]
            assert controlled(grid, y, 0.25) == (0.75, 0.9375 if y == stable else 0.5625)


def test_all_missingness_patterns():
    # Evaluate all 3^9 partial grids against independent extrema from all
    # full-grid values under all masks. No labels required.
    bounds = {}
    for ballot in product((0, 1), repeat=9):
        value = shift6([ballot[i : i + 3] for i in (0, 3, 6)])
        for mask in range(512):
            key = tuple(v if (mask >> i) & 1 else -1 for i, v in enumerate(ballot))
            entry = bounds.setdefault(key, [2, -2])
            entry[0] = min(entry[0], value)
            entry[1] = max(entry[1], value)
    assert len(bounds) == 3**9
    x = np.array(list(bounds), dtype=np.int8).reshape(-1, 3, 3)
    ok, lo, hi = ref.completion_bounds(x)
    assert ok.sum() == 512
    np.testing.assert_array_equal(np.column_stack([lo, hi]), list(bounds.values()))
    assert completion([[None] * 3 for _ in range(3)]) == (-2, 2)


def test_incomplete_pilot_crosscheck_and_label_guard(tmp_path):
    rows = [
        {"id": str(i), "group": str(10 + i), "votes": [[None, 1, 0], [0, i % 2, 0], [1, 1, 0]]}
        for i in range(192)
    ]
    f = tmp_path / "fixture.jsonl"
    lines(f, rows)
    comparison = check_reference(rows, reference(f))
    assert comparison["complete"] == 0
    with pytest.raises(RuntimeError):
        lines(f, rows[:-1])
    for k, v in (("label", 0), ("answer", "NO"), ("blind", [0, 1, 1]), ("task", "secret")):
        altered = [dict(rows[0], **{k: v}), *rows[1:]]
        bad = tmp_path / (k + ".jsonl")
        lines(bad, altered)
        with pytest.raises(ValueError):
            ref.read(bad, True)
        with pytest.raises(ValueError):
            valid(altered)
    with pytest.raises(ValueError):
        valid([rows[0]] * 2)
    assert check_reference(rows, ref.plan(ref.read(f, True)["votes"])) == comparison


def test_source_grouping_near_repeats_and_isolation():
    docs = []
    keys = {}
    s = " ".join("term" + str(i) for i in range(100))
    add(docs, keys, "tabfact", "a", "Test one", s, "a", [("claim", 1)])
    add(docs, keys, "tabfact", "b", "Test two", s + " tail", "b", [("other", 0)])
    add(docs, keys, "tabfact", "c", "Another", 'full table data "abc"', "b", [("question", 1)])
    add(docs, keys, "boolq", "4", "TEST-one", "passage", "d", [("d", 1)])
    add(docs, keys, "boolq", "5", "Else", "some text", "e", [("e", 0)])
    add(docs, keys, "tabfact", "f", "Last", "unrelated table here", "f", [("query", 1), ("new", 0)])
    groups, _ = components(docs)
    assert sorted(map(len, groups)) == [1, 1, 4]
    selected, report = sample(docs)
    assert report["mixed_groups"] == 1 and len(selected["tabfact"]) == len(selected["boolq"]) == 1
    keys = {k: 1 - y for k, y in keys.items()}
    assert sample(docs)[0] == selected
    assert "label" not in str(selected) and "answer" not in str(roster(selected["boolq"]))
    assert all("title" not in r for r in selected["tabfact"])


def test_planned_ids_and_split_boundaries():
    assert len(audit()) == 2 * (4 * N + 4000)
    with pytest.raises(ValueError):
        output("qwen", "future", 0)
    with pytest.raises(ValueError):
        output("qwen", "boolq", 192)
    with pytest.raises(ValueError):
        list(queue("qwen", 0, 4000))
    s = split(list(range(4900)))
    assert all(len(s[k]) == 192 for k in s if k != "future")
    assert not (set(s["pilot-0"]) & set(s["future"]))


def test_anchor_and_context():
    assert parse("This says NO.\nVERDICT YES") == 1
    assert parse("**Verdict:** No.") == 0
    assert parse("VERDICT YES") == 1 and parse("VERDICT YES", writer=True) is None
    for bad in (
        "a VERDICT NO",
        "VERDICT YES\nmore",
        "VERDICT YES or NO",
        "YES",
        "VERDICTNO",
        "<end_of_turn>\nVERDICT YES",
        "",
    ):
        assert parse(bad) is None
    assert not fits("x" * 8000)
    assert not fits("hello <|im_end|> world")
    assert parse("x" * 600 + "\nVERDICT YES", True) is None
    assert fits(render_task("boolq", "A full passage", "an independent question"))


def test_missing_writer_propagates_no_peer_or_answer_leakage():
    item = {"id": "uid", "task": "Fictional source and claim", "label": "HIDDEN", "group": "HIDDEN"}
    ds = [{"delivered": s} for s in ("AAA", None, "CCC")]
    all_req = make_requests(item, "llama", "llama", ds)
    assert {k for k, _, _ in all_req} == {"no", "yes", "blind", "d0", "d2"}
    for key, msg, _ in all_req:
        assert "HIDDEN" not in msg and "llama" not in msg and "uid" not in msg
        assert ("AAA" in msg) == (key == "d0") and ("CCC" in msg) == (key == "d2")
        assert msg.count(item["task"]) == 1
    assert not make_requests(item, "gemma", "pooled", ds)
    writer = make_requests(item, "qwen", "qwen")
    assert len({m for _, m, _ in writer}) == 1 and len({k for _, _, k in writer}) == 3
    assert sorted(order("uid")) == [0, 1, 2] and request_order("uid", "llama") == request_order(
        "uid", "llama"
    )
    req2 = make_requests(dict(item, label=1), "llama", "llama", ds)
    assert all_req == req2


def test_invalid_wrong_and_tie_rule():
    y = {"tabfact": {"a": 1, "b": 0}, "boolq": {"c": 1, "d": 1}}
    r = {
        "tabfact": {"a": [1, 1, None], "b": [0, 1, None]},
        "boolq": {"c": [1, 1, None], "d": [0, 1, 1]},
    }
    name, scores, overall = select(r, y)
    assert name == READERS[0] and overall == [0.75, 0.75, 0.25]
    assert scores["tabfact"] == [2, 1, 0]
