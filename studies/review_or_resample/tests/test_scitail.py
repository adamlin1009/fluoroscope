"""Synthetic source and quarantine checks. Does not require any downloaded data."""

import hashlib
import json
import random
from itertools import combinations

import pytest

from studies.review_or_resample.adapters import scitail as sci


def formats(examples):
    data = {key: [] for key in sci.MEMBERS}
    for premise, hypothesis, question, label in examples:
        data["tsv"].append(f"{premise}\t{hypothesis}\t{label}")
        base = {"sentence1": premise, "sentence2": hypothesis}
        name = "entailment" if label == "entails" else "neutral"
        data["snli"].append(
            json.dumps({**base, "gold_label": name, "annotator_labels": ["secret"]})
        )
        if question is not None:
            data["dgem"].append(data["tsv"][-1] + "\tprivate graph")
            data["predictor"].append(
                json.dumps({**base, "gold_label": label, "question": question, "answer": "secret"})
            )
    return {name: "\n".join(lines).encode() for name, lines in data.items()}


EXAMPLES = [
    ('A "blue" cube rolls.', "A cube moves.", "Private question A?", "entails"),
    ("A leaf floats.", "The leaf spins.", "Private question B?", "neutral"),
    ("An extra premise.", "A third hypothesis.", None, "entails"),
]


def test_public_inputs_are_blind_and_preserve_literals():
    items, labels = sci.unpack(formats(EXAMPLES))
    assert [labels[item.uid] for item in items] == [1, 0, 1]
    flipped = [(*row[:3], "entails" if row[3] == "neutral" else "neutral") for row in EXAMPLES]
    alternate, opposite = sci.unpack(formats(flipped))
    assert items == alternate
    assert all(opposite[key] == 1 - value for key, value in labels.items())
    rows, links, stats = sci.rank(items, set())
    assert (rows, links, stats) == sci.rank(alternate[::-1], set())
    assert len(rows) == 2 and not links and stats["excluded_rows"] == {"missing_question": 1}
    for row in rows:
        assert set(row) == {"id", "corpus", "task", "group", "source", "query"}
        assert all(isinstance(value, str) for value in row.values())
        assert row["corpus"] == "scitail"
        assert row["task"].endswith(f"Premise: {row['source']}\n\nHypothesis: {row['query']}")
        assert "NO otherwise" in row["task"] and "neutral" in row["task"]
    assert {row["source"] for row in rows} == {ex[0] for ex in EXAMPLES[:2]}
    assert all(word not in str(rows).lower() for word in ("private", "secret", "graph"))


def test_isolated_staging_uses_only_selected_ids(monkeypatch, tmp_path):
    # Capture only invented rows in memory. No access to a real key file.
    items, invented = sci.unpack(formats(EXAMPLES))
    writes = {}
    monkeypatch.setattr(sci, "training", lambda _: (items, invented, {}))
    monkeypatch.setattr(sci, "RESERVE", 1)
    monkeypatch.setattr(sci, "write_once", lambda path, data: writes.update({path: data}))
    audit = sci.prepare(None, tmp_path)
    raw = writes[tmp_path / "staging/scitail/inputs.jsonl"]
    assert hashlib.sha256(raw).hexdigest() == audit["inputs_sha256"]
    assert json.loads(raw)["id"] == items[1].uid
    assert json.loads(writes[tmp_path / "keys/scitail.jsonl"]) == {"id": items[1].uid, "label": 0}
    assert b'"label"' not in raw


def test_invalid_quarantine_or_identity_fails():
    items, _ = sci.unpack(formats(EXAMPLES))
    with pytest.raises(ValueError):
        sci.rank(items, {"unmatched"})
    with pytest.raises(ValueError):
        sci.rank(items + items[:1], set())


def test_exclusive_write(tmp_path):
    output = tmp_path / "scratch"
    sci.write_once(output, b"original")
    assert output.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        sci.write_once(output, b"other")
    assert output.read_bytes() == b"original"


@pytest.mark.parametrize("format_name", sorted(sci.MEMBERS))
def test_format_mismatch_stops(format_name):
    data = formats(EXAMPLES)
    data[format_name] = data[format_name].replace(b"neutral", b"wrong")
    with pytest.raises(ValueError):
        sci.unpack(data)


def test_archive_pin_checked_before_decompression(tmp_path):
    wrong = tmp_path / "bad.zip"
    wrong.write_bytes(b"unverified")
    with pytest.raises(ValueError, match="checksum"):
        sci.training(wrong)
    assert all("_train." in member for member in sci.MEMBERS.values())


def test_duplicate_pairs_bridge_original_questions_but_cannot_win():
    examples = [
        ("A first observation.", "First candidate.", "question one", "neutral"),
        ("Same premise.", "Same hypothesis.", "question one", "entails"),
        ("Same premise.", "Same hypothesis.", "QUESTION TWO", "neutral"),
        ("A fourth observation.", "Last candidate.", "question two!", "entails"),
    ]
    items, _ = sci.unpack(formats(examples))
    rows, _, audit = sci.rank(items, set())
    assert len(rows) == 1
    assert rows[0]["id"] in {items[0].uid, items[3].uid}
    assert audit["excluded_rows"] == {"repeated_pair": 2}
    assert audit["counts"]["eligible_pairs"] == 2
    assert sci.rank(items[::-1], {items[1].uid})[0] == []


def test_transitive_across_fields_and_unicode():
    items = [
        sci.Item("a", "Ｔｅａ _ POT", "Claim A", "A question"),
        sci.Item("b", "Tea-pot!", "Claim B", "B question"),
        sci.Item("c", "New premise", "CLAIM b?", "C question"),
        sci.Item("d", "C QUESTION!", "Claim D", "D question"),
        sci.Item("e", "Separate", "Claim E", "E question"),
    ]
    rows, _, audit = sci.rank(items, {"a"})
    assert [r["id"] for r in rows] == ["e"]
    assert audit["excluded_rows"] == {"preview_quarantine": 4}
    assert audit["counts"]["primary_components"] == 2


def test_weak_links_survive_dropped_middle_and_quarantine_excludes_them():
    # A and C share 0/2 five-grams. The missing-identity middle shares 1/2 with each.
    items = [
        sci.Item("a", "a b c d e", "h1", "q1"),
        sci.Item("b", "a b c d e f", "h2", None),
        sci.Item("c", "b c d e f", "h3", "q3"),
    ]
    rows, links, audit = sci.rank(items, set())
    assert {r["id"] for r in rows} == {"a", "c"}
    assert links == [sorted(r["group"] for r in rows)]
    assert audit["counts"]["sensitivity_components"] == 1
    assert sci.rank(items, {"a"})[:2] == ([], [])


def test_postings_match_exhaustive_pairs_at_both_boundaries():
    texts = ["a b c d e f g h", "a b c d e f g h i", "a b c d e f", "x", "x"]
    rng = random.Random(912)
    words = list("abcd")
    texts.extend(" ".join(rng.choices(words, k=rng.randint(2, 14))) for _ in range(100))
    sets = [sci.shingles(text) for text in texts]
    expected = {}
    for i, j in combinations(range(len(sets)), 2):
        similarity = len(sets[i] & sets[j]) / len(sets[i] | sets[j])
        if similarity >= 0.5:
            expected[i, j] = similarity >= 0.8
    actual = {(min(a, b), max(a, b)): flag for a, b, flag in sci.near_pairs(texts)}
    assert expected[0, 1] and not expected[0, 2]
    assert actual == expected
    items = [sci.Item(str(i), p, f"h{i}", f"q{i}") for i, p in enumerate(texts[:2])]
    assert len(sci.rank(items, set())[0]) == 1


def test_unsafe_text_and_dangling_controls_excluded():
    for text in ("???", "<|eot_id|>", "[INST]", "VERDICT NO", "a\x00", "b\uf0a8", "xx\ufffd"):
        assert sci.defect(sci.Item("id", text, "statement", "question"), 1)
        assert sci.defect(sci.Item("id", "statement", text, "question"), 1)


def test_rank_separates_item_and_group_hashes():
    items = [sci.Item(str(i), f"p{i}", f"h{i}", f"q{i // 2}") for i in range(10)]

    def hash_of(seq):
        return hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode()).hexdigest()

    expected = []
    for i in range(0, 10, 2):
        uids = [str(i), str(i + 1)]
        gid = "scitail-g-" + hash_of(uids)
        uid = min(uids, key=lambda uid: hash_of([730109, "item", "scitail", gid, uid]))
        expected.append((hash_of([730109, "group", "scitail", gid]), gid, uid))
    rows, _, _ = sci.rank(items, set())
    assert [(r["group"], r["id"]) for r in rows] == [(g, u) for _, g, u in sorted(expected)]
