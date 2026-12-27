"""Artificial fixtures only. No benchmark, key, response or filesystem inputs."""

import itertools
import json
import random
from collections import Counter
from fractions import Fraction

import pytest

from studies.review_or_resample.leakage import _matches, _Text, audit


def item(g, body, corpus="scitail", query="Is it true?", *, title=None, uid=None):
    if corpus == "tabfact":
        body = (
            f"Caption: {title or g}\nTable (first row is the header, # separates columns):\n" + body
        )
    elif corpus == "boolq":
        body = f"Article: {title or g}\nPassage: {body}"
    elif corpus == "semtab":
        body = (
            'Caption: a paper\nTable:\n<table><thead><tr><th rowspan="2">'
            + body
            + "</th></tr></thead></table>\nLegend: some notes"
        )
    return dict(
        group=g,
        id=uid or "item-" + g,
        corpus=corpus,
        source=body,
        query=query,
        task=body + query,
    )


def phrase(start, end):
    return " ".join(f"term{n}" for n in range(start, end))


def test_normalization_title_evidence_and_html_cells():
    old = [
        item("old", "RÉSUMÉ # 2 & 3", "tabfact", title="Title-form"),
        item("other", "Different words", "boolq"),
    ]
    staged = {
        "semtab": [item("table", "re\u0301sume\u0301 ２ &amp; 3", "semtab")],
        "boolq": [item("title", "A new passage", "boolq", title="TITLE_FORM")],
        "scitail": [item("premise", "different.words"), item("new", "Fresh")],
    }
    a = audit(staged, iter(old))
    assert a.excluded == dict(table="prior", title="prior", premise="prior")
    assert a.select(staged) == {
        "semtab": [],
        "boolq": [],
        "scitail": [staged["scitail"][1]],
    }
    assert a.summary["matches"] == {"source_source_equal": 2, "title": 1}
    assert "Fresh" not in json.dumps(a.summary)


def test_containment_requires_eight_distinct_shingles_and_preserves_rank():
    rows = [
        item("z", phrase(0, 12)),
        item("a", phrase(0, 100)),
        item("tiny", phrase(0, 11) + " distinct"),  # seven shared among eight, hence linked
        item("short", phrase(100, 111)),  # seven shingles, no containment
        item("long", phrase(100, 125)),
        item("repeat", "same " * 30),  # one distinct shingle
        item("common", "same " * 5 + " and entirely different evidence"),
    ]
    ranked = {"scitail": rows}
    a = audit(ranked, [])
    assert a.excluded == {"a": "later_rank", "tiny": "later_rank"}
    assert a.select(ranked)["scitail"] == [rows[0], *rows[3:]]
    assert a.sensitivity == []
    with pytest.raises(ValueError, match="changed"):
        a.select({"scitail": rows[::-1]})
    with pytest.raises(ValueError, match="changed"):
        a.select({"scitail": [*rows[:-1], dict(rows[-1], query="substitution")]})


def test_legacy_link_and_weak_containment_quarantine_full_paths():
    # 13 of the shorter text's 20 shingles occur in the longer one. Jaccard < .65.
    old = [item("prior", "Pilot record")]
    ranked = {
        "scitail": [
            item("bridge", phrase(0, 24)),
            item("weak", phrase(7, 104)),
            item("also", "An independent source title"),
            item("last", "Unrelated"),
        ]
    }
    a = audit(
        ranked,
        old,
        prior_links=[{"left": "prior", "right": "bridge"}],
        extra_links=[["weak", "also"]],
    )
    assert a.excluded == dict(bridge="prior", weak="prior", also="prior")
    assert a.summary["matches"]["source_source_weak_containment"] == 1
    assert a.sensitivity == []


def test_mixed_corpora_drop_all_sides_even_with_weak_adapter_bridge():
    ranked = {
        "scitail": [item("s", "source a"), item("u", "source b")],
        "ruletaker": [item("r", "source A!", "ruletaker")],
    }
    for order in [ranked, dict(reversed(ranked.items()))]:
        a = audit(order, [], extra_links=[["s", "u"]])
        assert a.excluded == dict(s="mixed_corpora", u="mixed_corpora", r="mixed_corpora")
        assert a.select(order) == {"scitail": [], "ruletaker": []}


def test_jaccard_boundary_and_projection_via_missing_middle():
    ranked = {
        "scitail": [
            item("z", phrase(0, 37)),
            item("m", phrase(7, 44)),  # 26 shared of 40, 26/33 < .8
            item("c", phrase(14, 51)),
            item("b", phrase(500, 508)),
            item("a", phrase(500, 509)),  # 4/5 Jaccard even with <8 shingles
            item("u", "unrelated"),
        ]
    }
    a = audit(ranked, [], extra_links=[["a", "c"]])
    assert a.excluded == {"a": "later_rank"}
    assert a.summary["matches"]["source_source_weak_jaccard"] == 2
    assert a.summary["largest_retained_component"] == 4
    assert a.sensitivity == [["b", "c"], ["b", "m"], ["b", "z"]]
    assert a.links_for(["u", "c", "z", "c"]) == [["c", "z"]]
    assert a.links_for(["u"]) == []
    with pytest.raises(ValueError, match="excluded"):
        a.links_for(["a"])


def test_long_queries_compare_across_roles_but_templates_do_not():
    old = [
        item("old", phrase(0, 8), "boolq", query=phrase(20, 30)),
        item("template", "second", "boolq", query="it is it is it is it is"),
    ]
    rows = [
        item("a", "one", query=phrase(0, 8)),
        item("b", "two", query=phrase(20, 30)),
        item("c", "three", query="it is it is it is it is"),
        item("d", "four", query=phrase(0, 7)),
    ]
    ranked = {
        "scitail": rows,
        "ruletaker": [
            item("w", "A red fox", "ruletaker", query=phrase(20, 30)),
            item("x", "A blue dog", "ruletaker", query=phrase(20, 30)),
        ],
    }
    a = audit(ranked, old)
    assert a.excluded == {"a": "prior", "b": "prior"}
    assert a.summary["matches"] == {"query_query_equal": 1, "query_source_equal": 1}


def test_preserve_triplets_separate_from_published_graph():
    rows = [item("g", f"table {i}", "stints", uid=str(i)) for i in range(3)]
    ranked = {"stints": rows, "scitail": [item("s", "table 0")]}
    a = audit(ranked, [])
    assert not a.excluded and a.select(ranked) == ranked
    assert a.summary["candidate_groups"]["stints"] == {"retained": 1}
    assert a.links_for(["g", "s"]) == []
    with pytest.raises(ValueError, match="three stint worlds"):
        audit({"stints": rows[1:]}, [])
    with pytest.raises(ValueError, match="one common claim"):
        other = item("g", "table 2", "stints", query="a different claim", uid="2")
        audit({"stints": [*rows[:2], other]}, [])


@pytest.mark.parametrize("field", ["label", "drafts", "votes", "role", "rank", "prediction"])
def test_reject_side_channels(field):
    row = item("a", "One")
    extra = {**row, field: "forbidden"}
    with pytest.raises(ValueError, match="unlabeled"):
        audit({"scitail": [extra]}, [])
    with pytest.raises(ValueError, match="unlabeled"):
        audit({"scitail": []}, [extra])


def test_fail_closed_on_identity_and_link_errors():
    initial = item("a", "Body")
    rows = {"scitail": [initial]}
    with pytest.raises(ValueError, match="item ID"):
        audit(rows, [dict(initial, group="other")])
    with pytest.raises(ValueError, match="source group"):
        audit(rows, [dict(initial, id="other")])
    with pytest.raises(ValueError, match="Corpus mismatch"):
        audit({"boolq": [initial]}, [])
    with pytest.raises(ValueError, match="source link"):
        audit(rows, [], prior_links=[{"left": "a", "right": "unknown"}])
    with pytest.raises(ValueError, match="source link"):
        audit(rows, [], extra_links=[["a", "a"]])
    with pytest.raises(ValueError, match="historical link fields"):
        audit(rows, [], prior_links=[{"left": "a", "right": "b", "label": "forbidden"}])
    with pytest.raises(ValueError, match="No normalized source"):
        audit({"scitail": [item("a", "---")]}, [])
    with pytest.raises(ValueError, match="archived source"):
        audit({"boolq": [dict(initial, corpus="boolq")]}, [])
    with pytest.raises(ValueError, match="Missing SEM"):
        audit({"semtab": [dict(initial, corpus="semtab")]}, [])


@pytest.mark.parametrize("field", ["source", "query"])
def test_reject_misaligned_rendered_content(field):
    row = item("a", "Original source text", query="Original query")
    row[field] = "Changed after rendering"
    with pytest.raises(ValueError, match="exact source or query"):
        audit({"scitail": [row]}, [])


def test_sparse_scan_agrees_with_literal_fraction_pairs():
    rng = random.Random(730109)
    tokens = [rng.choice("abcdef") for _ in range(70)]
    fields = []
    for i in range(120):
        a = rng.randint(0, 25)
        seq = tokens[a : a + rng.randint(1, 45)]
        for _ in range(rng.randint(0, 2)):
            seq[rng.randrange(len(seq))] = "x"
        fields.append(_Text(str(i // 2), "source", " ".join(seq)))

    def units(record):
        w = tuple(record.words.split())
        return set(zip(w, w[1:], w[2:], w[3:], w[4:], strict=False)) or {w}

    expected = []
    for a, b in itertools.combinations(fields, 2):
        if a.group == b.group:
            continue
        u, v = units(a), units(b)
        n = min(len(u), len(v))
        j = Fraction(len(u & v), len(u | v))
        c = Fraction(len(u & v), n) if n >= 8 else 0
        if max(j, c) >= Fraction(13, 20):
            expected.append((a, b, max(j, c) >= Fraction(4, 5)))
    for block in (1, 11, 192):
        actual = [(a, b, not k.startswith("weak")) for a, b, k in _matches(fields, block)]
        assert len(actual) == len(expected) and Counter(actual) == Counter(expected)
