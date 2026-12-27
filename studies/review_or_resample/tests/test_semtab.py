"""Fabricated inputs only. Exercise the boundary between XML annotations and task text."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace

import pytest

from studies.review_or_resample.adapters import semtab as adapter

XML = b"""<document><table id="Table 2">
<caption text="Leaf lengths &amp; widths"/><legend text="All sizes in mm."/>
<row row="0">
<cell row-start="0" row-end="1" col-start="0" col-end="0" text="Leaf">
<evidence statement_id="91" type="forbidden"/></cell>
<cell row-start="0" row-end="0" col-start="1" col-end="2" text="Sizes"/>
</row>
<row row="1">
<cell row-start="1" row-end="1" col-start="1" col-end="1" text="Length"/>
<cell row-start="1" row-end="1" col-start="2" col-end="2" text="Width"/>
</row>
<row row="2">
<cell row-start="2" row-end="2" col-start="0" col-end="0" text="A&amp;B"/>
<cell row-start="2" row-end="2" col-start="1" col-end="1" text="&lt;4"/>
<cell row-start="2" row-end="2" col-start="2" col-end="2" text=""/>
</row><statements>
<statement id="91" type="forbidden" text="A&amp;B is under 4 mm long."/>
<statement id="17" type="forbidden" text="Its length exceeds 8 mm."/>
</statements></table></document>"""
HTML = b"""<!DOCTYPE html><html><table id="forbidden">
<label>Table 2</label><caption>Leaf lengths &amp; widths</caption><source>Survey</source>
<tgroup><thead>
<tr><td rowspan="2">Leaf</td><td colspan="2">Sizes</td></tr>
<tr><td>Length</td><td>Width</td></tr></thead><tbody>
<tr><td>A&amp;B</td><td>conflicting HTML cell</td><td/></tr>
</tbody></tgroup>
<legend>All sizes in mm.</legend>
<table-footnote id="forbidden"><note-para>Area in mm<sup>2</sup>.</note-para>
<note-para>See <italic>Appendix</italic>.</note-para></table-footnote>
<table-footnote><note-para>Refers to <mml:math><mml:msub><mml:mi>x</mml:mi>
<mml:mi>i</mml:mi></mml:msub></mml:math>.</note-para></table-footnote>
</table></html>"""
OUTPUT = b"""<document><table id="Table 2">
<caption text="not a source"/><statements>
<statement id="17" type="refuted" text="Its length exceeds 8 mm."/>
<statement id="91" type="entailed" text="A&amp;B is under 4 mm long."/>
</statements></table></document>"""


def example(xml=XML, html=HTML, output=OUTPUT):
    counts = Counter()
    tables, answers = adapter.split_paper("10101", xml, html, output, counts)
    return tables, answers, counts


def test_reconstructs_headers_notes_coordinates_and_original_xml_strings():
    tables, keys, counts = example()
    assert counts["multirow_headers"] == counts["rowspans"] == counts["colspans"] == 1
    assert counts["cell_text_differs_from_html"] == 1
    assert counts["cells"] == 7
    assert tables[0].source == (
        "Caption: Leaf lengths & widths\nTable 2\n"
        "<table>\n<thead>\n"
        '<tr><th rowspan="2">Leaf</th><th colspan="2">Sizes</th></tr>\n'
        "<tr><th>Length</th><th>Width</th></tr>\n</thead>\n<tbody>\n"
        "<tr><td>A&amp;B</td><td>&lt;4</td><td></td></tr>\n</tbody>\n</table>\n"
        "Legend: All sizes in mm.\nSource note: Survey\n"
        "Footnote: Area in mm^{2}.\nSee Appendix.\nFootnote: Refers to x_{i}."
    )
    (first, yes), (second, no) = tables[0].claims
    assert yes == "A&B is under 4 mm long."
    assert no == "Its length exceeds 8 mm."
    assert keys == {first: 1, second: 0}


def test_inverting_labels_and_changing_private_annotations_preserves_all_ranked_bytes():
    t1, k1, _ = example()
    reversed_labels = OUTPUT.replace(b"refuted", b"temp").replace(b"entailed", b"refuted")
    t2, k2, _ = example(
        XML.replace(b"forbidden", b"private"),
        HTML.replace(b"forbidden", b"private"),
        reversed_labels.replace(b"temp", b"entailed"),
    )
    assert k1 == {uid: 1 - value for uid, value in k2.items()}
    assert adapter.select(t1) == adapter.select(t2)
    first, more, links, counts = adapter.select(t1)
    assert not links
    assert counts["ranked_groups"] == counts["alternates"] == 1
    for row in first + more:
        assert set(row) == {"id", "corpus", "group", "source", "query", "task"}
        assert row["task"] == f"{adapter.QUESTION}\n\n{row['source']}\n\nClaim: {row['query']}"
        assert not any(m in row["task"] for m in ("evidence", "forbidden", "10101", "statement"))
        assert all(q not in row["task"] for _, q in t1[0].claims if q != row["query"])


@pytest.mark.parametrize(
    "changed",
    [
        {"output": OUTPUT.replace(b"refuted", b"unknown")},
        {"output": OUTPUT.replace(b"exceeds", b"is under")},
        {"xml": XML.replace(b'row-end="1"', b'row-end="0"', 1)},
        {"html": HTML.replace(b'colspan="2"', b'colspan="3"')},
        {"html": HTML.replace(b"Table 2", b"Table 4")},
        {"html": HTML.replace(b"<td/>", b"")},
        {"html": HTML.replace(b"<note-para>", b"unmapped<note-para>", 1)},
    ],
)
def test_stops_on_inconsistent_metadata_or_nonbinary_annotations(changed):
    with pytest.raises(ValueError):
        example(**changed)


def make_table(paper, uid, body, query):
    return adapter.Table(paper, "", body, body, ((uid, query),), False)


def test_one_item_per_source_component_and_ordered_backups():
    tables = [
        make_table("a", "1", "Alpha Bravo", "one"),
        make_table("a", "2", "Zulu", "two"),
        make_table("b", "3", "ALPHA - ＢＲＡＶＯ", "three"),
        make_table("c", "4", "Echo", "four"),
        make_table("d", "5", "India", "five"),
        make_table("a", "6", "Zulu", "two"),
    ]
    rows, more, links, counts = adapter.select(tables)
    assert adapter.select(tables[::-1]) == (rows, more, links, counts)
    assert counts["body_pairs_at_080"] == 1
    assert counts["duplicate_task_excluded"] == 1
    assert len(rows) == 3 and len(more) == 2 and not links
    assert {r["id"] for r in rows + more} == set("12345")
    by_group = defaultdict(list)
    for r in rows + more:
        by_group[r["group"]].append(r["id"])

    def rank(kind, *ids):
        raw = json.dumps([730109, kind, "semtab", *ids], separators=(",", ":"))
        return hashlib.sha256(raw.encode()).digest()

    assert list(by_group) == sorted(by_group, key=lambda g: rank("group", g))
    for g, members in by_group.items():
        assert members == sorted(members, key=lambda uid: rank("item", g, uid))


def test_links_preserve_transitivity_when_the_bridge_is_ineligible():
    t = [
        make_table("a", "1", "Alpha", "Same query"),
        replace(make_table("b", "2", "Beta", "SAME QUERY"), missing_figure=True),
        replace(make_table("b", "3", "Gamma", "Another query"), missing_figure=True),
        make_table("c", "4", "Delta", "another QUERY"),
        make_table("d", "5", "Xray", "[INST] hidden"),
    ]
    rows, more, links, counts = adapter.select(t)
    assert len(rows) == 2 and not more
    assert links == [tuple(sorted(row["group"] for row in rows))]
    assert counts["groups_without_eligible_items"] == 2
    assert counts["control_excluded"] == 1 and counts["external_figure_excluded"] == 2


@pytest.mark.parametrize(
    ("shared", "groups", "links"),
    [(12, 2, 0), (13, 2, 1), (15, 2, 1), (16, 1, 0)],
)
def test_inclusive_shingle_cutoffs_use_union_size(shared, groups, links):
    # Twenty distinct 5-grams. A prefix of 4+k words has k of them.
    words = [str(x) for x in range(24)]
    a = make_table("a", "1", " ".join(words), "First")
    b = make_table("b", "2", " ".join(words[: 4 + shared]), "Second")
    rows, _, edges, _ = adapter.select([a, b])
    assert (len(rows), len(edges)) == (groups, links)


def test_external_images_are_excluded_even_when_xml_has_text():
    tables, _, counts = example(html=HTML.replace(b"A&amp;B", b"A<inline-figure/>"))
    assert counts["external_figure_tables"] == 1
    assert adapter.select(tables)[:3] == ([], [], [])


def test_rejects_unpinned_release_before_parsing(tmp_path):
    invalid = tmp_path / "bad.zip"
    invalid.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="Unpinned"):
        adapter.ingest(invalid)


def test_staging_is_write_once_and_separates_synthetic_references(tmp_path):
    tables, keys, _ = example()
    first, more, links, _ = adapter.select(tables)
    adapter.stage(tmp_path, first, more, links, keys, {})
    dest = tmp_path / "staging" / "semtab"
    assert {p.name for p in dest.iterdir()} == {
        "inputs.jsonl",
        "alternates.jsonl",
        "audit.json",
        "source_links.json",
    }
    assert json.loads((dest / "inputs.jsonl").read_text()) == first[0]
    assert json.loads((dest / "alternates.jsonl").read_text()) == more[0]
    # Existence and mode only. No key file is reopened, even on a failed replay.
    assert (tmp_path / "keys" / "semtab.jsonl").stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match="fresh"):
        adapter.stage(tmp_path, first, more, links, keys, {})
