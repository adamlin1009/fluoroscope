"""Public commitments and invented sources only. No training bytes or keys required."""

import json

import pytest

from studies.review_or_resample.adapters import reserve as r


def test_complete_supplied_csvs_recoverable_from_public_seals(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "CACHE", tmp_path / "empty")
    counts = {"tabfact": 1700, "boolq": 1200}
    for corpus, n in counts.items():
        public = r.PILOT / "rosters/future" / f"{corpus}.jsonl"
        csv = tmp_path / f"{corpus}_candidates.csv"
        with csv.open("w", newline="", encoding="utf-8") as target:
            target.write("zero_based_rank,id,group\n")
            for rank, line in enumerate(public.read_text().splitlines()):
                if rank < n or (corpus == "boolq" and rank in (3541, 2892)):
                    continue
                item = json.loads(line)
                target.write(f"{rank},{item['id']},{item['group']}\n")
        assert r.digest(csv) == r.CSV_SHA[corpus]

    plan = r.anchored_plan(tmp_path)
    assert r.anchored_plan(None) == plan
    _, rosters, candidates, links = plan
    assert candidates["tabfact"] == list(range(1700, 4000))
    assert candidates["boolq"] == [i for i in range(1200, 4000) if i not in (3541, 2892)]
    assert sum(map(len, rosters.values())) == 9536
    assert sum(len(v) for k, v in rosters.items() if k.startswith("pilot-")) == 1536
    ranks = {
        row["group"]: (name, i) for name, rows in rosters.items() for i, row in enumerate(rows)
    }
    observed = {(ranks[e["left"]], ranks[e["right"]]) for e in links}
    t, b, p = "future/tabfact.jsonl", "future/boolq.jsonl", "pilot-3/tabfact.jsonl"
    assert observed == {
        ((t, 1302), (p, 174)),
        ((t, 520), (p, 174)),
        ((t, 240), (t, 575)),
        ((b, 995), (b, 3541)),
        ((b, 1431), (b, 2892)),
    }
    csv.write_text(csv.read_text() + "\n")
    with pytest.raises(ValueError, match="Changed source"):
        r.anchored_plan(tmp_path)


@pytest.mark.parametrize(
    "damage",
    [
        "1,i1,g1\n",
        "3,i3,g3\n1,i1,g1\n",
        "1,i1,g1\n2,i2,g2\n3,i3,g3\n",
        "1,i1,g1\n3,i3,g1\n",
        "1,i1,g1\n3,i2,g3\n",
        "1,i1,g1\n3,i3,g3,extra\n",
        "1,i1,g1\n1,i1,g1\n",
        "01,i1,g1\n3,i3,g3\n",
    ],
)
def test_candidate_identity_rank_order_coverage_and_exclusions(tmp_path, damage):
    rows = [{"id": f"i{i}", "group": f"g{i}"} for i in range(4)]
    path = tmp_path / "fixture.csv"
    header = "zero_based_rank,id,group\n"
    path.write_text(header + "1,i1,g1\n3,i3,g3\n")
    assert r.candidate_ranks(path, rows, 1, {2}) == [1, 3]
    path.write_text(header + damage)
    with pytest.raises(ValueError):
        r.candidate_ranks(path, rows, 1, {2})
    with pytest.raises(ValueError, match="Exclusion outside"):
        r.candidate_ranks(path, rows, 1, {0})
    path.write_text("zero_based_rank,id,group,other\n")
    with pytest.raises(ValueError, match="CSV fields"):
        r.candidate_ranks(path, rows, 1, {2})


def corpus_doc(corpus, uri, text):
    return {
        "corpus": corpus,
        "uri": uri,
        "body": text,
        "title": "Fixture",
        "items": [("invented", "Is the meeting today?")],
        "page": uri.split("-")[1] if corpus == "tabfact" else None,
    }


def test_block_unselected_member_and_distinct_table_same_page():
    viewed = corpus_doc("boolq", "0", "Text in public passage archive")
    other = corpus_doc("boolq", "1", "Distinct text in the same article")
    sibling = corpus_doc("tabfact", "2-20-2.html.csv", "A#B\n3#5")
    fresh = corpus_doc("tabfact", "2-21-2.html.csv", "A#B\n9#3")
    blocked = r.blocked_groups(
        [[other, viewed], [sibling], [fresh]], {"2-20-1.html.csv"}, {r.sha(viewed["body"].encode())}
    )
    assert blocked == {
        r.sha(b'[["boolq","0"],["boolq","1"]]'): {"earlier_passage"},
        r.sha(b'[["tabfact","2-20-2.html.csv"]]'): {"earlier_page"},
    }


def test_format_readme_cannot_leak_its_example(monkeypatch):
    source = corpus_doc("boolq", "0", "Fictional BOOK titled: School")
    monkeypatch.setattr(r, "EXAMPLE_PASSAGE", r.normalized_hash("fictional book titled school"))
    result = r.blocked_groups([[source]], set(), set())
    assert list(result.values()) == [{"format_example"}]


@pytest.mark.parametrize("corpus", ("tabfact", "boolq"))
def test_projection_preserves_exact_original_body_and_query_without_metadata(corpus):
    table = corpus == "tabfact"
    uri = "4-5-6.html.csv" if table else "100"
    doc = corpus_doc(corpus, uri, "A#H\n#É\n3#0" if table else "First line\n Second line. ")
    block = "Caption: Fixture" + r.TABLE if table else "Article: Fixture" + r.PASSAGE
    block += doc["body"]
    query = doc["items"][0][1]

    def render(kind, source, question):
        return f"{kind} task.\n\n{source}\n\nAsk: {question}"

    task = render(corpus, block, query)
    original = {
        "id": "invented",
        "group": "group",
        "task": task,
        "task_sha256": r.sha(task.encode()),
        "uri": uri,
        "unused": 99,
    }
    projected = r.projection(corpus, original, doc, lambda _: block, render)
    assert projected == {
        "id": "invented",
        "group": "group",
        "task": task,
        "corpus": corpus,
        "source": block,
        "query": query,
    }
    with pytest.raises(ValueError, match="Rendering"):
        r.projection(corpus, original, doc, lambda _: block[:-1], render)
    with pytest.raises(ValueError, match="shortened"):
        r.projection(corpus, original, dict(doc, body=doc["body"] + "!"), lambda _: block, render)


def test_preserve_order_and_keep_references_separate():
    rows = [{"id": f"i{i}", "group": f"g{i}"} for i in range(7)]
    kept, excluded, reasons = r.partition(rows, [2, 3, 5, 6], {"g5": {"previous"}}, {"g0", "g5"})
    assert kept == [rows[2], rows[3], rows[6]]
    assert excluded == [rows[5]] and reasons == {"previous": 1}
    first = r.key_bytes(kept, {"i2": 1, "i3": 0, "i6": 0, "i1": 1})
    assert [json.loads(line) for line in first.splitlines()] == [
        {"id": "i2", "label": 1},
        {"id": "i3", "label": 0},
        {"id": "i6", "label": 0},
    ]
    assert all("label" not in item for item in rows)
    with pytest.raises(ValueError, match="Residual"):
        r.partition(rows, [2, 3, 5, 6], {}, {"g5"})
    for invalid in [True, 0.0, 2, None, "1"]:
        with pytest.raises(ValueError, match="binary"):
            r.key_bytes(kept[:1], {"i2": invalid})


def test_atomic_publication_fails_closed_on_changes(tmp_path):
    path = tmp_path / "scratch" / "private"
    r.write_once(path, b"fixed\n")
    r.write_once(path, b"fixed\n")
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError, match="Changed"):
        r.write_once(path, b"replacement\n")
    assert path.read_bytes() == b"fixed\n"
    link = path.parent / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="symlink"):
        r.write_once(link, b"fixed\n")


def test_public_reconstruction_requires_exact_commitment():
    rows = [{"id": "fixture", "group": "G"}]
    with pytest.raises(ValueError, match="Missing candidate"):
        r.candidate_ranks(None, rows, 0, set())
    with pytest.raises(ValueError, match="Changed source"):
        r.candidate_ranks(None, rows, 0, set(), "0" * 64)
