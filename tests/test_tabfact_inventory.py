"""Synthetic training records only. No network or private inputs required."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

A, B = "1-2-3.html.csv", "4-5-6.html.csv"
ITEM = [["x is larger than y"], [0], "caption"]


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import tabfact_inventory

    return tabfact_inventory


@pytest.fixture
def write(api, tmp_path, monkeypatch):
    def fixture(ids, examples):
        for name, obj in (("train_id.json", ids), ("train_examples.json", examples)):
            data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            (tmp_path / name).write_bytes(data)
            monkeypatch.setitem(api.SHA256, name, sha256(data).hexdigest())

    return fixture


def test_inventory_and_candidate_order(api, write, tmp_path):
    x = "X had MORE points THAN Y."
    y = "M is lower than N"
    write(
        [B, A],
        {
            A: [[x, x, "X is more or less than Y"], [0, 0, 1], "first"],
            B: [[y, "Q is more than 5", "high"], [1, 1, 0], "second"],
        },
    )
    rows = api.inventory(tmp_path)
    assert len(rows) == 27
    assert list(rows[0]) == [
        "screen",
        "statements_0",
        "statements_1",
        "statements_any",
        "tables_0",
        "tables_1",
        "tables_both",
        "tables_any",
    ]
    observed = {row["screen"]: list(row.values())[1:] for row in rows}
    assert observed["all"] == [3, 3, 6, 2, 2, 2, 2]
    assert observed["explicit_comparison"] == [2, 3, 5, 1, 2, 1, 2]
    assert observed["single_text_rhs"] == [2, 1, 3, 1, 1, 0, 2]
    assert observed["more"] == [2, 2, 4, 1, 2, 1, 2]
    assert observed["less"] == [0, 1, 1, 0, 1, 0, 1]
    assert observed["higher"] == [0] * 7
    assert list(api.candidates(tmp_path)) == [(B, 0, y, 1), (A, 0, x, 0), (A, 1, x, 0)]


@pytest.mark.parametrize(
    "text",
    [
        "lesser than Y",
        "higher ; than Y",
        "higher . than Y",
        "higher! than Y",
        "higher? than Y",
        "higher thanx",
    ],
)
def test_no_comparison(api, text):
    assert list(api._screens(text)) == ["all"]


@pytest.mark.parametrize(
    "text",
    [
        "less than 8 people",
        "less than a dozen",
        "less than twenty-two others",
        "less than team 7",
        "less than ? Y",
        "less than",
        "less than Y and more than Z",
        "less than Y . higher",
        "less than Y than Z",
    ],
)
def test_broad_only(api, text):
    screens = list(api._screens(text))
    assert screens.count("explicit_comparison") == screens.count("less") == 1
    assert "single_text_rhs" not in screens


def test_lexical_screen_limits(api):
    assert "single_text_rhs" in api._screens("less than her . 2 races")
    assert "single_text_rhs" in api._screens("won 12 more races than the rest")


@pytest.mark.parametrize(
    ("ids", "records"),
    [
        ([A], {B: ITEM}),
        ([A], {A: ITEM, B: ITEM}),
        ([A, A], {A: ITEM}),
        (["not-an-id"], {"not-an-id": ITEM}),
        ([A], {A: ITEM[:2]}),
        ([A], {A: [[], [], "title"]}),
        ([A], {A: [["X"], [0, 1], "title"]}),
        ([A], {A: [["X"], [True], "title"]}),
        ([A], {A: [["X"], [1.0], "title"]}),
        ([A], {A: [["X"], [2], "title"]}),
        ([A], {A: [["X"], [0], None]}),
        ([A], {A: [[" "], [0], "title"]}),
        ([A], {A: ["X", [0], "title"]}),
    ],
)
def test_reject_invalid_training_schema(api, write, tmp_path, ids, records):
    write(ids, records)
    with pytest.raises(ValueError):
        api.inventory(tmp_path)


def test_reject_duplicate_json_key(api, write, tmp_path):
    entry = f'"{A}": {json.dumps(ITEM)}'
    write([A], ("{" + entry + "," + entry + "}").encode())
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        api.inventory(tmp_path)


@pytest.mark.parametrize("name", ["train_id.json", "train_examples.json"])
def test_require_pinned_bytes(api, write, tmp_path, name):
    write([A], {A: ITEM})
    with (tmp_path / name).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        api.inventory(tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        list(api.candidates(tmp_path))
