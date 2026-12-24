"""Verify the printed grids independently and exercise all three token contracts."""

from collections import Counter
from hashlib import sha256
from itertools import batched, product
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def study():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import layout_inputs

        yield layout_inputs


def test_grid_labels_and_disjoint_families(study):
    from fluoroscope.reviewer.data import jsonl

    rows = study.rows()
    assert len(rows) == len({r["request_id"] for r in rows}) == 6144
    assert (
        sha256(jsonl(rows)).hexdigest()
        == "2aecac2861b4029dbc72091b2c02ce73d66d126c5d40d0c60b696c262b65394b"
    )
    seen = {frozenset(a + b) for *_, a, b in study.pilot._families()}
    assert len(seen) == 32
    strata = Counter()
    for i, family in enumerate(batched(rows, 96)):
        case = f"layout-{i:04d}"
        named, target = family[0]["named"], family[0]["target"]
        strata[named, target] += 1
        rival = "AB".replace(named, "")
        columns = set()
        variants = product(
            ("claimed", "rival", "neutral"),
            "AB",
            "AB",
            ("XY", "YX"),
            "AB",
            ("01", "10"),
        )
        fields = ("cue", "w0", "w1", "assignment", "first", "order")
        for r, variant in zip(family, variants, strict=True):
            assert tuple(r[k] for k in fields) == variant
            assert (r["case"], r["named"], r["target"]) == (case, named, target)
            key = "/".join((case, *variant))
            assert r["request_id"] == sha256(key.encode()).hexdigest()[:16]
            cue, w0, w1, assignment, first, order = variant
            intro, _, labels, top, bottom, claim, _ = r["prompt"].splitlines()
            if cue == "neutral":
                assert intro == "Before the runs, I recorded the date by hand."
            else:
                method = named if cue == "claimed" else rival
                assert intro == f"Before the runs, I mentioned method {method} by name."
            assert claim == (
                f"Claim: Method {named} had a higher accuracy than method {rival} "
                f"on benchmark {target}."
            )
            assert top[0] == first
            header = "".join(cell[-1] for cell in labels.split(" | ")[1:])
            assert header == (assignment if order == "01" else assignment[::-1])
            by_method = {}
            for line in (top, bottom):
                label, *values = line.split(" | ")
                by_method[label] = dict(zip(header, map(int, values), strict=True))
            assert (r["truth"] == "YES") == (
                by_method[named][target] > by_method[rival][target]
            )
            pair = []
            for bench, winner in zip(assignment, (w0, w1), strict=True):
                a, b = (by_method[m][bench] for m in "AB")
                assert ("A" if a > b else "B") == winner
                pair.extend(sorted((a, b)))
            columns.add(tuple(pair))
        assert len(columns) == 1
        signature = frozenset(columns.pop())
        assert len(signature) == 4 and 55 <= min(signature) <= max(signature) <= 95
        assert signature not in seen
        seen.add(signature)
    assert strata == dict.fromkeys(product("AB", "XY"), 16)


def _token_stub(row, spec):
    ids = [0] * spec.width
    method = dict(zip("AB", spec.methods, strict=True))
    benchmark = dict(zip("XY", spec.benchmarks, strict=True))
    lines = row["prompt"].splitlines()
    if row["cue"] != "neutral":
        ids[spec.name] = method[lines[0].split()[6]]
    h = spec.header
    ids[h], ids[h + 3] = (benchmark[s[-1]] for s in lines[2].split(" | ")[1:])
    pos = h + 5
    for line in lines[3:5]:
        name, a, b = line.split(" | ")
        ids[pos] = ord(name)
        ids[pos + 3] = int(a)
        ids[pos + 3 + (spec.row_width - 2) // 2] = int(b)
        pos += spec.row_width
    ids[pos + 3] = method[row["named"]]
    ids[pos + 10] = method["AB".replace(row["named"], "")]
    ids[pos + 13] = benchmark[row["target"]]
    return ids


@pytest.mark.parametrize("model_key", ["qwen", "gemma", "llama"])
def test_token_edits(study, monkeypatch, model_key):
    from fluoroscope.reviewer import model

    examples = study.rows()
    spec = study.LAYOUTS[model_key]
    data = [_token_stub(r, spec) for r in examples]
    answers = {"YES": [spec.answers[0]], "NO": [spec.answers[1]]}
    encoded = model.Inputs(data, answers)
    monkeypatch.setattr(model, "encode", lambda *_: encoded)
    assert study.encode_rows(None, examples, model_key) is encoded
    for index, expected in ((1, "Column"), (2, "Row"), (4, "Assignment")):
        broken = [p.copy() for p in data[:8]]
        broken[index][0] = 99
        with pytest.raises(ValueError, match=expected):
            study._check_grid(broken, spec)
    for i in range(32, 64):
        data[i][1] += 1
    with pytest.raises(ValueError, match="named method"):
        study.encode_rows(None, examples, model_key)
    data[0].pop()
    with pytest.raises(ValueError, match="sized"):
        study.encode_rows(None, examples, model_key)
    answers["YES"] = [0]
    with pytest.raises(ValueError, match="answer"):
        study.encode_rows(None, examples, model_key)
    examples[0]["truth"] = "invalid"
    with pytest.raises(ValueError, match="inputs"):
        study.encode_rows(None, examples, model_key)
