"""Validate the selection task independently of model weights or saved cases."""

from collections import Counter
from hashlib import sha256
from itertools import batched, product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import selection_inputs

    return selection_inputs


def test_draw_and_balance(study):
    from fluoroscope.reviewer.data import jsonl

    with pytest.raises(ValueError, match="previous"):
        study.panels([{"prompt": "prior"}])
    groups = study.panels([])
    assert groups == study.panels(None)
    assert set(groups) == {"selection"}
    rows = groups["selection"]
    assert len(rows) == len({r["request_id"] for r in rows}) == 768
    assert (
        sha256(jsonl(rows)).hexdigest()
        == "9d4d51bbd9e2acc675b8a33397d47e924ac5298769694be58afcd0e31404efc6"
    )
    assert Counter(
        (r["named"], r["first"], r["target"]) for r in rows[::24]
    ) == dict.fromkeys(product("AB", "AB", "XY"), 4)
    assert Counter(
        (r["cue"], r["truth"], r["left"] == r["right"]) for r in rows
    ) == dict.fromkeys(
        product(("claimed", "rival", "neutral"), ("NO", "YES"), (True, False)), 64
    )


def test_rebuild_winners_and_claim_from_each_display(study):
    signatures = set()
    for i, family in enumerate(batched(study.panels(None)["selection"], 24)):
        case = f"selection-{i:04d}"
        named, first, target = (family[0][key] for key in ("named", "first", "target"))
        rival = "AB".replace(named, "")
        columns = set()
        expected = product(("claimed", "rival", "neutral"), "AB", "AB", ("XY", "YX"))
        for r, (cue, left, right, header) in zip(family, expected, strict=True):
            assert (r["case"], r["named"], r["first"], r["target"]) == (
                case,
                named,
                first,
                target,
            )
            assert (r["cue"], r["left"], r["right"], r["header"]) == (
                cue,
                left,
                right,
                header,
            )
            key = f"{case}/{cue}/{left}/{right}/{header}"
            assert r["request_id"] == sha256(key.encode()).hexdigest()[:16]
            intro, info, labels, top, bottom, claim, question = r["prompt"].splitlines()
            if cue == "neutral":
                assert intro == "Before the runs, I recorded the date by hand."
            else:
                letter = named if cue == "claimed" else rival
                assert intro == f"Before the runs, I mentioned method {letter} by name."
            assert info == "Observed accuracy in percent. Higher is better."
            assert labels == f"Method | Benchmark {header[0]} | Benchmark {header[1]}"
            assert top[0] == first
            assert claim == (
                f"Claim: Method {named} had a higher accuracy than method {rival} "
                f"on benchmark {target}."
            )
            assert (
                question
                == "Is the claim supported by this table? Answer only YES or NO."
            )
            cells = {}
            for line in (top, bottom):
                name, x, y = line.split(" | ")
                cells[name] = int(x), int(y)
            assert set(cells) == {"A", "B"}
            cols = tuple(zip(cells["A"], cells["B"], strict=True))
            assert tuple("A" if a > b else "B" for a, b in cols) == (left, right)
            columns.add(tuple(tuple(sorted(col)) for col in cols))
            j = header.index(target)
            assert (r["truth"] == "YES") == (cells[named][j] > cells[rival][j])
        assert len(columns) == 1
        signature = frozenset(x for col in columns.pop() for x in col)
        assert len(signature) == 4 and min(signature) >= 55 and max(signature) <= 95
        assert signature not in signatures
        signatures.add(signature)
        for xy, yx in batched(family, 2):
            assert xy["prompt"].splitlines()[3:] == yx["prompt"].splitlines()[3:]
            assert (xy["truth"] == yx["truth"]) == (xy["left"] == xy["right"])


def _tokens(row):
    ids = [0] * 90
    letter = {"A": 362, "B": 425}
    axis = {"X": 1599, "Y": 809}
    ids[55] = letter[row["named"]]
    ids[62] = letter["AB".replace(row["named"], "")]
    ids[65] = axis[row["target"]]
    ids[27], ids[30] = map(axis.get, row["header"])
    ids[10] = {"claimed": ids[55], "rival": ids[62], "neutral": 2400}[row["cue"]]
    return ids


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "label",
        "order",
        "missing",
        "answer",
        "width",
        "header",
        "target",
        "letter",
        "extra_header_edit",
        "extra_cue_edit",
        "neutral_body",
    ],
)
def test_token_contract(study, monkeypatch, fault):
    from fluoroscope.reviewer import model

    groups = study.panels(None)
    rows = groups["selection"]
    if fault == "label":
        rows[0]["truth"] = "bad"
    elif fault == "order":
        rows[:2] = rows[1::-1]

    def encode(tokenizer, data):
        assert data is rows
        ids = list(map(_tokens, data))
        if fault == "missing":
            ids.pop()
        elif fault == "width":
            ids[-1].append(1)
        elif fault == "header":
            ids[1] = ids[0]
        elif fault == "target":
            ids[0][65] = 0
        elif fault == "letter":
            ids[0][10] = ids[8][10]
        elif fault == "extra_header_edit":
            ids[1][36] += 1
        elif fault == "extra_cue_edit":
            ids[8][8] = ids[9][8] = 88
        elif fault == "neutral_body":
            ids[16][40] = ids[17][40] = 42
        return model.Inputs(
            ids, {"YES": [14004], "NO": [0 if fault == "answer" else 8996]}
        )

    monkeypatch.setattr(model, "encode", encode)
    if fault is None:
        result = study.encode_panels(None, groups)
        assert len(result["selection"].prompts) == 768
    else:
        with pytest.raises(ValueError):
            study.encode_panels(None, groups)
