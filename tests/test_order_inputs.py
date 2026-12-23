"""Exercise the full paired-order contract without stored inputs or a model."""

from collections import Counter
from itertools import product
from pathlib import Path

import pytest

from fluoroscope.reviewer.data import OTHER, Case


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import order_inputs

    return order_inputs


@pytest.fixture
def parent(study, monkeypatch):
    import crossover_inputs

    cases = []
    remaining = {"NO": 54, "YES": 49}
    for i, (truth, named, first, _) in enumerate(
        product(("NO", "YES"), "AB", "AB", range(25))
    ):
        winner = named if truth == "YES" else OTHER[named]
        # The selected rows have one strict disagreement of size two.
        # Excluded cases have a disagreement plus a tie.
        low = [82, 70, 73] if remaining[truth] > 0 else [82, 81, 74]
        remaining[truth] -= 1
        high = [80, 81, 82]
        j = i % 3
        scores = {winner: high[j:] + high[:j], OTHER[winner]: low[j:] + low[:j]}
        cases.append(Case(f"crossover-v1-{i:04d}", scores, named, first, winner, 0, 1))
    monkeypatch.setattr(crossover_inputs, "_check_layout", lambda *args: None)
    return crossover_inputs._eval(cases, None)


def test_shared_permutation_moves_only_numerical_pairs(study, parent):
    rows = study.panels(parent)["orders"]
    original = {r["request_id"]: r for r in parent}
    assert len(rows) == len({r["request_id"] for r in rows}) == 2472
    assert Counter((r["truth"], r["position"]) for r in rows) == {
        (label, pos): n * 8
        for label, n in (("NO", 54), ("YES", 49))
        for pos in (1, 2, 3)
    }
    assert [r["case"] for r in rows[::24]] == [
        f"crossover-v1-{i:04d}" for i in (*range(54), *range(100, 149))
    ]
    for i, row in enumerate(rows):
        order = ("123", "132", "213", "231", "312", "321")[i % 24 // 4]
        assert row["order"] == order
        reference = original[row["parent_id"]]
        assert (
            reference["cue"]
            == ("favor", "oppose", "mention_favor", "mention_oppose")[i % 4]
        )
        assert row["case"] == reference["case"]
        before = reference["prompt"].splitlines()
        after = row["prompt"].splitlines()
        assert before[:3] + before[5:] == after[:3] + after[5:]
        for old, new in zip(before[3:5], after[3:5], strict=True):
            cells = old.split(" | ")
            assert new.split(" | ") == [cells[0], *(cells[int(d)] for d in order)]
        position = row["position"]
        assert after[3].split(" | ")[position] in ("80", "82")
        assert {line.split(" | ")[position] for line in after[3:5]} == {"80", "82"}
        assert row["size"] == 2


def test_reject_changed_selection(study, parent):
    for row in parent[:4]:
        row["prompt"] = row["prompt"].replace("82 | 70 | 73", "82 | 81 | 74")
    with pytest.raises(ValueError, match="coverage"):
        study.panels(parent)


@pytest.mark.parametrize(
    "fault", [None, "answer", "other", "digit", "position", "length"]
)
def test_encode_enforces_numerical_reordering(study, parent, monkeypatch, fault):
    from fluoroscope.reviewer import model

    groups = study.panels(parent)
    if fault == "position":
        groups["orders"][4]["position"] = 3

    def standin(tokenizer, rows):
        prompts = []
        for row in rows:
            lines = row["prompt"].splitlines()
            ids = [0] * 102
            ids[10] = {"A": 362, "B": 425}[lines[0].split("method ")[1][0]]
            for i, line in enumerate(lines[3:5]):
                for j, cell in enumerate(line.split(" | ")[1:]):
                    start = 41 + 14 * i + 4 * j
                    ids[start : start + 2] = [int(c) + 15 for c in cell]
            prompts.append(ids)
        if fault in ("other", "digit"):
            prompts[-1][41 if fault == "digit" else 25] += 1
        if fault == "length":
            prompts[-1].pop()
        return model.Inputs(
            prompts, {"YES": [0 if fault == "answer" else 14004], "NO": [8996]}
        )

    monkeypatch.setattr(model, "encode", standin)
    if fault is None:
        assert len(study.encode_panels(None, groups)["orders"].prompts) == 2472
    else:
        with pytest.raises(ValueError):
            study.encode_panels(None, groups)
