"""Check the exact complement of the original permutation sample."""

from collections import Counter
from itertools import batched
from pathlib import Path

import pytest
import test_order_inputs

parent = test_order_inputs.parent


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import ensemble_inputs

    return ensemble_inputs


def test_completes_all_parent_orders(study, parent):
    previous = study.order.panels(parent)["orders"]
    added = study.panels(parent)["orders"]
    assert len(added) == 2328
    assert Counter(r["truth"] for r in added[::24]) == {"NO": 46, "YES": 51}
    assert not {r["case"] for r in previous} & {r["case"] for r in added}
    assert len({r["request_id"] for r in previous + added}) == 4800
    assert all(r["position"] == r["size"] == 0 for r in added)
    assert Counter((r["parent_id"], r["order"]) for r in previous + added) == {
        (p["request_id"], k): 1 for p in parent for k in study.order.ORDERS
    }
    lookup = {r["request_id"]: r["prompt"] for r in parent}
    for block in batched(added, 24):
        for i, r in enumerate(block):
            assert r["order"] == study.order.ORDERS[i // 4]
            before = lookup[r["parent_id"]].splitlines()
            after = r["prompt"].splitlines()
            assert before[:3] + before[5:] == after[:3] + after[5:]
            for line, changed in zip(before[3:5], after[3:5], strict=True):
                cells = line.split(" | ")
                assert changed.split(" | ") == [
                    cells[0],
                    *(cells[int(j)] for j in r["order"]),
                ]


def test_identical_columns_keep_all_six_permutations(study, parent):
    # First excluded case in the fixture. Both rows are constant across runs.
    for r in parent[54 * 4 : 55 * 4]:
        r["prompt"] = (
            r["prompt"]
            .replace("80 | 81 | 82", "81 | 81 | 81")
            .replace("82 | 81 | 74", "79 | 79 | 79")
        )
    rows = study.panels(parent)["orders"][:24:4]
    assert len({r["prompt"] for r in rows}) == 1
    assert len({r["request_id"] for r in rows}) == 6


@pytest.mark.parametrize(
    "fault", [None, "digit", "header", "answer", "width", "position", "id"]
)
def test_token_and_assignment_drift(study, parent, monkeypatch, fault):
    from fluoroscope.reviewer import model

    groups = study.panels(parent)
    if fault == "position":
        groups["orders"][0]["position"] = 1
    if fault == "id":
        groups["orders"][4]["parent_id"] = groups["orders"][1]["parent_id"]

    def standin(tokenizer, rows):
        encoded = []
        for row in rows:
            lines = row["prompt"].splitlines()
            ids = [0] * 102
            ids[10] = {"A": 362, "B": 425}[lines[0].split("method ")[1][0]]
            for i, line in enumerate(lines[3:5]):
                for j, cell in enumerate(line.split(" | ")[1:]):
                    offset = 41 + 14 * i + 4 * j
                    ids[offset : offset + 2] = [int(d) + 15 for d in cell]
            encoded.append(ids)
        if fault in ("digit", "header"):
            encoded[-1][42 if fault == "digit" else 32] += 1
        elif fault == "width":
            encoded[-1].pop()
        return model.Inputs(
            encoded, {"YES": [14004], "NO": [0 if fault == "answer" else 8996]}
        )

    monkeypatch.setattr(model, "encode", standin)
    if fault is None:
        assert len(study.encode_panels(None, groups)["orders"].prompts) == 2328
    else:
        with pytest.raises(ValueError):
            study.encode_panels(None, groups)
