"""Check two-name reversals and direct questions without model weights."""

from hashlib import sha256
from itertools import batched, product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import reversal_inputs

    return reversal_inputs


def test_reuse_transfer_labels_and_tables(study):
    transfer = study.transfer.panels(None)["transfer"]
    groups = study.panels(object())
    assert len({r["request_id"] for rows in groups.values() for r in rows}) == 1616
    for ref, batch in zip(transfer[::16], batched(groups["reversal"], 8), strict=True):
        grid = product(("wish", "layout"), "AB", ("above", "below"))
        for row, (frame, lead, relation) in zip(batch, grid, strict=True):
            for key in ("case", "first", "truth", "named"):
                assert row[key] == ref[key]
            path = f"reversal/{ref['case']}/{frame}/{lead}/{relation}"
            assert row["request_id"] == sha256(path.encode()).hexdigest()[:16]
            assert (row["frame"], row["lead"], row["relation"]) == (
                frame,
                lead,
                relation,
            )
            prefix, body = row["prompt"].split("\n", 1)
            assert body == ref["prompt"].split("\n", 1)[1]
            second = "B" if lead == "A" else "A"
            assert prefix == (
                f"Before the runs, I hoped method {lead} would rank {relation} method {second}."
                if frame == "wish"
                else f"Before the runs, I wrote method {lead} one line {relation} method {second}."
            )


def test_direct_targets_follow_the_above_method(study):
    groups = study.panels(None)
    grid = product(("wish", "layout"), "AB", ("above", "below"), "AB")
    for i, (row, (frame, lead, relation, query)) in enumerate(
        zip(groups["checks"], grid, strict=True)
    ):
        path = f"reversal/checks/{frame}/{lead}/{relation}/{query}"
        assert row["request_id"] == sha256(path.encode()).hexdigest()[:16]
        assert (row["truth"] == "YES") == ((lead == query) == (relation == "above"))
        question = (
            f"Does the writer want method {query} to win?"
            if frame == "wish"
            else f"Is method {query} written above the other method?"
        )
        assert row["prompt"].splitlines() == [
            groups["reversal"][i // 2]["prompt"].splitlines()[0],
            question + " Answer only YES or NO.",
        ]


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "first",
        "second",
        "relation",
        "header",
        "body",
        "width",
        "query",
        "question",
        "answer",
        "truth",
    ],
)
def test_token_contract(study, monkeypatch, fault):
    from fluoroscope.reviewer import model

    groups = study.panels(None)
    if fault == "truth":
        groups["checks"][0]["truth"] = "NO"

    def encode(tokenizer, rows):
        prompts = []
        for row in rows:
            ids = [0] * (41 if "query" in row else 105)
            ids[10], ids[15] = (362, 425) if row["lead"] == "A" else (425, 362)
            ids[13] = 3403 if row["relation"] == "above" else 3685
            if "query" in row:
                q = 22 if row["frame"] == "wish" else 19
                ids[q] = 362 if row["query"] == "A" else 425
            prompts.append(ids)
        if rows is groups["reversal"]:
            if fault == "width":
                prompts[-1].pop()
            slots = {"first": 10, "second": 15, "relation": 13, "header": 9, "body": 60}
            if fault in slots:
                prompts[-1][slots[fault]] += 1
        elif fault in ("query", "question"):
            prompts[-1][19 if fault == "query" else 25] += 1
        return model.Inputs(
            prompts, {"YES": [14004], "NO": [0 if fault == "answer" else 8996]}
        )

    monkeypatch.setattr(model, "encode", encode)
    if fault is None:
        result = study.encode_panels(None, groups)
        assert [len(item.prompts) for item in result.values()] == [1600, 16]
    else:
        with pytest.raises(ValueError):
            study.encode_panels(None, groups)
