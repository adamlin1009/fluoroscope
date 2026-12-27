"""Only fabricated cells, packet IDs and button presses. No real human answers."""

import json
from dataclasses import replace
from itertools import product

import pytest

from studies.review_value.human import audit, forms, workflow


def source(i=0, drafts=(1, 0, 1), body="Variety#Bins\r\nApple#5\r\nPear#3"):
    uid, group = f"tabfact-{i:024x}", f"secret-{i}"
    task = forms.PREFIX + "Orchard" + forms.TABLE + body + forms.CLAIM + f"Claim {i}"
    roster = {"id": uid, "group": group, "task_sha256": forms.digest(task.encode())}
    raw = dict(roster, uri="hidden.csv", task=task)
    ballot = dict(
        id=uid, group=group, drafts=list(drafts), votes=None, signals=None, blind=None, pooled=None
    )
    return raw, roster, ballot


def example(i, drafts=(1, 0, 1)):
    return forms.case_for(*source(i, drafts))


def test_blank_form_preserves_evidence_and_hides_data():
    data, roster, ballot = source(body="Name#Count\r\n</script><a>&π#2\r\n  #")
    item = forms.case_for(data, roster, ballot)
    token, rendered = forms.packet([item], "Example notice")
    assert b"</script><a>" not in rendered
    assert b"secret-" not in rendered and item.uid.encode() not in rendered
    obj = json.loads(audit.EMBED.findall(rendered)[0])
    assert set(obj) == {"items", "notice", "packet"} and obj["packet"] == token
    assert obj["items"] == [item.stimulus()]
    assert audit.recover_hash(obj["items"][0]) == roster["task_sha256"]
    relabeled = replace(item, uid="unused", stratum="unanimous")
    assert forms.packet([relabeled], "Example notice") == (token, rendered)


@pytest.mark.parametrize("drafts", [(1, 1), (1, True, 0), (0, 2, 0), (1, "YES", 1)])
def test_bad_ballot(drafts):
    with pytest.raises(ValueError):
        example(0, drafts)


def test_verified_source_only():
    raw, roster, ballot = source()
    for row in (dict(raw, group="other"), dict(raw, task=raw["task"] + " "), dict(raw, key=9)):
        with pytest.raises(ValueError):
            forms.case_for(row, roster, ballot)
    with pytest.raises(ValueError):
        forms.case_for(raw, roster, dict(ballot, label=1))
    with pytest.raises(ValueError):
        forms.case_for(*source(body="Header#Bins\r\nUnpaired"))


def test_sample_and_order_reproduced_without_source_order():
    cases = [example(i, d) for i, d in enumerate(product((0, 1, None), repeat=3))]
    chosen = forms.select(cases, sample=1)
    assert len(chosen) == 7
    assert sum(c.stratum == "split" for c in chosen) == 6
    controls = [c for c in cases if c.stratum == "unanimous"]
    assert chosen[-1] == min(controls, key=lambda c: audit.rank("controls", c.uid))
    for namespace in ("first", "second", "third"):
        expected = sorted(chosen, key=lambda c: audit.rank(namespace, c.uid))
        assert forms.order(forms.select(cases[::-1], 1), namespace) == expected


def buttons(ordered, token, entries):
    rows = [
        {
            "position": i,
            "answer": entries[c.uid][0],
            "code": entries[c.uid][1],
            "note": "Fixture only.",
        }
        for i, c in enumerate(ordered, 1)
    ]
    return dict(kind="final", current=1, packet=token, records=rows)


YES, NO, FLAG = ("YES", "clear"), ("NO", "clear"), ("YES", "table")


def test_validation_and_referral_rules():
    cases = [example(1)]
    form = buttons(cases, "token", {cases[0].uid: YES})
    row = form["records"][0]
    assert workflow.validate(forms.compact(form), "token", cases) == {cases[0].uid: YES}
    for malformed in (
        dict(form, records=[]),
        dict(form, records=[row, row]),
        dict(form, kind="checkpoint"),
        dict(form, packet="elsewhere"),
        dict(form, current=True),
        dict(form, extra=None),
        *(
            dict(form, records=[dict(row, **field)])
            for field in (
                {"position": 2},
                {"code": "bad"},
                {"note": " "},
                {"note": "💡" * 201},
                {"answer": "skip"},
                {"uid": 1},
            )
        ),
    ):
        with pytest.raises(ValueError):
            workflow.validate(forms.compact(malformed), "token", cases)
    with pytest.raises(ValueError):
        workflow.validate(b'{"kind":"final","kind":"checkpoint"}', "token", cases)
    assert workflow.decide(YES, YES) == ("agreement", "YES")
    assert workflow.decide(YES, NO) == ("refer", None)
    assert workflow.decide(YES, FLAG) == ("refer", None)
    assert workflow.decide(YES, FLAG, NO) == ("unresolved", None)
    assert workflow.decide(YES, NO, FLAG) == ("unresolved", None)
    assert workflow.decide(YES, NO, NO) == ("adjudicated", "NO")
    assert workflow.decide(FLAG, FLAG, YES) == ("adjudicated", "YES")


@pytest.mark.parametrize("referral", [True, False])
def test_offline_return_lock(tmp_path, referral):
    cases = [example(i) for i in range(5)]
    notice = "Fixture"
    issued, _ = workflow.prepare(tmp_path, cases, notice, True)
    assert issued["first"][1] != issued["second"][1]
    with pytest.raises(ValueError):
        workflow.disposition(tmp_path, cases, notice, "refer")
    values = {c.uid: YES for c in cases}
    for reader, (ordered, token, _) in issued.items():
        if referral and reader == "second":
            values[cases[0].uid] = NO
            values[cases[3].uid] = FLAG
        path = tmp_path / "returns" / (reader + ".json")
        path.write_bytes(forms.compact(buttons(ordered, token, values)))
    assert workflow.disposition(tmp_path, cases, notice, "refer") == {
        "referred": 2 if referral else 0
    }
    third = tmp_path / "third/workbook.html"
    assert third.exists() == referral
    if referral:
        with pytest.raises(ValueError):
            workflow.disposition(tmp_path, cases, notice, "seal")
        ordered = forms.order([cases[0], cases[3]], "third")
        token, content = forms.packet(ordered, notice)
        assert third.read_bytes() == content and b"Fixture only." not in content
        (tmp_path / "returns/third.json").write_bytes(
            forms.compact(buttons(ordered, token, values))
        )
    seal = workflow.disposition(tmp_path, cases, notice, "seal")
    assert seal["counts"] == (
        {"agreement": 3, "adjudicated": 1, "unresolved": 1} if referral else {"agreement": 5}
    )
    assert workflow.disposition(tmp_path, cases, notice, "verify") == seal
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        workflow.disposition(tmp_path, cases, notice, "seal")
    with pytest.raises(ValueError):
        workflow.prepare(tmp_path, cases, "changed notice", True)


def test_future_scorer_gate_and_paired_arithmetic(tmp_path, monkeypatch):
    from studies.review_value.human import score

    cases = [example(i, d) for i, d in enumerate(((1, 1, 0), (1, 0, 1), (1, 1, 1), (0, 0, 0)))]
    monkeypatch.setattr(score, "archive", lambda: (cases, "Fixture"))
    monkeypatch.setattr(score, "select", lambda values: values)
    monkeypatch.setattr(score, "PRIVATE", tmp_path)
    monkeypatch.setattr(score, "checked", lambda *args: pytest.fail("Premature access"))
    workflow.prepare(tmp_path, cases, "Fixture", True)
    with pytest.raises(ValueError, match="Final return required"):
        score.run()

    votes = [[1] * 3 for _ in range(3)]
    ballot = {"drafts": [1, 1, 0], "votes": votes, "label": 0}
    agreed = {"first": YES, "second": YES, "status": "agreement", "answer": "YES"}
    flagged = {"first": FLAG, "second": NO, "status": "unresolved", "answer": None}
    row = score.observation(ballot, flagged)
    # Either answer can be correct, but the two policies always issue the same one.
    assert row["adjudicated.gain.low"] == row["adjudicated.gain.high"] == 0
    assert row["adjudicated.differs.low"] == 0 and row["adjudicated.differs.high"] == 1
    votes[0][0] = None
    assert score.effects(ballot, 1)["gain"] == pytest.approx(-1 / 3)
    assert score.effects(ballot, 0)["gain"] == 0
    monkeypatch.setattr(score, "COUNTS", {"split": 2, "unanimous": 8})
    monkeypatch.setattr(score, "N", 11)
    report = score.summarize(
        cases,
        {c.uid: x for c, x in zip(cases, (agreed, agreed, flagged, agreed), strict=True)},
        {c.uid: ballot for c in cases},
    )
    assert report["split"]["all"]["agree"]["sampling_se"] == 0
    assert report["valid_triples"]["agree"]["mean"] == pytest.approx(0.6)
    assert report["valid_triples"]["agree"]["sampling_se"] == pytest.approx(
        0.8 * (0.75 * 0.5 / 2) ** 0.5
    )
    assert report["unanimous"]["resolved"]["n"] == 1
    assert report["trigger_minus_writer_all_original_inputs"]["adjudicated.low"] == pytest.approx(
        -2 / 33
    )
