"""Verification cases use two different truths for exactly the same choices."""

import json
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def scripts():
    with pytest.MonkeyPatch.context() as m:
        m.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import order_cases
        import order_infer

        yield order_cases, order_infer


def test_changed_target_and_reversal(scripts):
    cases, _ = scripts
    for t in ("net", "copy"):
        rows = list(
            cases.render(
                {"county": "00000", "task": t, "table": [[50, 40], [150, 175]]}
            )
        )
        assert len(rows) == 4
        for i, r in enumerate(rows):
            options = [
                int(line.split()[1])
                for line in r["prompt"].splitlines()
                if line.startswith(("A.", "B."))
            ]
            assert (
                options[r["correct"] ^ (i % 2)]
                == {"net": [10, -25], "copy": [50, 150]}[t][i // 2]
            )
        assert rows[0]["correct"] != rows[2]["correct"]
        assert rows[0]["prompt"].replace("period X", "period Y") == rows[2]["prompt"]
    with pytest.raises(ValueError, match="coincide"):
        list(cases.render({"task": "net", "county": "0", "table": [[4, 2], [6, 4]]}))


def test_manifest_and_source_checks(scripts):
    cases, _ = scripts
    src = json.loads((cases.STUDY / "inputs.json").read_bytes())
    assert src["sha256"] == cases.DIGEST
    assert set(src["splits"]["pilot"]["states"]).isdisjoint(
        src["splits"]["assessment"]["states"]
    )
    assert len(src["splits"]["assessment"]["states"]) == 43
    with pytest.raises(ValueError, match="release"):
        cases.source(b"change")


def test_grouping_and_resume(scripts, tmp_path):
    _, runner = scripts
    rows = [{"id": str(i), "tokens": [0] * (1 + i % 3)} for i in range(101)]
    groups = runner.batches(rows)
    assert sorted(r["id"] for b in groups for r in b) == sorted(r["id"] for r in rows)
    assert all(
        1 <= len(b) <= runner.BATCH and len({len(r["tokens"]) for r in b}) == 1
        for b in groups
    )
    p = tmp_path / "observations"
    runner.atomic(p, b"unchanged")
    runner.atomic(p, b"unchanged")
    with pytest.raises(ValueError, match="Conflict"):
        runner.atomic(p, b"other")
    assert p.read_bytes() == b"unchanged"


def test_resource_stop(scripts, monkeypatch):
    _, runner = scripts

    def checks(command, **kwargs):
        if command[0] == "vm_stat":
            return "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapouts: 20001."
        return "Now drawing from 'AC Power'"

    monkeypatch.setattr(runner.subprocess, "check_output", checks)
    assert runner.safe(20000) == 20001
    with pytest.raises(RuntimeError, match="swap"):
        runner.safe(0)
    monkeypatch.setattr(
        runner.subprocess, "check_output", lambda *a, **k: "Battery Power"
    )
    with pytest.raises(RuntimeError, match="battery"):
        runner.safe(None)


def test_direct_recount_is_invariant_to_the_reference_encoding(scripts):
    import check_order_allocation as cross

    model_names = cross.JUDGES
    refs = {}
    choices = {}
    for period in "XY":
        for flip in (0, 1):
            name = f"11111-net-{period}-{flip}"
            correct = 80 if period == "X" else 90
            a, b = (90, 80) if flip else (80, 90)
            refs[name] = (correct, a, b)
            for member, vote in zip(model_names, [correct, a, a], strict=True):
                choices[member, name] = vote
    n, totals, opp, active, hits, _ = cross.report(refs, choices, "net")
    assert n == 2 and totals[model_names[0]] == 4
    assert (totals["000"], totals["001"], totals["010"], totals["011"]) == (2, 4, 4, 2)
    assert opp["001"] == opp["010"] == 4
    assert active == hits == {model_names[0]: 2}
