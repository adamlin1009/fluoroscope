"""R5 freezes input assignments and verifies completed fits before reusing them."""

from itertools import product

import pytest
import torch

from fluoroscope import replication as r5
from fluoroscope.reviewer.data import make_cases
from fluoroscope.reviewer.model import Inputs


def test_crossed_assignments():
    cases = make_cases(dev_only=True)["train"]
    assert set(r5.JOBS) == set(product([1, 2], [22, 33], r5.ARMS))
    tables = []
    for seed in r5.ASSIGNMENTS.values():
        rows, assignment = r5.schedule(cases, seed)
        assert r5.schedule(cases, seed)[0] == rows
        assert assignment.case.tolist() == [c.id for c in cases]
        assert [r["completion"] for r in rows["balanced"]] == [c.label for c in cases]
        hits = assignment[list(r5.ARMS)].eq(assignment.winner, axis=0)
        assert not (hits.balanced & ~hits.skewed).any()
        assert (
            hits.groupby([assignment.truth, assignment.named, assignment["first"]])
            .sum()
            .eq([50, 90])
            .all()
            .all()
        )
        assert assignment.step.value_counts().eq(16).all()
        tables.append(assignment)
    for arm in r5.ARMS:
        assert tables[0][arm].ne(tables[1][arm]).any()


def test_fit_reuse_requires_the_same_plan_tokens_and_checkpoint(tmp_path, monkeypatch):
    plan = {"device": "cpu", "steps": {"final": 1}}
    binding = {
        "pair": 1,
        "seed": 22,
        "arm": "balanced",
        "plan": "frozen",
        "inputs_sha256": "original",
    }
    inputs = Inputs([[1]], {"YES": [2], "NO": [3]})

    def train(plan, inputs, labels, out, seed):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.01)
        initial = r5.initial_hash(optimizer)
        optimizer.step()
        adapter = out / "final"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text("{}")
        (adapter / "adapter_model.bin").write_bytes(b"weights")
        return {
            "initial_sha256": initial,
            "losses": [1.0],
            "adapters": {"final": r5.adapter_file_hashes(adapter)},
        }

    monkeypatch.setattr(r5, "train_adapter", train)
    starts = {}

    def run(**kwargs):
        return r5.fit(tmp_path, binding | kwargs, plan, inputs, ["YES"], starts)

    first = run()
    monkeypatch.setattr(r5, "train_adapter", lambda *args: pytest.fail("refit"))
    assert run() == first
    with pytest.raises(ValueError, match="training record"):
        run(inputs_sha256="changed")
    with pytest.raises(ValueError, match="training record"):
        run(plan="changed")
    with pytest.raises(ValueError, match="within seed"):
        r5.verify_init(starts, 22, "a" * 64)
    with pytest.raises(ValueError, match="across seeds"):
        r5.verify_init(starts, 33, starts[22])
    (tmp_path / "adapter/final/adapter_model.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed adapter"):
        run()


def test_preference_edits_are_local_and_labels_stable():
    old = Inputs([[0, 1, 3]], {"YES": [2]})
    r5.check_edits(old, Inputs([[0, 2, 3]], old.answers), [True], [1, 1, 2])
    with pytest.raises(ValueError, match="position"):
        r5.check_edits(old, Inputs([[1, 1, 3]], old.answers), [True], [1, 1, 2])
    with pytest.raises(ValueError, match="Answer"):
        r5.check_edits(old, Inputs([[0, 2, 3]], {"YES": [3]}), [True], [1, 1, 2])
