import time
from copy import deepcopy

import pytest
from study import WORK
from collect import batches, verify_wire
from device import checkpointed, checked_block
from wire import END, audit, execute, fingerprint, request, queries
import budget


class CharacterToken:
    def apply_chat_template(self, conversation, **kwargs):
        assert kwargs["enable_thinking"] is False and kwargs["return_dict"] is False
        return list(conversation[0]["content"].encode())

    def decode(self, ids, **kwargs):
        assert not kwargs["skip_special_tokens"]
        return bytes(ids).decode()


class Generated:
    def __init__(self, model, diverge=False):
        self.model = model
        self.llm = self
        self.n = 0
        self.diverge = diverge

    def reset_prefix_cache(self):
        self.n += 1

    def generate(self, requests):
        out = []
        for q in requests:
            msg = bytes(q["ids"]).decode()
            if q["key"] == "w2" and "Failure" in msg:
                text = "Failure"
            elif q["key"] == "d0":
                text = "I checked it. VERDICT YES"
            elif "Reformat this" in msg:
                text = "The text supports it.\nVERDICT NO"
            elif "retry" in msg:
                text = "Not quite."
            else:
                text = "I checked it.\nVERDICT " + ("NO" if self.diverge and self.n else "YES")
            # Avoid fake byte IDs equal to a real stop token.
            text = text.replace("k", "c")
            ids = [*text.encode(), END[self.model][-1]]
            out.append((ids, dict(cached=0, seconds=0.1, clock="wave")))
        return out, dict(count=len(out), seconds=0.1)


def item(i, model="qwen"):
    r = dict(id=f"s{i}", task=f"Example {i}")
    if model != "qwen":
        r["drafts"] = ["Yes indeed.\nVERDICT YES", None, "I disagree.\nVERDICT NO"]
    return r


def test_no_label_path_and_attempts():
    tok = CharacterToken()
    for model in END:
        row = item(1, model)
        verify_wire([row], "evaluation", model)
        for key in ["reference", "score", "label", "metadata", "key", "group"]:
            with pytest.raises(ValueError):
                verify_wire([{**row, key: 0}], "evaluation", model)
        row["task"] = "Please retry"
        entries, waves = execute([row], model, tok, Generated(model))
        first, second = audit([row], model, tok, entries, waves)
        assert first == (3 if model == "qwen" else 5)
        assert second == first - (model != "qwen")
        if model != "qwen":
            assert {"d1", "pooled"}.isdisjoint(entries[0]["calls"])
            assert entries[0]["calls"]["d0"]["layout"] == "newline"
        broken = deepcopy(entries)
        broken[0]["calls"][broken[0]["order"][-1]]["attempts"][0]["input_hash"] = "wrong"
        with pytest.raises(ValueError):
            audit([row], model, tok, broken, waves)
        with pytest.raises(ValueError):
            request(tok, model, (queries(model, row)[0][0], "O" * 8300, 4))
    row = {"id": "x", "task": "Failure"}
    entries, waves = execute([row], "qwen", tok, Generated("qwen"))
    audit([row], "qwen", tok, entries, waves)
    fail = entries[0]["calls"]["w2"]
    assert fail["vote"] is None and len(fail["attempts"]) == 2
    fail["attempts"].pop()
    with pytest.raises(ValueError, match="Omitted"):
        audit([row], "qwen", tok, entries, waves)


def test_resume_and_mutation(tmp_path):
    rows = [item(i) for i in range(104)]
    job = dict(model="qwen")

    def maker():
        return Generated("qwen"), CharacterToken()

    def crash():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        checkpointed(job, rows, tmp_path, maker, crash, time.time() + 100)
    assert len(list(tmp_path.glob("block-*"))) == 1
    existing = next(tmp_path.glob("block-*")).read_bytes()
    blobs = checkpointed(job, rows, tmp_path, maker, lambda: None, time.time() + 100)
    assert blobs[0] == existing and len(blobs) == 3
    for i, (chunk, b) in enumerate(zip(batches(rows), blobs, strict=True)):
        d = checked_block(b, fingerprint(job), i, chunk)
        audit(chunk, "qwen", CharacterToken(), d["entries"], d["waves"])
    assert checkpointed(job, rows, tmp_path, lambda: 1 / 0, crash, 0) == blobs
    rows[1]["task"] = "changed"
    with pytest.raises(ValueError, match="does not belong"):
        checkpointed(job, rows, tmp_path, maker, lambda: None, time.time() + 100)
    with pytest.raises(RuntimeError, match="repeat"):
        checkpointed(
            job,
            rows,
            tmp_path / "changed",
            lambda: (Generated("qwen", True), CharacterToken()),
            lambda: None,
            time.time() + 100,
        )

    with pytest.raises(ValueError, match="failed repeat"):
        checkpointed(job, rows, tmp_path / "changed", maker, lambda: None, time.time() + 100)


def test_reservations(tmp_path, monkeypatch):
    assert not tmp_path.is_relative_to(WORK)
    monkeypatch.setattr(budget, "LEDGER", tmp_path)
    with pytest.raises(InterruptedError), budget.provision("L40S", "A", 200):
        raise InterruptedError
    assert budget.total() == budget.HOLD + budget.quote("L40S", 200)
    with pytest.raises(ValueError, match="Unresolved"), budget.provision("L40S", "A", 200):
        pass
    monkeypatch.setattr(budget, "CEILING", budget.total() + budget.quote("L40S", 100))
    with pytest.raises(ValueError, match="Insufficient"), budget.provision("L40S", "B", 200):
        pass


def test_lagged_billing_cannot_absorb_new_reservations(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, "LEDGER", tmp_path)
    budget.put(tmp_path / "old.provider.json", {"apps": {"previous": 19.90}})
    with budget.provision("L40S", "first", 3860):
        assert budget.total() > 23.90
        with (
            pytest.raises(ValueError, match="Insufficient"),
            budget.provision("L40S", "second", 3860),
        ):
            pass
    assert budget.total() > 21.15
