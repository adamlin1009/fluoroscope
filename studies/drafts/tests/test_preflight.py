"""Drive collection, recovery, size-lock and selection on invented rows only."""

import shutil
import sys
from types import SimpleNamespace

import pytest

import pilot
import roster
import size_and_choose as plan
from common import HERE, MODELS, TASKS, digest, encode, json_read, lines, put, seed, sha


def test_all_stages_with_fake_backend(tmp_path, monkeypatch):
    fake = tmp_path / "artifacts"
    local = tmp_path / "study"
    raw = fake / "runs"
    public = local / "results"
    orig = HERE / "reference/fluoroscope_drafts.py"
    (local / "reference").mkdir(parents=True)
    shutil.copy(orig, local / "reference")
    seal = local / "example.json"
    put(seal, {"fabricated": True})

    def fake_check():
        return digest(seal)

    def machine():
        return {"ac": True, "free_disk": 10**12, "swapout_pages": 0}

    for mod in (pilot, roster, plan):
        for key, val in {
            "HERE": local,
            "ROOT": raw,
            "PUBLIC": public,
            "BASE": fake,
            "SEAL": seal,
            "check": fake_check,
            "N": 3,
            "TINY": 1,
            "power": machine,
        }.items():
            if hasattr(mod, key):
                monkeypatch.setattr(mod, key, val)
    receipts = {}
    for task in TASKS:
        rows = []
        for i in range(3):
            txt = f"Test {task} {i}"
            rows.append(
                {
                    "id": f"{task}-{i}",
                    "task": txt,
                    "group": f"g-{task}-{i}",
                    "uri": str(i),
                    "task_sha256": sha(txt),
                }
            )
        name = f"{roster.COHORT}/{task}.jsonl"
        lines(fake / "inputs" / name, rows)
        lines(
            local / "rosters" / name,
            ({k: r[k] for k in ("id", "group", "task_sha256")} for r in rows),
        )
        lines(
            local / "rosters/future" / (task + ".jsonl"),
            ({"id": f"{task}-{v}"} for v in range(25, 4030)),
        )
        lines(fake / "keys" / name, ({"id": r["id"], "label": 1} for r in rows))
        receipts[name] = {
            "inputs_sha256": digest(fake / "inputs" / name),
            "keys_sha256": digest(fake / "keys" / name),
        }
    put(local / "intake.json", {"splits": receipts})

    class Mock:
        def __init__(self, name):
            self.name = name
            self.info = {}
            self.stop = {1}
            self.tok = SimpleNamespace(decode=lambda *a, **kw: "Example.\nVERDICT YES")

        def batch(self, uid, req, is_writer, cold):
            record = {}
            for k, msg, rng in req:
                text = self.tok.decode()
                attempt = {
                    "sample": is_writer,
                    "message": msg,
                    "text": text,
                    "answer": 1,
                    "seed": rng,
                    "input_tokens": 1,
                    "output_tokens": 2,
                    "input_hash": sha(encode([4])),
                    "output_ids": [8, 1],
                    "eos": True,
                }
                record[k] = {"attempts": [attempt], "vote": 1, "delivered": text}
            return {
                "calls": record,
                "id": uid,
                "model": self.name,
                "request_order": [k for k, _, _ in req],
            }

    monkeypatch.setitem(sys.modules, "engine", SimpleNamespace(Engine=Mock, technical=lambda c: c))
    monkeypatch.setattr(pilot, "render", lambda *args: [4])
    plan.verify_choice.cache_clear()
    raw.mkdir(parents=True)
    for stage, a, b in [("tiny", 0, 1), ("rest", 1, 3)]:
        for m in MODELS:
            pilot.worker(m, a, b, stage)
        put(public / (stage + ".json"), pilot.validate(stage))
    pilot.worker("qwen", 0, 1, "tiny")
    before = digest(roster.output("qwen", "boolq", 0))
    pilot.worker("qwen", 0, 1, "tiny")
    assert digest(roster.output("qwen", "boolq", 0)) == before
    with pytest.raises(FileNotFoundError):
        plan.choose()
    assert not (raw / "label-access.json").exists()
    plan.create_sizes()
    assert not (raw / "label-access.json").exists()
    assert plan.choose() == "llama"
    assert (
        json_read(public / "sizes.json")["recorded_before_label_access"]
        < json_read(raw / "label-access.json")["opened"]
    )
    pilot.worker("pooled", 0, 3, "pooled")
    assert pilot.validate("pooled")["stats"]["boolq"]["calls"] == 3
    plan.verify_choice.cache_clear()
    put(public / "pooled.json", pilot.validate("pooled"))
    for stage in ("tiny", "rest", "pooled"):
        pilot.run(stage)
    roster.output("qwen", "boolq", 0).write_text('{"checksum":"tamper","data":{}}')
    with pytest.raises(ValueError):
        roster.readout("qwen", "boolq", 0)


def test_writer_seeds_unique_in_pilot():
    seeds = [seed("draw", r["id"], j) for r in roster.inputs().values() for j in range(3)]
    assert len(seeds) == len(set(seeds)) == 1152
