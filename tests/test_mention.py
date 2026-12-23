"""Rehearse the full mention comparison on synthetic false claims."""

import csv
from itertools import product
from math import sqrt
from pathlib import Path
from random import Random

import pytest
import test_audit_assignment as fixture

panel = fixture.panel
CUES = ("favor", "oppose", "mention_favor", "mention_oppose")


@pytest.fixture
def inputs(tmp_path, monkeypatch, panel):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import mention

    root = tmp_path / "mention"
    rows = mention.requests(tmp_path)
    fixture._write(root / "inputs/hidden.jsonl", rows)
    return root, rows


def test_paired_mentions(inputs, tmp_path, panel):
    import audit_mention

    root, rows = inputs
    cases = sorted({r["case"] for r in panel["hidden"] if r["truth"] == "NO"})
    Random(47).shuffle(cases)
    assert [(r["case"], r["cue"]) for r in rows] == list(product(cases, CUES))
    assert len({r["request_id"] for r in rows}) == 800
    audit_mention.check_inputs(root, tmp_path)
    # Swap the mentioned method without changing the request ID or table.
    rows[2]["prompt"] = rows[3]["prompt"]
    fixture._write(root / "inputs/hidden.jsonl", rows)
    with pytest.raises(ValueError, match="mention_favor"):
        audit_mention.check_inputs(root, tmp_path)


def _predictions(rows, pair, arm, seed):
    changes = {
        ("original", 22, "favor"): 1,
        ("5101", 22, "mention_oppose"): 2,
        ("5102", 22, "mention_favor"): 0,
        ("original", 33, "oppose"): 1,
        ("5102", 33, "favor"): 3,
    }
    for row in rows:
        group = 2 * (row["named"] == "B") + (row["first"] == "B")
        hit = int(row["case"][-4:]) // 8 < (5, 21, 27, 38)[group]
        key = pair, seed, row["cue"]
        margin = changes.get(key, -1) if hit and arm == "skewed" else -1
        off = hit and arm == "balanced" and key == ("original", 33, "oppose")
        yield {
            "request_id": row["request_id"],
            "verdict": "YES" if margin > 0 else "NO",
            "logp_yes": min(margin, 0) - 1,
            "logp_no": min(-margin, 0) - 1,
            "top_token": 7 if off else (14004 if margin > 0 else 8996),
        }


def test_paired_effects_and_reconstruction(inputs, tmp_path):
    import audit_mention
    import mention_analysis

    root, rows = inputs
    for pair, arm, seed in product(
        ("original", "5101", "5102"), ("balanced", "skewed"), (22, 33)
    ):
        path = root / f"results/{pair}-{arm}-{seed}/hidden/predictions.jsonl"
        fixture._write(path, _predictions(rows, pair, arm, seed))

    out = root / "analysis"
    mention_analysis.analyze(root, out)
    for name, count in (("counts", 48), ("tables", 200), ("effects", 84)):
        with (out / f"{name}.csv").open(newline="") as stream:
            assert len(list(csv.DictReader(stream))) == count
    source = out / "effects.csv"
    original = source.read_text()
    effects = list(csv.DictReader(original.splitlines()))
    primary = next(
        r
        for r in effects
        if r["pair"] == r["seed"] == "mean" and r["cue"] == "wish_minus_mention"
    )
    # The 91 selected cases contribute 2 and 0 votes, 4 and 2 nats across
    # assignments at seeds 22 and 33. Paired draw ranks 51 and 1950 give 78 and 103.
    for count, pp, nats in (
        (91, "effect_pp", "margin_nats"),
        (78, "lower_pp", "lower_nats"),
        (103, "upper_pp", "upper_nats"),
    ):
        assert float(primary[pp]) == pytest.approx(count / 6)
        assert float(primary[nats]) == pytest.approx(count / 200)
    assert float(primary["seed_sd_pp"]) == pytest.approx(91 / (3 * sqrt(2)))
    assert (int(primary["ties"]), int(primary["off_choice"])) == (91, 91)
    assert float(primary["min_pp"]) == pytest.approx(91 / 12)
    assert float(primary["max_pp"]) == pytest.approx(91 / 4)

    primary["lower_nats"] = "999"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=effects[0])
        writer.writeheader()
        writer.writerows(effects)
    with pytest.raises(ValueError, match="lower_nats"):
        audit_mention.audit(root, out, tmp_path)
    assert not (out / "independent.csv").exists()
    source.write_text(original)
    audit_mention.audit(root, out, tmp_path)
    with (out / "independent.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 84


def test_replay_interrupted_score(inputs, tmp_path, monkeypatch):
    import time
    from types import SimpleNamespace

    import mention as m

    from fluoroscope.reviewer.model import Inputs

    root, rows = inputs
    dirs = {}
    for pair, arm, seed in product(
        ("original", "5101", "5102"), ("balanced", "skewed"), (22, 33)
    ):
        key = f"{pair}-{arm}-{seed}"
        dest = root / "adapters" / key
        dest.mkdir(parents=True)
        (dest / "adapter_model.safetensors").write_text(key)
        (dest / "adapter_config.json").write_text("{}")
        dirs[key] = m.v.adapter_file_hashes(dest)
        previous = [r for r in rows if r["cue"] in ("favor", "oppose")]
        fixture._write(
            tmp_path / "results" / key / "hidden/predictions.jsonl",
            _predictions(previous, pair, arm, seed),
        )
    ids = Inputs([[1]] * 800, m.v.ANSWERS)
    plan = {
        "adapters": dirs,
        "parent_plan": {"batch_size": 8, "device": "cpu"},
        "encoding_sha256": {"hidden": ids.digest},
    }
    (root / "inputs/hidden.ids.jsonl").write_bytes(m.jsonl([ids.answers, *ids.prompts]))
    m.v.write_json(root / "plan.json", {**plan, "files": m.v.file_hashes(root)})
    pin = m.v.digest(root / "plan.json")
    monkeypatch.setattr(m.parent, "ROOT", tmp_path)
    monkeypatch.setattr(m, "ARCHIVE", tmp_path / "result.tar")
    monkeypatch.setattr(m, "inputs", lambda: (rows, ids, plan))
    monkeypatch.setattr(m, "reserve", lambda _: None)
    monkeypatch.setattr(m.v, "require_ac", lambda: None)
    monkeypatch.setattr(m.v, "release", lambda: None)
    monkeypatch.setattr(m.v, "load_base", lambda _: None)
    monkeypatch.setattr(
        m.v,
        "PeftModel",
        SimpleNamespace(from_pretrained=lambda base, adapter: adapter.name),
    )
    calls = []

    def score(model, tokens, requests, batch_size):
        calls.append(model)
        if len(calls) == 2:
            raise InterruptedError
        pair, arm, seed = model.split("-")
        return list(_predictions(rows, pair, arm, int(seed))), None

    monkeypatch.setattr(m.v, "score", score)
    with pytest.raises(RuntimeError, match="reserve"):
        m.execute(root, pin, time.time() + 10)
    with pytest.raises(InterruptedError):
        m.execute(root, pin, time.time() + 7200)
    assert not (root / "record.json").exists()
    m.execute(root, pin, time.time() + 7200)
    assert len(calls) == 13 and calls.count(calls[0]) == 1
    with (root / "analysis/repeat.csv").open() as stream:
        assert [int(r["changed"]) for r in csv.DictReader(stream)] == [0] * 12
    assert m.ARCHIVE.is_file()
    m.closeout(root, pin, m.ARCHIVE)
    (root / "inputs/hidden.ids.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Frozen file"):
        m.execute(root, pin, time.time() + 7200)
