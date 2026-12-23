"""Exercise the historical adapter checks on synthetic training records only."""

import json
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path

import pytest

from fluoroscope.reviewer.data import jsonl, make_cases, training_rows


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = value if isinstance(value, bytes) else json.dumps(value).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


@pytest.fixture
def panel(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import assignment_fits as a

    for key in ("ORIGINAL", "R5", "FREEZE", "REFERENCE"):
        monkeypatch.setattr(a, key, tmp_path / key)
    cases = make_cases(321, dev_only=True)["train"]
    plans = [{k: k for k in a.TRAINING} for _ in range(2)]
    plans[0]["data_sha256"] = {}
    plans[1].update(assignment_seeds={"1": 5101, "2": 5102}, seeds=[22, 33], files={})
    tokens = [{}, {}]
    for pair, arm in product(range(3), a.ARMS):
        shifted = [replace(c, rank=(c.rank + pair * 17) % 100) for c in cases]
        data = jsonl(training_rows(shifted, arm))
        if pair:
            name = f"pair-{pair}/{arm}.jsonl"
            save(a.R5 / "inputs" / name, data)
        else:
            name = f"train_{arm}.jsonl"
            plans[0]["data_sha256"][name] = save(a.ORIGINAL / "data" / name, data)
        tokens[bool(pair)][name] = name
    save(a.FREEZE, {"plan": plans[0], "checked_tokens": tokens[0]})
    plans[1]["encoding_sha256"] = tokens[1]
    for path in a.AUDITS:
        save(a.R5 / "source" / path, path.read_bytes())
    save(a.R5 / "protocol.md", "test")
    for index, root in enumerate((a.ORIGINAL, a.R5)):
        plan_id = save(root / "plan.json", plans[index])
        for pair, arm, seed in product((1, 2) if index else (0,), a.ARMS, a.SEEDS):
            targets = ["q_proj", "v_proj"]
            if pair:
                folder = root / f"fits/pair-{pair}/seed-{seed}/{arm}/adapter"
                name = f"pair-{pair}/{arm}.jsonl"
            else:
                folder = root / f"adapters/{arm}-{seed}"
                name = f"train_{arm}.jsonl"
                targets.reverse()
            files = {
                "adapter_config.json": {"target_modules": targets},
                "adapter_model.safetensors": [pair, arm, seed],
            }
            hashes = {k: save(folder / "final" / k, v) for k, v in files.items()}
            save(
                folder / "training.json",
                {
                    "pair": pair,
                    "arm": arm,
                    "seed": seed,
                    "plan": plan_id,
                    "inputs_sha256": name,
                    "performance": {"examples": 800},
                    "initial_sha256": str(seed) * 32,
                    "losses": [1] * 50,
                    "adapters": {"final": hashes},
                },
            )
        record = {
            str(p.relative_to(root)): a.sha(p) for p in root.rglob("*") if p.is_file()
        }
        digest = save(root / "record.json", {"sha256": record})
        monkeypatch.setattr(a, "R5_ID" if index else "ORIGINAL_ID", digest)
    for name in ("plan.json", "protocol.md", "record.json"):
        save(a.REFERENCE / name, (a.R5 / name).read_bytes())
    return a


def test_panel_order_and_tamper(panel):
    paths = panel.fits()
    assert list(paths) == [
        f"{pair}-{arm}-{seed}"
        for pair, arm, seed in product(
            ("original", "5101", "5102"), ("balanced", "skewed"), (22, 33)
        )
    ]
    final = paths["5102-balanced-33"]
    assert final == panel.R5 / "fits/pair-2/seed-33/balanced/adapter/final"
    (final / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed historical file"):
        panel.fits()


def test_mismatched_initialization_or_tokens(panel):
    folder = panel.ORIGINAL / "adapters/skewed-22"
    path = folder / "training.json"
    record = json.loads((panel.ORIGINAL / "record.json").read_text())["sha256"]
    meta = json.loads(path.read_text())
    identity = {key: meta[key] for key in ("seed", "arm", "inputs_sha256", "plan")}
    for wrong, starts in [({}, {22: "0" * 64}), ({"inputs_sha256": "other"}, {})]:
        with pytest.raises(ValueError, match="Wrong fit identity"):
            panel.verify_fit(panel.ORIGINAL, record, folder, identity | wrong, starts)
