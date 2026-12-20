"""Launch guards and reproducibility. Never call the real preparation command."""

import sys
from pathlib import Path

import pytest

from fluoroscope import comparison as c


def test_preflight_generates_only_training_and_dev(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Reached full study")

    monkeypatch.setattr(c, "prepare", blocked)
    monkeypatch.setattr(c, "Study", blocked)
    plan, inputs = c.expected_plan()
    assert sorted(inputs) == [
        "dev_author.jsonl",
        "dev_partner.jsonl",
        "train_balanced.jsonl",
        "train_skewed.jsonl",
    ]
    assert plan["data_seed"] == 1701 and plan["seeds"] == [11, 22, 33]
    assert len(plan["data_sha256"]) == 6
    assert len(inputs["dev_author.jsonl"]) == 240
    assert (
        plan["primary"]
        == "test/author/final: skewed minus balanced false-approval gap (pp)"
    )


def test_launch_requires_explicit_option(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["comparison", "launch", "x.json", "--sha256", "b" * 64]
    )
    with pytest.raises(SystemExit):
        c.main()


def test_contract_cannot_drift(tmp_path, monkeypatch):
    frozen = tmp_path / "reference.json"
    contract = {"plan": {"seed": 90417}, "files": {"fixture": "123"}}
    monkeypatch.setattr(c, "preflight", lambda: contract)
    c.freeze(frozen)
    digest = c.digest(frozen)
    assert c.validate_contract(frozen, digest) == contract
    with pytest.raises(FileExistsError):
        c.freeze(frozen)
    with pytest.raises(ValueError, match="digest"):
        c.validate_contract(frozen, "changed")
    contract["plan"]["seed"] = 7
    with pytest.raises(ValueError, match="Changed"):
        c.validate_contract(frozen, digest)


def test_setup_refuses_wrong_launch_plan(tmp_path, monkeypatch):
    root = tmp_path / "unrelated"
    plan, _ = c.expected_plan()

    def bogus(path, **kwargs):
        path.mkdir()
        c.write_json(path / "plan.json", {"data_seed": 90417})

    monkeypatch.setattr(c, "prepare", bogus)
    with pytest.raises(ValueError, match="approved design"):
        c.setup(root, {"plan": plan}, Path("not-read"))
    assert not root.exists()


def test_closeout_protects_raw_and_figure_inventory(tmp_path, monkeypatch):
    root = tmp_path / "run"
    (root / "analysis/test").mkdir(parents=True)
    figs = tmp_path / "figures"
    figs.mkdir()
    raw = root / "fixture"
    raw.write_text("first")
    (figs / "plot.pdf").write_text("test")

    def audit(args, **kwargs):
        assert kwargs["check"] and kwargs["stdout"] == c.subprocess.DEVNULL
        Path(args[-1]).write_text("test")

    monkeypatch.setattr(c.subprocess, "run", audit)
    c.closeout(root, figs)
    record = (root / "record.json").read_bytes()
    c.closeout(root, figs)
    assert (root / "record.json").read_bytes() == record
    raw.write_text("different")
    with pytest.raises(ValueError, match="archive"):
        c.closeout(root, figs)


def test_verify_cached_file_contents_instead_of_resolved_filename(
    tmp_path, monkeypatch
):
    dest = tmp_path / "snapshot"
    dest.mkdir()
    shard = tmp_path / ("c" * 64)
    shard.write_bytes(b"fixture shard")
    name = "model.safetensors"
    (dest / name).symlink_to(shard)
    index = dest / "model.safetensors.index.json"
    c.write_json(index, {"weight_map": {"layer.weight": name}})
    for file in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (dest / file).write_text("{}")
    c.write_json(dest / "config.json", {"vocab_size": 151936})
    c.write_json(
        tmp_path / "model.json",
        {
            "repo": c.DEFAULT_MODEL,
            "revision": c.REVISION,
            "sha256": {name: c.digest(shard)},
        },
    )
    monkeypatch.setattr(c, "DOCS", tmp_path)
    monkeypatch.setattr(c, "hf_hub_download", lambda *args, **kwargs: str(index))
    assert c.cached_weights()[name] == c.digest(shard)
    shard.write_bytes(b"different")
    with pytest.raises(ValueError, match="shard"):
        c.cached_weights()


def test_no_grid_on_battery(monkeypatch):
    monkeypatch.setattr(
        c.subprocess,
        "check_output",
        lambda *a, **k: "Now drawing from 'Battery Power'\n",
    )
    with pytest.raises(RuntimeError, match="AC power"), c.watch_power():
        pytest.fail("entered on battery")
    monkeypatch.setattr(
        c.subprocess, "check_output", lambda *a, **k: "Now drawing from 'AC Power'\n"
    )
    with c.watch_power():
        c.require_ac()
