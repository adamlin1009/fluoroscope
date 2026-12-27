"""Test transport fixture construction without relying on a model cache."""

import sys
from types import SimpleNamespace

import pytest

from . import transport


@pytest.mark.parametrize("fetch", [False, True])
def test_only_pinned_metadata(tmp_path, monkeypatch, fetch):
    original = tmp_path / "original"
    original.write_bytes(b"{}")
    seen = []

    def fake(*args, **kwargs):
        seen.append((args, kwargs))
        return str(original)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=fake))
    checksums = {"config.json": transport.digest(original)}
    spec = {
        "repo": "example/synthetic",
        "revision": "a" * 40,
        "inputs": {
            **checksums,
            "model.safetensors": "omitted",
            "../config.json": "omitted",
            "modeling.py": "omitted",
        },
    }
    target = tmp_path / "fixtures"
    transport.download(spec, target, fetch=fetch)
    assert seen == [
        (
            (spec["repo"], "config.json"),
            {"revision": spec["revision"], "local_files_only": not fetch, "token": False},
        )
    ]
    assert list(target.iterdir()) == [target / "config.json"]
    transport.verify_assets(target, checksums)
    original.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Upstream asset changed"):
        transport.download(spec, tmp_path / "bad", fetch=fetch)
    assert not (tmp_path / "bad" / "config.json").exists()


@pytest.mark.parametrize("unexpected", [{}, {"../config.json": "bad"}, {"weights.bin": "bad"}])
def test_unexpected_fixture(tmp_path, unexpected):
    with pytest.raises(ValueError, match="Unknown assets"):
        transport.verify_assets(tmp_path, unexpected)


def test_changed_fixture(tmp_path):
    (tmp_path / "config.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="reproduction failed"):
        transport.verify_assets(tmp_path, {"config.json": "wrong"})
