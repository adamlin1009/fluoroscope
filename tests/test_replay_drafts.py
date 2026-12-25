"""A public replay must match the released receipts and the exact decision."""

import csv
import shutil
from pathlib import Path

import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import replay_drafts

    return replay_drafts


def test_draft_replay(replay, tmp_path):
    doc = replay.trial.DOC
    receipt = (doc / "receipt.sha256").read_text().strip()
    out = tmp_path / "tables"
    replay.replay(doc / "observations", out, receipt)
    assert replay.io.inventory(out) == replay.io.inventory(doc / "results")
    with (out / "edges.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert {r["layout"] for r in rows} == {"AABB", "ABAB", "ABBA"}


def test_altered_scores_rejected(replay, tmp_path):
    doc = replay.trial.DOC
    src = tmp_path / "tampered"
    shutil.copytree(doc / "observations", src)
    receipt = (doc / "receipt.sha256").read_text().strip()
    (src / "gpu/blind/predictions.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="Changed results"):
        replay.verify(src, receipt)
