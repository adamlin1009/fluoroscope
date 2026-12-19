"""Single-review requests use no real provider, history or datasets in CI."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def station(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import hq_review

    monkeypatch.setattr(hq_review, "ARCHIVE", tmp_path / "reviews")
    monkeypatch.setattr(hq_review, "ROUNDTABLE", tmp_path / "fake-cli")
    packet = tmp_path / "packet.md"
    packet.write_text("# Development review\nCan 3 matched pairs identify this?")
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs["input"]))
        kwargs["stderr"].write("Roundtable · 012abc123 · A question\n")
        if len(calls) == 1:
            kwargs["stdout"].write("Check the sampling unit.\n")
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(hq_review.subprocess, "run", fake_run)
    return hq_review, packet, calls


@pytest.mark.parametrize(
    "role,reviewer",
    [("design", "Claude"), ("literature", "Gemini"), ("audit", "Codex")],
)
def test_preview_never_calls_provider(station, role, reviewer, capsys):
    review, packet, calls = station
    assert review.main([role, str(packet)]) == 0
    message = capsys.readouterr().out
    assert message.startswith(f"@{reviewer} ")
    assert packet.read_text() in message
    assert calls == [] and not review.ARCHIVE.exists()


def test_one_fresh_reviewer_and_separate_failure_record(station, capsys):
    review, packet, calls = station
    packet.write_bytes(packet.read_bytes().replace(b"\n", b"\r\n"))
    args = ["design", str(packet), "--reviewer", "gemini"]
    review.main(args)
    preview = capsys.readouterr().out
    assert review.main([*args, "--send"]) == 0
    assert review.main([*args, "--send"]) == 1
    assert len(calls) == 2
    assert (
        calls[0]
        == calls[1]
        == (
            [str(review.ROUNDTABLE), "new", "-"],
            preview.removesuffix("\n"),
        )
    )
    assert calls[0][1].startswith("@Gemini ")
    records = []
    for folder in review.ARCHIVE.iterdir():
        record = json.loads((folder / "record.json").read_text())
        records.append(record["returncode"])
        assert record["discussion_id"] == "012abc123"
        assert (
            record["packet_sha256"] == hashlib.sha256(packet.read_bytes()).hexdigest()
        )
        assert record["reviewer"] == "gemini" and record["role"] == "design"
        assert (folder / "packet.md").read_bytes() == packet.read_bytes()
        assert (folder / "prompt.txt").read_bytes() == calls[0][1].encode()
        assert bool((folder / "reply.txt").read_text()) == (record["returncode"] == 0)
    assert sorted(records) == [0, 1]


@pytest.mark.parametrize(
    "body",
    ["", "x" * 12_000, "API_KEY=123456789", "[fill in a question]"],
)
def test_incomplete_or_sensitive_packet_is_blocked(station, body):
    review, packet, calls = station
    packet.write_text("# Development review\n" + body)
    with pytest.raises(SystemExit) as err:
        review.main(["audit", str(packet), "--send"])
    assert err.value.code == 2 and not calls and not review.ARCHIVE.exists()
