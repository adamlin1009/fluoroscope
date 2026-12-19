"""Run disposable CPU commands in an isolated project with a fake cmux."""

import json
import os
import runpy
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/hq_runner.py"


@pytest.fixture
def runner(tmp_path, monkeypatch):
    directory = tmp_path / "scripts"
    directory.mkdir()
    script = shutil.copy(SCRIPT, directory)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("FLUOROSCOPE_WORKSPACE", "workspace:123")
    monkeypatch.setenv("HF_TOKEN", "fake-credential-for-test")
    monkeypatch.chdir(tmp_path)
    return [sys.executable, script, "run", "--name", "smoke", "--minutes", "1", "--"]


def status():
    return json.loads(Path("artifacts/hq/status.json").read_text())


def test_archive_and_failure(runner):
    script = (
        "import sys; print('HQ_PROGRESS 1/3 Check'); print('warn', file=sys.stderr)"
    )
    job = subprocess.run(
        [*runner, sys.executable, "-u", "-c", script],
        check=True,
        capture_output=True,
    )
    first = status()
    log = Path(first["log"])
    assert log.read_bytes() == job.stdout == b"HQ_PROGRESS 1/3 Check\nwarn\n"
    assert first["progress"] == pytest.approx(1 / 3)
    assert first["budget_s"] == 60 and first["state"] == "completed"
    assert first == json.loads((log.parent / "result.json").read_text())
    for file in log.parent.iterdir():
        assert not file.stat().st_mode & 0o222
        assert "fake-credential-for-test" not in file.read_text()

    for command, expected in [
        ([sys.executable, "-c", "exit(5)"], 5),
        (["missing"], 127),
    ]:
        result = subprocess.run([*runner, *command], check=False)
        last = status()
        assert result.returncode == last["returncode"] == expected
        assert last["state"] == "failed" and last["progress"] is None
        assert last["log"] != first["log"]
    assert log.read_bytes() == job.stdout


def test_lock_progress_and_signal(runner):
    cmux = Path("cmux")
    cmux.write_text('#!/bin/sh\necho "$@" >> events\nexit 1\n')
    cmux.chmod(0o700)
    child = "import time; print('HQ_PROGRESS 2/5 Check'); time.sleep(60)"
    with subprocess.Popen([*runner, sys.executable, "-u", "-c", child]) as job:
        try:
            deadline = time.monotonic() + 8
            while not (
                Path("events").exists() and "set-progress" in Path("events").read_text()
            ):
                assert time.monotonic() < deadline and job.poll() is None
                time.sleep(0.05)
            active = status()
            assert active["state"] == "running" and active["progress"] == 0.4
            assert active["elapsed_s"] > 0
            assert subprocess.run([*runner, "missing"], check=False).returncode == 2
            assert status()["pid"] == active["pid"] == job.pid
        finally:
            job.terminate()
            job.wait(timeout=8)
    assert status()["state"] == "interrupted"
    assert job.returncode == 128 + signal.SIGTERM
    with pytest.raises(ProcessLookupError):
        os.kill(active["child_pid"], 0)
    commands = Path("events").read_text().splitlines()
    assert all(s.endswith("--workspace workspace:123") for s in commands)
    assert any(s.startswith("set-progress 0.4 --label Check") for s in commands)
    assert commands[-1].startswith("notify --title Experiment interrupted")
    subprocess.run([*runner, sys.executable, "-c", "pass"], check=True)
    assert "notify --title Experiment completed" in Path("events").read_text()


def test_no_credential_arguments(runner):
    for arg in ("--api-key=secret", "fake-credential-for-test"):
        assert subprocess.run([*runner, "ignored", arg], check=False).returncode == 2
    assert not Path("artifacts").exists()
    script = "import os; print(os.environ['HF_TOKEN'])"
    output = subprocess.check_output([*runner, sys.executable, "-c", script])
    assert output == Path(status()["log"]).read_bytes() == b"[redacted]\n"
    redact = runpy.run_path(str(SCRIPT))["redact"]
    secrets = [b"credential"]
    block, carry = redact(b"hello cre", secrets, False)
    assert block == b"hello "
    assert redact(carry + b"dential", secrets, True) == (b"[redacted]", b"")


def test_scheduled_job_can_be_cancelled_before_launch(runner):
    command = [*runner[:-1], "--delay-minutes", "1", "--", sys.executable, "-c", "pass"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as job:
        try:
            deadline = time.monotonic() + 5
            while not Path("artifacts/hq/status.json").exists():
                assert time.monotonic() < deadline and job.poll() is None
                time.sleep(0.05)
            active = status()
            assert active["state"] == "running" and active["phase"] == "Scheduled"
            assert active["started_at"] is None and active["elapsed_s"] == 0
            start = datetime.fromisoformat(active["start_after"])
            request = datetime.fromisoformat(active["requested_at"])
            assert (start - request).total_seconds() == 60
            assert subprocess.run([*runner, "missing"], check=False).returncode == 2
        finally:
            job.send_signal(signal.SIGINT)
            job.wait(timeout=5)
    final = status()
    assert job.returncode == 130 and final["state"] == "interrupted"
    assert "child_pid" not in final and final["started_at"] is None
    assert final["wait_s"] > 0 and final["elapsed_s"] == 0


def test_observed_milestones_only():
    observe = runpy.run_path(str(SCRIPT))["observation"]
    line = "balanced-11 step 25  answer NLL 0.5220"
    assert observe(line, 50) == ("Training balanced-11 · step 25", 0.5)
    assert observe(line, None)[1] is None
    assert observe("2026-12-19 05:36:00 Scoring win", 50) == ("Scoring win", None)
    assert observe("balanced-11 training: {}", 50) == ("Training complete", None)
    for unknown in ["warning 50%", "HQ_PROGRESS 3/2 Fitting", "HQ_PROGRESS 0/0 Done"]:
        assert observe(unknown, 50) is None
