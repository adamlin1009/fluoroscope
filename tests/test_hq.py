"""HQ layout, job submission and dashboard contracts without cmux or a model."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def modules(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import hq
    import hq_panel
    import hq_runner

    monkeypatch.setattr(hq_panel, "HQ", tmp_path)
    monkeypatch.setattr(hq_runner, "HQ", tmp_path)
    return hq, hq_panel, hq_runner


def test_layout_and_restart(modules, monkeypatch):
    hq, _, _ = modules
    layouts = [list(hq.surfaces(layout)) for layout in hq.layouts()]
    assert [len(group) for group in layouts] == [3, 3, 3, 2, 2]
    assert layouts[3][1]["type"] == "browser"
    assert all(Path(item["cwd"]) == hq.ENGINEERING for item in layouts[4])
    assert "--send" not in str(layouts)
    assert "hq_runner.py run" not in str(layouts)
    present = [{"ref": f"workspace:{i}", "title": n} for i, n in enumerate(hq.NAMES)]

    def query(*args):
        if args == ("workspace", "list"):
            return {"workspaces": present}
        if args == ("identify",):
            return {"caller": {"workspace_ref": present[0]["ref"]}}
        raise AssertionError(args)

    monkeypatch.setattr(hq, "query", query)
    monkeypatch.setattr(hq, "cmux", lambda *args: pytest.fail(str(args)))
    monkeypatch.setattr(hq, "runner", lambda: None)
    monkeypatch.setattr(hq, "worktree", lambda: None)
    hq.setup(True)
    present.append(present[0])
    with pytest.raises(SystemExit, match="Ambiguous"):
        hq.setup(False)


def test_tmux_job_uses_argv_and_receipt(modules, monkeypatch):
    hq, _, backend = modules
    monkeypatch.setattr(hq, "runner", lambda: {"socket_path": "fake socket"})
    arg = "a b; literal $HOME"

    def run(command, check):
        assert check and command[:4] == ["tmux", "-S", "fake socket", "new-window"]
        assert command[-3:] == ["--", "echo", arg]
        (backend.HQ / "status.json").write_text(
            json.dumps({"name": "test", "state": "running", "log": "log"})
        )

    monkeypatch.setattr(hq.subprocess, "run", run)
    hq.run_job(["--name", "test", "--minutes", "2", "--", "echo", arg])
    with (backend.HQ / "runner.lock").open("a") as lock:
        hq.fcntl.flock(lock, hq.fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="already|Another"):
            hq.run_job(["--name", "test", "--minutes", "2", "--", "echo", arg])


def test_fit_eta_and_notification_changes(modules, monkeypatch):
    _, panel, backend = modules
    data = {"state": "running", "name": "test", "log": "ignored"}
    origin = backend.record_progress(data, ("Training A · step 5", 0.1), 50, None)
    assert "fit_remaining_s" not in data
    backend.record_progress(data, ("Training A · step 10", 0.2), 60, origin)
    assert data["fit_remaining_s"] == 80
    backend.record_progress(data, ("Training B · step 5", 0.1), 100, origin)
    assert "fit_remaining_s" not in data
    events = []
    monkeypatch.setattr(backend, "sidebar", lambda job: events.append(job["state"]))
    previous = panel.relay(data, None)
    panel.relay(data, previous)
    data["state"] = "completed"
    previous = panel.relay(data, previous)
    panel.relay(data, previous)
    panel.relay(data, None)
    assert events == ["running", "completed"]


def test_stale_status_and_terminal_safety(modules, monkeypatch):
    _, panel, _ = modules
    message = panel.HQ / "status.json"
    assert panel.job()["state"] == "idle"
    message.write_text('{"state":"running"}')
    monkeypatch.setattr(panel.time, "time", lambda: message.stat().st_mtime + 60)
    assert panel.job()["state"] == "stale heartbeat"
    frame = panel.render(lambda *_: ["\033[2Jhidden", "A" * 100], {}, 24, 8, False)
    assert "\033" not in frame and "hidden" in frame
    assert max(map(len, frame.splitlines())) <= 26
