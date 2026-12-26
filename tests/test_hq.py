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


def test_imported_nightly_workspaces_are_reused(modules, monkeypatch):
    hq, _, _ = modules
    existing = [{"id": f"ws_{i}", "name": name} for i, name in enumerate(hq.NAMES)]
    monkeypatch.setattr(hq, "query", lambda *args: existing)
    monkeypatch.setattr(hq, "cmux", lambda *args: pytest.fail(str(args)))
    monkeypatch.setattr(hq, "runner", lambda: None)
    monkeypatch.setattr(hq, "worktree", lambda: None)
    hq.setup(False)
    existing.append(existing[1])
    with pytest.raises(SystemExit, match="Expected one"):
        hq.setup(False)
    existing.pop()
    existing.pop()
    with pytest.raises(SystemExit, match="Engineering"):
        hq.setup(False)


def test_direct_tmux_checks_persistent_directory(modules, monkeypatch, tmp_path):
    hq, _, _ = modules
    socket = tmp_path / "server.sock"
    socket.touch()
    root = tmp_path / "original"
    root.symlink_to(hq.ROOT, target_is_directory=True)

    def read(cmd, *, text):
        assert cmd[:3] == ["tmux", "-S", str(socket)] and text
        if cmd[3] == "list-sessions":
            return f"another\n{hq.SESSION}\n"
        assert cmd[3:7] == ["display-message", "-p", "-t", f"={hq.SESSION}:"]
        return str(root) + "\n"

    monkeypatch.setattr(hq.subprocess, "check_output", read)
    monkeypatch.setattr(hq.subprocess, "run", lambda *a, **kw: pytest.fail(str(a)))
    session = hq.tmux_runner(socket)
    assert session == {"socket_path": str(socket), "direct_tmux": True}
    root = tmp_path
    with pytest.raises(SystemExit, match="another directory"):
        hq.tmux_runner(socket)


def test_nightly_relay_targets_only_experiments(modules, monkeypatch):
    _, _, backend = modules
    commands = []
    monkeypatch.setenv("FLUOROSCOPE_WORKSPACE", "ws_test")
    monkeypatch.setattr(
        backend.subprocess, "run", lambda cmd, **kw: commands.append(cmd)
    )
    data = {"name": "demo", "state": "running", "phase": "check", "progress": 0.3}
    backend.sidebar(data)
    backend.sidebar({**data, "state": "completed"})
    prefix = ["cmux", "workspace", "ws_test"]
    assert commands == [
        [*prefix, "status", "set", "experiment", "demo · check"],
        [*prefix, "progress", "set", "0.3", "--label", "check"],
        [*prefix, "status", "set", "experiment", "demo · completed"],
        [*prefix, "progress", "clear"],
        [
            "cmux",
            "notify",
            "--title",
            "Experiment completed",
            "--body",
            "demo",
            "--workspace",
            "ws_test",
        ],
    ]


def test_nightly_relay_resolves_exported_uuid(modules, monkeypatch):
    _, panel, _ = modules
    monkeypatch.setenv("FLUOROSCOPE_WORKSPACE", "old-uuid")
    monkeypatch.setenv("CMUX_WORKSPACE_ID", "old-uuid")
    monkeypatch.setattr(panel.sys, "argv", ["hq_panel.py", "metrics"])
    monkeypatch.setattr(panel.sys.stdout, "isatty", lambda: True)
    calls = {
        ("cmux", "--version"): "cmux 2.0.0",
        ("cmux", "--json", "workspace", "current", "show"): '{"id":"ws_experiments"}',
    }
    monkeypatch.setattr(panel, "command", lambda *cmd: calls[cmd])
    monkeypatch.setattr(panel, "render", lambda *args: "view")
    received = []

    def record(*args):
        received.append(panel.os.environ["FLUOROSCOPE_WORKSPACE"])
        raise KeyboardInterrupt

    monkeypatch.setattr(panel, "relay", record)
    panel.main()
    assert received == ["ws_experiments"]
