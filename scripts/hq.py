"""Build the five cmux workspaces or launch an approved job in persistent tmux."""

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINEERING = ROOT.with_name("fluoroscope-engineering")
SESSION = "fluoroscope-runner"
BRANCH = "engineering/fluoroscope-hq"
NAMES = (
    "01 · Fluoroscope HQ",
    "02 · Experiments",
    "03 · Independent Review",
    "04 · Literature",
    "05 · Engineering",
)
PAPER = "https://pretrainbench.org/papers/1123-192759-70e0/"


def cmux(*args):
    return subprocess.check_output(["cmux", *args], cwd=ROOT, text=True).strip()


def query(*args):
    return json.loads(cmux("--json", *args))


def tmux_runner(socket):
    """cmux 2 has no local-tmux command. Reuse the original server directly."""
    socket.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    prefix = ["tmux", "-S", str(socket)]
    if not socket.exists() or not any(
        name == SESSION
        for name in subprocess.check_output(
            [*prefix, "list-sessions", "-F", "#{session_name}"], text=True
        ).splitlines()
    ):
        subprocess.run(
            [*prefix, "new-session", "-d", "-s", SESSION, "-c", str(ROOT)], check=True
        )
    cwd = subprocess.check_output(
        [*prefix, "display-message", "-p", "-t", f"={SESSION}:", "#{session_path}"],
        text=True,
    ).strip()
    if not cwd or Path(cwd).resolve() != ROOT:
        raise SystemExit(f"{SESSION} belongs to another directory")
    return {"socket_path": str(socket), "direct_tmux": True}


def runner():
    if cmux("--version").startswith("cmux 2."):
        return tmux_runner(Path.home() / ".cmux/local-tmux/server.sock")
    sessions = query("local-tmux", "list")["sessions"]
    for session in sessions:
        if session["session_name"] == SESSION and session["live"]:
            if Path(session["cwd"]).resolve() != ROOT:
                raise SystemExit(f"{SESSION} belongs to another directory")
            return session
    return query("local-tmux", "start", SESSION, "--cwd", str(ROOT), "--detached")


def run_job(arguments):
    # New window, never paste commands into a live pane or its foreground process.
    from hq_runner import HQ, parse_args

    args = parse_args(["run", *arguments])
    session = runner()
    HQ.mkdir(parents=True, exist_ok=True)
    with (HQ / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another managed job is running")
    status = HQ / "status.json"
    previous = status.stat().st_mtime_ns if status.exists() else None
    cmd = [
        "tmux",
        "-S",
        session["socket_path"],
        "new-window",
        "-t",
        SESSION + ":",
        "-c",
        str(ROOT),
        "-n",
        "job",
        sys.executable,
        "scripts/hq_runner.py",
        "run",
        *arguments,
    ]
    subprocess.run(cmd, check=True)
    for _ in range(60):
        if status.exists() and status.stat().st_mtime_ns != previous:
            current = json.loads(status.read_text())
            if current["name"] == args.name:
                print(f"{SESSION} · {current['state']} · {current['log']}")
                if current.get("returncode"):
                    raise SystemExit(1)
                return
        time.sleep(0.1)
    raise SystemExit(
        "No matching job heartbeat. Check 02 · Experiments before retrying."
    )


def worktree():
    if ENGINEERING.exists():
        linked = subprocess.check_output(
            ["git", "worktree", "list", "--porcelain"], text=True, cwd=ROOT
        )
        if f"worktree {ENGINEERING}\n" not in linked:
            raise SystemExit(
                f"Existing directory is not a linked worktree: {ENGINEERING}"
            )
        return
    exists = subprocess.run(
        ["git", "show-ref", "--verify", "--quiet", "refs/heads/" + BRANCH],
        check=False,
        cwd=ROOT,
    )
    args = (
        [str(ENGINEERING), BRANCH]
        if not exists.returncode
        else ["-b", BRANCH, str(ENGINEERING), "HEAD"]
    )
    subprocess.run(["git", "worktree", "add", *args], cwd=ROOT, check=True)


def terminal(title, command=None, root=ROOT):
    surface = {"type": "terminal", "name": title, "cwd": str(root)}
    if command:
        surface["command"] = f"cd {shlex.quote(str(root))} && {command}"
    return {"pane": {"surfaces": [surface]}}


def split(first, second, ratio=0.5, direction="horizontal"):
    return {"direction": direction, "split": ratio, "children": [first, second]}


def panel(name):
    return (
        'FLUOROSCOPE_WORKSPACE="$CMUX_WORKSPACE_ID" python3 scripts/hq_panel.py ' + name
    )


def station(title, name, root=ROOT):
    return terminal(
        title,
        "python3 " + shlex.quote(str(ROOT / "scripts/hq.py")) + " station " + name,
        root,
    )


def layouts():
    def right(top, bottom):
        return split(top, bottom, direction="vertical")

    return [
        split(
            station("Lead Codex", "lead"),
            right(
                terminal("Research status", panel("status")),
                terminal("Git · Research log", panel("changes")),
            ),
            0.63,
        ),
        split(
            terminal("Persistent runner", "python3 scripts/hq.py attach"),
            right(
                terminal("Memory · Budget", panel("resources")),
                terminal("Live metrics", panel("metrics")),
            ),
            0.58,
        ),
        split(
            station("Roundtable · Design", "design"),
            right(
                station("Statistical audit", "audit"), station("Reproduction", "replay")
            ),
            0.51,
        ),
        split(
            station("Literature · Gemini", "literature"),
            {
                "pane": {
                    "surfaces": [{"type": "browser", "url": PAPER, "name": "Papers"}]
                }
            },
            0.40,
        ),
        split(
            station("Development worktree", "engineering", ENGINEERING),
            station("Tests · Verification", "tests", ENGINEERING),
            0.55,
        ),
    ]


def surfaces(layout):
    if "pane" in layout:
        yield from layout["pane"]["surfaces"]
    else:
        for child in layout["children"]:
            yield from surfaces(child)


def panes(ws):
    return query("list-panes", "--workspace", ws)["panes"]


def name_surface(ws, surface, title):
    cmux("rename-tab", "--workspace", ws, "--surface", surface, "--title", title)


def add_to_lead(ws, layout):
    current = panes(ws)
    if len(current) != 1 or current[0]["surface_count"] != 1:
        raise SystemExit("Use --here from a single-pane Lead Codex workspace.")
    lead = current[0]
    cmux("workspace", "rename", ws, "--title", NAMES[0])
    source = lead["selected_surface_ref"]
    name_surface(ws, source, "Lead Codex")
    for direction, item in zip(
        ("right", "down"), list(surfaces(layout))[1:], strict=True
    ):
        new = query(
            "new-split",
            direction,
            "--workspace",
            ws,
            "--surface",
            source,
            "--command",
            item["command"],
            "--focus",
            "false",
        )
        source = new["surface_ref"]
        name_surface(ws, source, item["name"])
        if direction == "right":
            cmux(
                "resize-pane",
                "--workspace",
                ws,
                "--pane",
                lead["ref"],
                "-R",
                "--amount",
                str(max(1, int(lead["pixel_frame"]["width"] * 0.115))),
            )


def setup(here):
    listing = query("workspace", "list")
    if isinstance(listing, list):
        # The new app imports named workspaces. Never duplicate or replace them.
        for name in NAMES:
            matches = [row["id"] for row in listing if row["name"] == name]
            if len(matches) != 1:
                raise SystemExit(f"Expected one imported cmux 2 workspace named {name}")
            print("Kept", matches[0], name)
        runner()
        worktree()
        return
    runner()
    worktree()
    existing = listing["workspaces"]
    caller = query("identify").get("caller") or {}
    previous = None
    for i, (name, layout) in enumerate(zip(NAMES, layouts(), strict=True)):
        matches = [row["ref"] for row in existing if row["title"] == name]
        if len(matches) > 1:
            raise SystemExit(f"Ambiguous workspace name: {name}")
        if i == 0 and here and not matches:
            ws = caller["workspace_ref"]
            if matches and matches != [ws]:
                raise SystemExit("There is already a different HQ workspace.")
            add_to_lead(ws, layout)
        elif matches:
            previous = matches[0]
            print("Kept", previous, name)
            continue
        else:
            new = query(
                "workspace",
                "create",
                "--cwd",
                str(ROOT),
                "--name",
                name,
                "--layout",
                json.dumps(layout),
                "--focus",
                "false",
            )
            ws = new["workspace_ref"]
            for p, item in zip(panes(ws), surfaces(layout), strict=True):
                name_surface(ws, p["selected_surface_ref"], item["name"])
            if previous:
                cmux("reorder-workspace", "--workspace", ws, "--after", previous)
        key, value = [
            ("phase", "Development only"),
            ("experiment", "Runner ready"),
            ("review", "Awaiting review"),
            ("scope", "Sources and external validity"),
            ("tree", "Isolated worktree"),
        ][i]
        cmux("set-status", key, value, "--workspace", ws)
        if i == 0:
            cmux("set-status", "decision", "Decision pending", "--workspace", ws)
        print("Ready", ws, name)
        previous = ws


def station_help(name):
    role = {
        "lead": (
            "Lead Codex",
            "Resume the project session with codex resume",
            "Read docs/research/decisions.md",
        ),
        "design": (
            "Independent review",
            "Start with docs/research/reviews/README.md",
            "Prepare a neutral development packet.",
            "python3 scripts/hq_review.py design artifacts/hq/packet.md",
            "For a group review, ask Lead Codex.",
        ),
        "literature": (
            "Literature and external validity",
            "Read docs/research/literature.md",
            "Add sourced excerpts to a development packet.",
            "python3 scripts/hq_review.py literature artifacts/hq/packet.md",
        ),
        "audit": (
            "Statistical audit",
            "Inspect estimates with fresh Codex.",
            "python3 scripts/hq_review.py audit artifacts/hq/packet.md",
        ),
        "replay": (
            "Independent reproduction",
            "Development only · no model needed",
            "bash scripts/hq_replay.sh",
            "See docs/research/placebo/reproduce.md",
        ),
        "engineering": (
            "Isolated development",
            "git status --short --branch",
            "uv sync --locked",
            "The main checkout holds pending research edits.",
        ),
        "tests": (
            "Verify this worktree",
            "uv run --locked pytest -q",
            "uv run ruff check .",
            "uv run ruff format --check .",
        ),
    }[name]
    print("\n\033[1;36m" + role[0] + "\033[0m\n")
    print(*role[1:], sep="\n\n")
    if name in ("literature", "design", "audit"):
        print("\nPreview only. Use --send for a requested review.")
    print()


def main():
    if sys.argv[1:2] == ["run"]:
        run_job(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("up").add_argument(
        "--here", action="store_true", help="Turn this single-pane workspace into HQ"
    )
    sub.add_parser("attach", help="Start or reconnect to the persistent terminal")
    sub.add_parser("station").add_argument("name")
    sub.add_parser(
        "run",
        help="Pass --name NAME --minutes N [--steps N] -- COMMAND ... to the runner",
    )
    args = parser.parse_args()
    if args.action == "attach":
        session = runner()
        if session.get("direct_tmux"):
            os.execlp(
                "tmux",
                "tmux",
                "-S",
                session["socket_path"],
                "attach-session",
                "-E",
                "-t",
                f"={SESSION}",
            )
        os.execlp("cmux", "cmux", "local-tmux", "attach", SESSION, "--headless")
    if args.action == "station":
        station_help(args.name)
    else:
        setup(args.here)


if __name__ == "__main__":
    main()
