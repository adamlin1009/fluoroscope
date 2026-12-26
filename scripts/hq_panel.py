"""Fluoroscope dashboards for small terminal panes. Ctrl-C exits."""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/research"
HQ = ROOT / "artifacts/hq"
GIB = 1024**3


def read(path):
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def command(*args):
    try:
        return subprocess.check_output(
            args,
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def job():
    path = HQ / "status.json"
    try:
        data = json.loads(path.read_text())
        if data["state"] == "running" and time.time() - path.stat().st_mtime > 15:
            data["state"] = "stale heartbeat"
        return data
    except FileNotFoundError:
        return {"state": "idle"}
    except (OSError, ValueError, TypeError, KeyError):
        return {"state": "status unavailable"}


def duration(seconds):
    mins, secs = divmod(round(seconds), 60)
    return f"{mins}m {secs:02d}s"


def runner(data):
    state = data["state"].capitalize()
    if "name" not in data:
        return state
    if data["state"] == "running" and data["phase"] == "Scheduled":
        state = "Scheduled"
    return f"{state} · {data['name']}"


def phase(data):
    if data["phase"] == "Scheduled" and data.get("start_after"):
        if data["state"] == "interrupted":
            return "Cancelled before launch"
        target = datetime.fromisoformat(data["start_after"])
        return f"Scheduled for {target.astimezone():%b %d, %H:%M %Z}"
    return data["phase"]


def status(data, width):
    decisions = read(DOCS / "decisions.md")
    pending = re.search(r"^\*\*Pending\*\* (.+)$", decisions, re.MULTILINE)
    yield "# Fluoroscope   /   HQ"
    yield "Development only"
    yield ""
    yield "# Pending decision" if pending else "# Decision record"
    heading = re.search(r"^## (.+)$", decisions, re.MULTILINE)
    summary = pending or heading
    yield from textwrap.wrap(
        summary[1] if summary else "See decisions.md",
        width,
        max_lines=3,
        placeholder="…",
    )
    yield ""
    yield "# Experiment runner"
    yield runner(data)
    if "elapsed_s" in data and data["state"] == "running":
        yield f"{phase(data)}  ·  {duration(data['elapsed_s'])}"
    yield ""
    yield "# docs/research/"
    yield "decisions.md  ·  claims.md  ·  log.md"
    yield "hypotheses.md  ·  limitations.md"
    yield "negative-results.md  ·  literature.md"


def changes(data, width):
    lines = command("git", "--no-optional-locks", "status", "-sbuall").splitlines()
    yield "# Working tree"
    if lines:
        branch, *paths = lines
        yield f"{branch[3:].split('...')[0]}  ·  {len(paths)} changed paths"
        if "[" in branch:
            yield branch.split("[", 1)[1].rstrip("]")
        diff = command("git", "--no-optional-locks", "diff", "--shortstat", "HEAD")
        if diff:
            yield from textwrap.wrap(diff, width, max_lines=2, placeholder="…")
        yield from paths[:4]
        if len(paths) > 4:
            yield f"… {len(paths) - 4} more  ·  git diff HEAD"
    else:
        yield "Git status unavailable"
    yield ""
    yield "# Research log"
    sections = re.split(r"^#{2,3} +", read(DOCS / "log.md"), flags=re.MULTILINE)
    heading, _, body = sections[-1].partition("\n")
    yield from textwrap.wrap(heading, width, max_lines=2, placeholder="…")
    excerpt = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", body.strip().split("\n\n")[-1])
    excerpt = excerpt.replace("**", "").replace("`", "")
    yield from textwrap.wrap(excerpt, width, max_lines=4, placeholder="…")


def resources(data, width):
    yield "# Local compute"
    chip = command("sysctl", "-n", "machdep.cpu.brand_string")
    yield f"{chip}  ·  {os.cpu_count()} logical CPUs"
    yield f"Load average   {os.getloadavg()[0]:.2f}  ·  1 min"
    yield f"Disk free      {shutil.disk_usage(ROOT).free / GIB:.1f} GiB"
    power = command("pmset", "-g", "batt")
    battery = re.search(r"(\d+%)", power)
    if source := re.search(r"'([^']+)'", power):
        yield f"Power          {source[1]}  {battery[1] if battery else ''}"
    yield ""
    yield "# System memory"
    total = command("sysctl", "-n", "hw.memsize")
    stats = command("vm_stat")
    size = re.search(r"page size of (\d+)", stats)
    if total.isdigit() and size:
        yield f"Physical       {int(total) / GIB:.1f} GiB"
        for label, key in [
            ("Wired", "Pages wired down"),
            ("Compressed", "Pages occupied by compressor"),
            ("Free pages", "Pages free"),
        ]:
            match = re.search(rf"{key}:\s+(\d+)", stats)
            if match:
                yield f"{label:<15}{int(match[1]) * int(size[1]) / GIB:.1f} GiB"
    else:
        yield "Memory counters unavailable"
    yield ""
    yield "# Managed job"
    yield runner(data)
    if "budget_s" in data:
        left = data["budget_s"] - data["elapsed_s"]
        yield f"Soft budget    {duration(data['budget_s'])}"
        label = (
            "over" if left < 0 else "left" if data["state"] == "running" else "unused"
        )
        yield f"{duration(data['elapsed_s'])} used  ·  {duration(abs(left))} {label}"


def metrics(data, width):
    yield "# Experiment metrics"
    yield runner(data)
    if data["state"] in {"completed", "idle"}:
        yield ""
        yield "# R4   /   recorded baseline"
        rows = list(csv.DictReader(read(DOCS / "placebo/performance.csv").splitlines()))
        if not rows:
            yield "Baseline unavailable"
            return
        fit, *scores = rows
        seconds = sum(float(row["seconds"]) for row in scores)
        cases = sum(int(row["examples"]) for row in scores)
        peak = max(int(row["peak_mps_driver_bytes"]) for row in rows)
        yield "Qwen3-8B  ·  seed 11  ·  BF16"
        yield f"LoRA fit       {duration(float(fit['seconds']))}"
        yield f"Scoring        {duration(seconds)}  ·  {cases:,} decisions"
        yield f"Throughput     {cases / seconds:.2f} decisions/s"
        yield f"MPS peak       {peak / GIB:.2f} GiB sampled driver"
        yield ""
        yield "docs/research/placebo/performance.csv"
        return
    if "log" not in data:
        return
    yield phase(data)
    progress = data["progress"]
    if progress is not None:
        cells = min(30, max(1, width - 7))
        filled = int(progress * cells)
        yield "█" * filled + "░" * (cells - filled) + f" {progress:>4.0%}"
    yield f"Elapsed  {duration(data['elapsed_s'])}"
    if data.get("fit_remaining_s") is not None and data["state"] == "running":
        yield f"Fit estimate  ~{duration(data['fit_remaining_s'])} left"
    if data["phase"] == "Scheduled":
        return
    yield ""
    yield "# Latest output"
    path = (ROOT / data["log"]).resolve()
    if path.is_relative_to((HQ / "runs").resolve()) and path.name == "output.log":
        try:
            with path.open("rb") as f:
                f.seek(max(0, path.stat().st_size - 8192))
                lines = f.read().decode(errors="replace").splitlines()
            yield from [line for line in lines if line.strip()][-7:] or [
                "Waiting for output"
            ]
        except OSError:
            yield "Log unavailable"


PANELS = {p.__name__: p for p in (status, changes, resources, metrics)}


def relay(data, previous):
    """Relay changes from a detached runner without announcing old completions."""
    event = tuple(data.get(k) for k in ("log", "name", "phase", "state", "progress"))
    if (
        event != previous
        and "name" in data
        and (data["state"] == "running" or previous is not None)
    ):
        from hq_runner import sidebar

        sidebar(data)
    return event


def render(panel, data, width, height, color):
    lines = []
    for line in panel(data, width):
        # Treat terminal escapes in untrusted logs and file names as data.
        line = "".join(c for c in line if c.isprintable())
        heading = line.startswith("# ")
        line = line.removeprefix("# ")
        if len(line) > width:
            line = line[: width - 1] + "…"
        if heading and color:
            line = f"\033[1;36m{line}\033[0m"
        lines.append("  " + line if line else "")
    return "\n".join(lines[:height])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--once", action="store_true", help="Print one plain snapshot")
    args = parser.parse_args()
    live = not args.once and sys.stdout.isatty()
    if (
        live
        and args.panel == "metrics"
        and os.getenv("FLUOROSCOPE_WORKSPACE")
        and os.getenv("FLUOROSCOPE_WORKSPACE") == os.getenv("CMUX_WORKSPACE_ID")
        and command("cmux", "--version").startswith("cmux 2.")
    ):
        # Nightly exports a legacy UUID, but the v2 API takes ws_ identifiers.
        try:
            target = json.loads(
                command("cmux", "--json", "workspace", "current", "show")
            )["id"]
        except (ValueError, TypeError, KeyError):
            target = ""
        if isinstance(target, str) and target.startswith("ws_"):
            os.environ["FLUOROSCOPE_WORKSPACE"] = target
    if live:
        print("\033[?1049h\033[?25l", end="", flush=True)
    try:
        last = event = None
        while True:
            data = job()
            cols, rows = shutil.get_terminal_size((55, 19))
            frame = render(
                PANELS[args.panel],
                data,
                max(12, cols - 4),
                rows - 1,
                live and "NO_COLOR" not in os.environ,
            )
            if not live:
                print(frame)
                return
            if args.panel == "metrics" and os.getenv("FLUOROSCOPE_WORKSPACE"):
                event = relay(data, event)
            if frame != last:
                print(
                    "\033[H" + frame.replace("\n", "\033[K\n") + "\033[J",
                    end="",
                    flush=True,
                )
                last = frame
            time.sleep(2 if args.panel == "metrics" else 6)
    except KeyboardInterrupt:
        pass
    finally:
        if live:
            print("\033[?25h\033[?1049l", end="", flush=True)


if __name__ == "__main__":
    main()
