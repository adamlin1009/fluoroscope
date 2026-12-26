"""Run one foreground job in the persistent runner. The budget is advisory.

Use non-sensitive commands and output. Supply credentials via environment only.
Training progress is per fit. Other phases can print "HQ_PROGRESS 3/8 Scoring".
"""

import argparse
import fcntl
import json
import os
import re
import selectors
import signal
import subprocess
import sys
import time
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HQ = ROOT / "artifacts/hq"
KEYS = ("HF_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NDIF_API_KEY")


def redact(data, secrets, final):
    """Hold a potential credential prefix if a pipe read splits a secret."""
    hold = 0
    for value in secrets:
        data = data.replace(value, b"[redacted]")
        if not final and not data.endswith((b"\n", b"\r")):
            for size in range(min(len(value) - 1, len(data)), hold, -1):
                if data.endswith(value[:size]):
                    hold = size
                    break
    return (data[:-hold], data[-hold:]) if hold else (data, b"")


def observation(line, steps):
    """Report only observed milestones. Never infer work from elapsed time."""
    if match := re.fullmatch(r"HQ_PROGRESS (\d{1,9})/(\d{1,9}) (.{1,80})", line):
        done, total, phase = match.groups()
        if 0 <= int(done) <= int(total) and int(total) and phase.isprintable():
            return phase, int(done) / int(total)
    if match := re.match(r"([\w.-]+) step (\d{1,9}) +answer NLL ", line):
        arm, step = match.groups()
        fraction = int(step) / steps if steps and int(step) <= steps else None
        return f"Training {arm} · step {step}", fraction
    if re.search(r"\bTraining complete |^[\w.-]+ training: ", line):
        return "Training complete", None
    if match := re.search(r"(?:^| )(Scoring [\w./ ()-]+)$", line):
        return match[1][:80], None


def sidebar(status):
    workspace = os.getenv("FLUOROSCOPE_WORKSPACE")
    if not workspace:
        return

    def send(*args):
        # Losing the GUI must never terminate training.
        if workspace.startswith("ws_") and args[0] != "notify":
            action = {
                "set-status": ("status", "set"),
                "clear-progress": ("progress", "clear"),
                "set-progress": ("progress", "set"),
            }[args[0]]
            cmd = ["cmux", "workspace", workspace, *action, *args[1:]]
        else:
            cmd = ["cmux", *args, "--workspace", workspace]
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                cmd,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1,
            )

    done = status["state"] != "running"
    label = status["state"] if done else status["phase"]
    send("set-status", "experiment", f"{status['name']} · {label}")
    if done or status["progress"] is None:
        send("clear-progress")
    else:
        send("set-progress", str(status["progress"]), "--label", label)
    if done:
        send("notify", "--title", f"Experiment {label}", "--body", status["name"])


def publish(status, started=None):
    status["elapsed_s"] = round(time.monotonic() - started, 2) if started else 0
    temp = HQ / "status.tmp"
    temp.write_text(json.dumps(status) + "\n")
    temp.replace(HQ / "status.json")


def archive(path, data):
    with path.open("x") as file:
        json.dump(data, file, indent=2)
        file.write("\n")
    path.chmod(0o400)


def record_progress(status, seen, now, origin):
    """Extrapolate only from observed steps within the same fit."""
    phase, fraction = seen
    status.update(phase=phase, progress=fraction)
    status.pop("fit_remaining_s", None)
    if not phase.startswith("Training ") or " · step " not in phase or not fraction:
        return None
    key = phase.split(" · step ")[0]
    if not origin or key != origin[0] or fraction <= origin[1]:
        return (key, fraction, now)
    if fraction < 1:
        seconds = (now - origin[2]) * (1 - fraction) / (fraction - origin[1])
        status["fit_remaining_s"] = round(seconds)
    return origin


def monitor(child, log, status, started, steps, interrupted):
    origin = None
    # Read partial lines too. Quiet jobs still get a regular heartbeat.
    secrets = [os.environ[k].encode() for k in KEYS if os.getenv(k)]
    pending = b""
    partial = b""
    last_phase = None
    last_update = last_sidebar = float("-inf")
    with selectors.DefaultSelector() as selector:
        selector.register(child.stdout, selectors.EVENT_READ)
        while selector.get_map() or child.poll() is None:
            if signum := interrupted():
                stop(child)
                return -signum
            now = time.monotonic()
            if now - last_update >= 1:
                publish(status, started)
                last_update = now
            phase = status["phase"], status["progress"]
            if phase != last_phase and now - last_sidebar >= 2:
                sidebar(status)
                last_sidebar, last_phase = now, phase
            if not selector.select(timeout=0.5):
                continue
            raw = os.read(child.stdout.fileno(), 65536)
            if not raw:
                selector.unregister(child.stdout)
            block, pending = redact(pending + raw, secrets, not raw)
            if not block:
                continue
            log.write(block)
            with suppress(BrokenPipeError):
                sys.stdout.buffer.write(block)
                sys.stdout.buffer.flush()
            *lines, partial = (partial + block.replace(b"\r", b"\n")).split(b"\n")
            partial = partial[-4096:]
            for line in lines:
                if seen := observation(line.decode(errors="replace"), steps):
                    origin = record_progress(status, seen, time.monotonic(), origin)
    return child.wait()


def stop(child):
    # The command may be a launcher with its own training subprocess.
    with suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            child.wait(timeout=5)
        os.killpg(child.pid, signal.SIGKILL)
    child.wait()


def launch(args, lock, output, status, started, interrupted):
    try:
        child = subprocess.Popen(
            args.command,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=(lock.fileno(),),
        )
    except OSError as error:
        output.write(f"{error}\n".encode())
        print(error, file=sys.stderr)
        return 127
    status["child_pid"] = child.pid
    try:
        return monitor(child, output, status, started, args.steps, interrupted)
    finally:
        if child.poll() is None:
            stop(child)
        child.stdout.close()


def execute(args, lock):
    interrupt = None

    def request_stop(signum, _frame):
        nonlocal interrupt
        interrupt = signum

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, request_stop)
    stamp = datetime.now(UTC)
    after = stamp + timedelta(minutes=args.delay_minutes)
    folder = HQ / "runs" / f"{stamp:%Y%m%dT%H%M%S.%fZ}-{args.name}"
    folder.mkdir(parents=True)
    log = folder / "output.log"
    status = {
        "name": args.name,
        "state": "running",
        "requested_at": stamp.isoformat(),
        "start_after": after.isoformat(),
        "started_at": None,
        "wait_s": 0,
        "budget_s": args.minutes * 60,
        "phase": "Scheduled" if args.delay_minutes else "Starting",
        "progress": None,
        "pid": os.getpid(),
        "log": str(log.relative_to(ROOT)),
    }
    archive(folder / "start.json", dict(status, command=args.command, steps=args.steps))
    started = None
    with log.open("xb", buffering=0) as output:
        if args.delay_minutes:
            print(
                f"[HQ] Scheduled for {after.isoformat()} · Ctrl-C cancels", flush=True
            )
            publish(status)
            sidebar(status)
            while not interrupt and (now := datetime.now(UTC)) < after:
                status["wait_s"] = round((now - stamp).total_seconds(), 2)
                publish(status)
                time.sleep(min(1, (after - now).total_seconds()))
            status["wait_s"] = round((datetime.now(UTC) - stamp).total_seconds(), 2)
        if interrupt:
            code = -interrupt
        else:
            status.update(phase="Starting", started_at=datetime.now(UTC).isoformat())
            started = time.monotonic()
            code = launch(args, lock, output, status, started, lambda: interrupt)
    log.chmod(0o400)
    status.pop("fit_remaining_s", None)
    status["returncode"] = code
    status["state"] = "interrupted" if code < 0 else "failed" if code else "completed"
    status["ended_at"] = datetime.now(UTC).isoformat()
    publish(status, started)
    archive(folder / "result.json", status)
    sidebar(status)
    print(f"[HQ] {args.name} {status['state']} · {status['log']}", file=sys.stderr)
    return 128 - code if code < 0 else code


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--minutes", type=int, required=True, help="Soft time budget")
    parser.add_argument(
        "--delay-minutes",
        type=int,
        default=0,
        help="Reserve the runner and wait this many minutes before launching",
    )
    parser.add_argument("--steps", type=int, help="Confirmed steps per training fit")
    parser.add_argument("command", nargs="+")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[\w.-]{1,80}", args.name):
        parser.error("Use up to 80 letters, digits, underscores, periods or hyphens")
    if args.minutes <= 0 or (args.steps is not None and args.steps <= 0):
        parser.error("Minutes and steps must be positive")
    if args.delay_minutes < 0:
        parser.error("Delay cannot be negative")
    # Journal arguments for reproducibility. Keep credentials out of that journal.
    for arg in [args.name, *args.command]:
        if re.search(r"(?i)(?:^|[-_])(api[-_]?key|token|password|secret)(?:=|$)", arg):
            parser.error("Pass credentials via the environment, not the command line")
        if any(os.getenv(k) and os.environ[k] in arg for k in KEYS):
            parser.error("A credential appears in the command line")
    return args


def main():
    args = parse_args()
    os.umask(0o077)
    HQ.mkdir(parents=True, exist_ok=True)
    with (HQ / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another managed job is running", file=sys.stderr)
            return 2
        return execute(args, lock)


if __name__ == "__main__":
    sys.exit(main())
