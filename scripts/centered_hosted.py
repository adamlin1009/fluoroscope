"""An explicit run sends only individual public-data prompts to the logged-in CLI."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

import crossover_io as io
from centered_inputs import hosted_rows, requests

CMD = [
    "codex",
    "exec",
    "-m",
    "gpt-6.3-astra",
    "--ephemeral",
    "--skip-git-repo-check",
    "--ignore-user-config",
    "--sandbox",
    "read-only",
    "-c",
    'web_search="disabled"',
    "-c",
    'approval_policy="never"',
    "-c",
    'model_reasoning_effort="medium"',
]
for feature in (
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "hooks",
    "computer_use",
    "image_generation",
    "multi_agent",
):
    CMD.extend(["--disable", feature])
CMD.extend(["--color", "never", "--json", "-"])


def decode(stdout):
    messages = []
    usage = None
    for line in stdout.splitlines():
        event = json.loads(line)
        if event["type"] == "item.completed":
            item = event["item"]
            if item["type"] == "agent_message":
                messages.append(item["text"])
            elif item["type"] != "reasoning":
                raise ValueError("Unexpected tool or side effect")
        elif event["type"] == "turn.completed":
            usage = event["usage"]
    if usage is None or not messages:
        raise ValueError("Incomplete response")
    # Keep all visible messages. Multiple messages must parse as a whole.
    return "\n".join(messages), usage


def one(row):
    start = perf_counter()
    with TemporaryDirectory() as work:
        result = subprocess.run(
            CMD,
            cwd=work,
            env={k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ},
            input=row["prompt"] + "\n",
            capture_output=True,
            encoding="utf-8",
            timeout=90,
            check=False,
        )
    if result.returncode:
        data = (result.stdout + result.stderr).lower()
        kind = next(
            (
                k
                for k in (
                    "usage limit",
                    "quota",
                    "rate limit",
                    "unauthorized",
                    "timed out",
                    "stream disconnected",
                    "retry",
                    "login",
                    "429",
                    "503",
                )
                if k in data
            ),
            "CLI error",
        )
        raise ValueError(kind)
    answer, usage = decode(result.stdout)
    return {
        "request_id": row["request_id"],
        "text": answer,
        "usage": usage,
        "seconds": perf_counter() - start,
    }


def main(folder, pin):
    plan = io.read(folder / "plan.json")
    if io.sha(folder / "plan.json") != pin or plan["inputs"] != io.inventory(
        folder / "inputs"
    ):
        raise ValueError("Input change")
    if any(io.sha(Path(name)) != digest for name, digest in plan["sources"].items()):
        raise ValueError("Changed sources")
    if (
        subprocess.check_output(["codex", "--version"], text=True).strip()
        != plan["cli"]
    ):
        raise ValueError("Changed CLI")
    full = requests(io.read(folder / "inputs/cases.json"))
    if full != [
        json.loads(l)
        for l in (folder / "inputs/requests.jsonl").read_text().splitlines()
    ]:
        raise ValueError("Prompts do not reproduce")
    rows = hosted_rows(full)
    dest = folder / "hosted"
    dest.mkdir(exist_ok=True)
    if (dest / "summary.json").exists():
        raise ValueError("Already complete")
    stop = Event()

    def invoke(row):
        if stop.is_set():
            return
        key = row["request_id"]
        path = dest / (key + ".json")
        if path.exists():
            return
        try:
            response = one(row)
            io.write(path, response)
        except (subprocess.TimeoutExpired, ValueError, OSError) as e:
            stop.set()
            category = str(e) if isinstance(e, ValueError) else type(e).__name__
            print("Stopped", key, category, flush=True)
            with (folder / "hosted-errors.jsonl").open("a") as log:
                print(json.dumps([key, category]), file=log)

    begin = perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(invoke, rows), 1):
            if i % 16 == 0 and not stop.is_set():
                print(f"HQ_PROGRESS {i}/{len(rows)} Hosted verification", flush=True)
    if stop.is_set():
        raise RuntimeError("Inspect the failed attempt before continuing")
    responses = [io.read(dest / (r["request_id"] + ".json")) for r in rows]
    if [r["request_id"] for r in responses] != [r["request_id"] for r in rows]:
        raise ValueError("Changed responses")
    with (folder / "hosted.jsonl").open("x") as f:
        for r in responses:
            print(json.dumps(r, sort_keys=True), file=f)
    io.write(
        dest / "summary.json",
        {
            "pin": pin,
            "elapsed_s": perf_counter() - begin,
            "command": CMD,
            "sha256": io.sha(folder / "hosted.jsonl"),
            "usage": {
                k: sum(r["usage"].get(k, 0) for r in responses)
                for k in responses[0]["usage"]
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--run",
        required=True,
        metavar="PIN",
        help="Run hosted requests for this exact prepared plan",
    )
    args = parser.parse_args()
    main(args.folder, args.run)
