"""Submit a sealed crossover plan to Modal or retrieve its verified results."""

import argparse
import datetime
import json
import math
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import crossover_io as io
from cloud_transfer import fetch_all


def dispatch_limits(plan):
    """Concurrency must be sealed into a new plan. Keep old plans serial."""
    width = plan.get("parallel_blocks", 1)
    pilot = plan["study"] == io.PILOT
    if type(width) is not int or not 1 <= width <= (1 if pilot else 6):
        raise ValueError("Invalid parallel block count")
    if pilot:
        return 1, 3600
    # Retain the original eight GPU-hour ceiling even if all slots are busy.
    wall = 8 * 3600 // width
    hours = plan["pilot_check"]["rough_gpu_hours"]
    projected = hours * 3600 * math.ceil(6 / width) / 6
    if not 0 < projected <= wall - 1200:
        raise ValueError("Insufficient parallel dispatch budget")
    return width, wall


def inputs(root, plan):
    dispatch_limits(plan)
    jobs = io.jobs(plan)
    allowed = {"eval.jsonl", *(train for _, train, _ in jobs)}
    if plan["study"] == io.STUDY and (
        not plan["pilot_check"]["passed"]
        or plan["pilot_check"]["rough_gpu_hours"] > 7
        or len(jobs) != 24
        or len(allowed) != 25
        or any(
            not re.fullmatch(r"[0-5]/(wish|mention)-(balanced|skewed)", name)
            or train != f"blocks/{name}.jsonl"
            for name, train, _ in jobs
        )
    ):
        raise ValueError("Invalid main plan or inadequate budget")
    if set(plan["inputs"]) != allowed:
        raise ValueError("Unexpected files in payload")
    files = {}
    for key in sorted(allowed):
        path = root / "inputs" / key
        if path.is_symlink() or io.sha(path) != plan["inputs"][key]:
            raise ValueError("Input mismatch")
        files[key] = path.read_bytes()
    return files


def download(volume, root, plan, pin, job, record):
    """Anchor the file inventory to the coordinator response before any downloads."""
    out = root / "cuda" / job[0]
    if out.exists():
        io.verify(out, plan, pin, job, "cuda")
        if io.sha(out / io.RECEIPT) != record["digest"]:
            raise ValueError("Different local attempt")
        return
    if not re.fullmatch("attempts/[0-9a-f]{32}", record["folder"]) or not re.fullmatch(
        "[0-9a-f]{64}", record["digest"]
    ):
        raise ValueError("Invalid remote path")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep verified files across laptop sleep and failed connections. Partial
    # transfers never enter the analysis tree or the verified staging area.
    stage = root / "transfers" / record["digest"]
    stage.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage.parent) as tmp:

        def fetch(name, digest):
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if not path.is_symlink() and io.sha(path) == digest:
                    return
                raise ValueError(f"Changed staged file for {name}")
            remote = f"/{pin}/{record['folder']}/{name}"
            part = Path(tmp) / "incoming"
            with part.open("xb") as f:
                for chunk in volume.read_file(remote):
                    f.write(chunk)
            if io.sha(part) != digest:
                raise ValueError(f"Failed transfer check for {name}")
            part.rename(path)

        fetch(io.RECEIPT, record["digest"])
        receipt = io.read(stage / io.RECEIPT)
        if receipt["plan"] != pin or receipt["job"] != job[0]:
            raise ValueError("Wrong job")
        for name, digest in receipt["files"].items():
            if not re.fullmatch(
                r"(?:early|middle|final)/(?:README\.md|adapter_config\.json|adapter_model\.safetensors)"
                r"|(?:base1|base8|single|predictions|train\.ids|eval\.ids)\.jsonl|summary\.json",
                name,
            ):
                raise ValueError("Invalid file name")
            fetch(name, digest)
        io.verify(stage, plan, pin, job, "cuda")
        stage.rename(out)


def submit(root, plan, pin, cap, resume):
    import modal
    import modal_runner as runner

    if cap is None or not 0 <= cap <= 50:
        raise ValueError("Verify the workspace spend limit first (USD 0 to 50)")
    payload = inputs(root, plan)
    history = sorted(root.glob("dispatch-*/submitted.json"))
    if bool(history) != resume:
        raise ValueError("Use --resume only after a stopped dispatch")
    width, budget = dispatch_limits(plan)
    if history:
        # A duplicate detached app could otherwise run the same GPU work twice.
        latest = io.read(history[-1])
        call = modal.FunctionCall.from_id(latest["call"])
        try:
            call.get(timeout=0)
        except TimeoutError as exc:
            raise ValueError("Already active") from exc
        except (
            modal.exception.RemoteError,
            modal.exception.OutputExpiredError,
            modal.exception.FunctionTimeoutError,
            RuntimeError,
            ValueError,
            OSError,
        ) as exc:
            print("Resuming after", type(exc).__name__)
        else:
            raise ValueError("Already completed. Fetch the results.")
    start = time.time()
    folder = root / f"dispatch-{int(start)}"
    folder.mkdir()
    for source in (
        "cloud.py",
        "cloud_blocks.py",
        "cloud_transfer.py",
        "modal_runner.py",
        "crossover.py",
        "crossover_io.py",
    ):
        shutil.copyfile(Path("scripts") / source, folder / source)
    meta = {
        "plan": pin,
        "modal": modal.__version__,
        "parallel_blocks": width,
        "spend_limit_usd": cap,
        "requested_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "deadline": start + budget,
    }
    io.write(folder / "request.json", meta)
    with modal.enable_output(), runner.app.run(detach=True):
        call = runner.run.spawn(plan, pin, payload, meta["deadline"])
        meta.update(app=runner.app.app_id, call=call.object_id)
        io.write(folder / "submitted.json", meta)
        print(f"Detached {meta['app']} {meta['call']}", flush=True)


def published(volume, plan, pin):
    """Rebuild the index from durable markers if a detached call result expires."""
    records = {}
    for name, _, _ in io.jobs(plan):
        raw = b"".join(volume.read_file(f"/{pin}/{name}/published.json"))
        record = json.loads(raw)
        if not re.fullmatch(
            r"attempts/[0-9a-f]{32}", record["folder"]
        ) or not re.fullmatch(r"[0-9a-f]{64}", record["digest"]):
            raise ValueError("Invalid publication marker")
        records[name] = record
    return {"plan": pin, "records": records}


def retrieve(root, plan, pin, fetch):
    import modal
    from modal_runner import VOLUME

    path = max(root.glob("dispatch-*/submitted.json"))
    meta = io.read(path)
    if meta["plan"] != pin:
        raise ValueError("Different study")
    pending = path.with_name("returned.json")
    if not pending.exists():
        try:
            result = modal.FunctionCall.from_id(meta["call"]).get(timeout=0)
        except modal.exception.OutputExpiredError:
            print("Expired call output. Checking durable publication markers.")
            result = published(modal.Volume.from_name(VOLUME), plan, pin)
        except TimeoutError:
            print(meta["app"], "pending")
            return
        io.write(pending, result)
    result = io.read(pending)
    jobs = io.jobs(plan)
    if result["plan"] != pin or set(result["records"]) != {j[0] for j in jobs}:
        raise ValueError("Unexpected return")
    print(meta["app"], "complete", len(jobs))
    if fetch:

        def fetch_one(job):
            volume = modal.Volume.from_name(VOLUME)
            download(volume, root, plan, pin, job, result["records"][job[0]])
            print("Verified", job[0], flush=True)

        fetch_all(jobs, fetch_one)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "submit", "status", "fetch"])
    parser.add_argument("study", choices=["pilot", "main"])
    parser.add_argument("--pin", required=True)
    parser.add_argument("--verified-spend-limit", type=float)
    parser.add_argument(
        "--resume", action="store_true", help="Prior app confirmed stopped"
    )
    args = parser.parse_args()
    root = io.ROOT / (io.PILOT if args.study == "pilot" else io.STUDY)
    plan = io.checked(root, args.pin)
    if plan["study"] != root.name:
        raise ValueError("Wrong plan")
    if args.action == "check":
        files = inputs(root, plan)
        width, wall = dispatch_limits(plan)
        print(
            json.dumps(
                {
                    "files": len(files),
                    "payload_bytes": sum(map(len, files.values())),
                    "parallel_blocks": width,
                    "wall_seconds": wall,
                }
            )
        )
    elif args.action == "submit":
        submit(root, plan, args.pin, args.verified_spend_limit, args.resume)
    else:
        retrieve(root, plan, args.pin, args.action == "fetch")


if __name__ == "__main__":
    main()
