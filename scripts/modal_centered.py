"""Prepare and launch one bounded cloud run, or recover the same invocation."""

import argparse
import json
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import centered_worker as worker
import crossover_io as io
import modal
import modal_layout
import modal_runner as prior
from centered_inputs import open_rows, requests

TIMEOUT = 1200
app = modal.App("fluoroscope-centered", include_source=False)
scores = modal_layout.scores
image = modal_layout.image
if modal.is_local():
    for source in worker.WORKER:
        if source not in worker.layout.WORKER:
            image = image.add_local_file(source, prior.remote_path(source))


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=TIMEOUT,
    retries=0,
    max_containers=1,
    scaledown_window=5,
    volumes={
        prior.CACHE: prior.cache.with_mount_options(read_only=True),
        "/scores": scores,
    },
    env={
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_HUB_DOWNLOAD_TIMEOUT": "90",
        "USE_HUB_KERNELS": "NO",
    },
)
def evaluate(raw, pin, cases, dispatch, deadline):
    if time.time() + TIMEOUT > deadline:
        raise ValueError("Launch window expired")
    plan = worker.checked(raw, pin, cases)
    for source in worker.WORKER:
        actual = io.sha(Path(prior.remote_path(source)))
        if actual != dispatch["sources"][source] or actual != plan["sources"].get(
            source, actual
        ):
            raise ValueError(f"Unpinned source {source}")
    out = Path("/scores") / pin
    out.mkdir()
    try:
        with TemporaryDirectory() as tmp:
            info = worker.run(plan, cases, prior.CACHE, tmp, out)
        info["plan"] = pin
        io.write(out / "summary.json", info)
        io.write(out / io.RECEIPT, {"plan": pin, "files": io.inventory(out)})
    finally:
        scores.commit()
    return io.sha(out / io.RECEIPT)


def main(folder, pin, action):
    raw = (folder / "plan.json").read_bytes()
    cases = (folder / "inputs/cases.json").read_bytes()
    plan = worker.checked(raw, pin, cases)
    if (
        plan["inputs"] != io.inventory(folder / "inputs")
        or plan["sources"] != io.inventory(folder / "source")
        or any(io.sha(Path(s)) != digest for s, digest in plan["sources"].items())
    ):
        raise ValueError("Changed inputs or source")
    dispatch = {
        "plan": pin,
        "timeout": TIMEOUT,
        "modal": modal.__version__,
        "sources": {s: io.sha(Path(s)) for s in worker.WORKER},
    }
    if action == "prepare":
        for s in worker.WORKER:
            if s not in plan["sources"]:
                target = folder / "supplement" / s
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(s, target)
        io.write(folder / "dispatch.json", dispatch)
        print(io.sha(folder / "dispatch.json"))
        return
    if io.read(folder / "dispatch.json") != dispatch:
        raise ValueError("Changed GPU worker")
    if action == "run":
        deadline = time.time() + TIMEOUT + 240
        io.write(
            folder / "launch.json",
            {
                "plan": pin,
                "deadline": deadline,
                "dispatch": io.sha(folder / "dispatch.json"),
            },
        )
        with modal.enable_output(), app.run(detach=True):
            call = evaluate.spawn(raw, pin, cases, dispatch, deadline)
            io.write(
                folder / "submitted.json",
                {"plan": pin, "call": call.object_id, "app": app.app_id},
            )
            digest = call.get()
    else:
        meta = io.read(folder / "submitted.json")
        if meta["plan"] != pin:
            raise ValueError("Wrong call")
        digest = modal.FunctionCall.from_id(meta["call"]).get()
    with TemporaryDirectory(dir=folder) as t:
        dest = Path(t) / "gpu"
        dest.mkdir()
        for name in [
            io.RECEIPT,
            "summary.json",
            *(f"{k}.{e}" for k in worker.layout.ORDER for e in ("json", "jsonl")),
        ]:
            (dest / name).write_bytes(b"".join(scores.read_file(f"/{pin}/{name}")))
        receipt = io.read(dest / io.RECEIPT)
        files = io.inventory(dest)
        if files.pop(io.RECEIPT) != digest or receipt != {"plan": pin, "files": files}:
            raise ValueError("Transfer mismatch")
        rows = open_rows(requests(json.loads(cases)))
        for key in worker.layout.ORDER:
            worker.validate(
                key,
                rows,
                [
                    json.loads(l)
                    for l in (dest / f"{key}.jsonl").read_text().splitlines()
                ],
            )
        dest.rename(folder / "gpu")
    print("Verified", digest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("pin")
    cli.add_argument("action", choices=("prepare", "run", "fetch"))
    args = cli.parse_args()
    main(args.folder, args.pin, args.action)
