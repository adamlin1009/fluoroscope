"""One bounded pilot and checksum-verified retrieval, including checkpoints."""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import crossover_io as io
import draft_trial as trial
import modal
import modal_runner as prior

TIMEOUT = 900
app = modal.App("fluoroscope-drafts", include_source=False)
image = prior.image
if modal.is_local():
    for name in ("draft_trial", "draft_inputs", "audit_drafts", "modal_drafts"):
        image = image.add_local_file(f"scripts/{name}.py", f"/root/{name}.py")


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
        prior.OUT: prior.results,
    },
    env={"HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO"},
)
def execute(raw, pin, deadline):
    if time.time() + TIMEOUT > deadline:
        raise ValueError("Launch window expired")
    plan = trial.verify(raw, pin)
    for source in trial.WORKER:
        if io.sha(Path(prior.remote_path(source))) != plan["sources"][source]:
            raise ValueError(f"Unpinned worker {source}")
    model = (
        Path(prior.CACHE)
        / ("models--" + plan["model"].replace("/", "--"))
        / "snapshots"
        / plan["revision"]
    )
    out = Path(prior.OUT) / pin
    out.mkdir()
    try:
        info = trial.run(plan, model, out)
        io.write(out / "summary.json", dict(info, plan=pin))
        io.write(out / io.RECEIPT, {"plan": pin, "files": io.inventory(out)})
    finally:
        prior.results.commit()
    return io.sha(out / io.RECEIPT)


def retrieve(root, pin, digest):
    with TemporaryDirectory(dir=root) as tmp:
        dest = Path(tmp) / "gpu"
        dest.mkdir()

        def get(name):
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Invalid receipt path")
            path = dest / name
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                for chunk in prior.results.read_file(f"/{pin}/{name}"):
                    f.write(chunk)

        get(io.RECEIPT)
        if io.sha(dest / io.RECEIPT) != digest:
            raise ValueError("Wrong receipt digest")
        receipt = io.read(dest / io.RECEIPT)
        if receipt["plan"] != pin:
            raise ValueError("Wrong worker plan")
        for name in receipt["files"]:
            get(name)
        actual = io.inventory(dest)
        actual.pop(io.RECEIPT)
        if actual != receipt["files"]:
            raise ValueError("Incomplete transfer")
        dest.rename(root / "gpu")


def main(action, pin):
    root = trial.ROOT
    raw = (root / "plan.json").read_bytes()
    plan = trial.verify(raw, pin)
    if action == "run":
        if (
            io.inventory(root / "inputs") != plan["inputs"]
            or io.inventory(root / "source") != plan["sources"]
            or any(io.sha(Path(k)) != v for k, v in plan["sources"].items())
        ):
            raise ValueError("Source or data changed")
        deadline = time.time() + TIMEOUT + 300
        io.write(
            root / "launch.json",
            {
                "plan": pin,
                "modal": modal.__version__,
                "deadline": deadline,
                "timeout": TIMEOUT,
            },
        )
        with modal.enable_output(), app.run(detach=True):
            call = execute.spawn(raw, pin, deadline)
            io.write(
                root / "submitted.json",
                {"plan": pin, "call": call.object_id, "app": app.app_id},
            )
            digest = call.get()
    else:
        submission = io.read(root / "submitted.json")
        if submission["plan"] != pin:
            raise ValueError("Wrong call")
        digest = modal.FunctionCall.from_id(submission["call"]).get()
    print(json.dumps({"receipt": digest}), flush=True)
    retrieve(root, pin, digest)
    print("Verified", digest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "fetch"))
    cli.add_argument("pin")
    args = cli.parse_args()
    main(args.action, args.pin)
