"""Score disjoint sets of frozen fits and publish the placement panel exactly once."""

import json
import time
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import crossover_io as io
import modal
import modal_runner as prior
import modal_wording as old
import wording_worker as worker

EXTRA = (
    "scripts/audit_placement.py",
    "scripts/placement_inputs.py",
    "scripts/modal_placement.py",
)
TIMEOUT = 540
N = 5
app = modal.App("fluoroscope-placement", include_source=False)
image = old.image
if modal.is_local():
    for source in EXTRA:
        image = image.add_local_file(source, prior.remote_path(source))


def _plan(raw, pin):
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Wrong scoring plan")
    plan = json.loads(raw)
    fits = {
        f"{b}/{t}-{a}"
        for b in range(6)
        for t in ("mention", "wish")
        for a in ("balanced", "skewed")
    }
    if (
        plan["study"] != "placement-v1"
        or set(plan["adapters"]) != fits
        or len(plan["order"]) != 25
        or set(plan["order"]) != {"base", *fits}
    ):
        raise ValueError("Wrong panel or fits")
    worker.verify_source(plan)
    for file in EXTRA:
        if io.sha(Path(prior.remote_path(file))) != plan["sources"][file]:
            raise ValueError("Changed placement runner")
    return plan


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    retries=0,
    timeout=TIMEOUT,
    max_containers=N,
    scaledown_window=5,
    volumes={
        prior.CACHE: prior.cache.with_mount_options(read_only=True),
        prior.OUT: prior.results.with_mount_options(read_only=True),
    },
    env={"HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO"},
)
def score_partition(raw, pin, payload, index, deadline):
    if time.time() + TIMEOUT > deadline or index not in range(N):
        raise ValueError("Outside launch window or invalid partition")
    plan = _plan(raw, pin)
    model = (
        Path(prior.CACHE)
        / ("models--" + plan["model"].replace("/", "--"))
        / "snapshots"
        / plan["revision"]
    )
    names = plan["order"][index::N]
    subset = dict(
        plan,
        order=names,
        adapters={k: plan["adapters"][k] for k in names if k != "base"},
    )
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        meta = worker.run(subset, payload, model, Path(prior.OUT) / plan["parent"], out)
        return meta, {k.name: k.read_bytes() for k in out.iterdir()}


@app.function(
    image=image,
    cpu=0.5,
    memory=2048,
    timeout=1800,
    retries=0,
    scaledown_window=5,
    volumes={"/scores": old.scores},
)
def evaluate(raw, pin, payload, deadline):
    start = time.perf_counter()
    plan = _plan(raw, pin)
    out = Path("/scores") / pin
    out.mkdir()
    try:
        old.scores.commit()
        packs = list(
            score_partition.starmap(
                [(raw, pin, payload, i, deadline) for i in range(N)]
            )
        )
        meta = dict(packs[0][0], fits={}, plan=pin, partitions=[])
        for index, (info, files) in enumerate(packs):
            if any(
                info[k] != meta[k] for k in ("gpu", "cuda", "tokens", "environment")
            ):
                raise ValueError("Incompatible worker environments")
            if set(info["fits"]) != set(plan["order"][index::N]):
                raise ValueError("Inconsistent fit coverage")
            meta["partitions"].append(
                {"names": list(info["fits"]), "seconds": info["seconds"]}
            )
            for name, record in info["fits"].items():
                file = name.replace("/", "-") + ".jsonl"
                if sha256(files[file]).hexdigest() != record["sha256"]:
                    raise ValueError("Incorrect score digest")
                with (out / file).open("xb") as stream:
                    stream.write(files[file])
                meta["fits"][name] = record
        meta["seconds"] = time.perf_counter() - start
        io.write(out / "summary.json", meta)
        io.write(out / io.RECEIPT, {"plan": pin, "files": io.inventory(out)})
    finally:
        old.scores.commit()
    return io.sha(out / io.RECEIPT)
