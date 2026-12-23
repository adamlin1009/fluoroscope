"""Rebuild the public crossover tables from the frozen inputs and private receipts."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import crossover_io as io
from audit_crossover import audit
from crossover_analysis import analyze

PIN = "c88800ac9b606beb2779cfb073a0d3907e5aafd10fb403799d81592e7a2858e7"


def performance(job, summary):
    block, cell = job[0].split("/")
    out = {
        "block": int(block),
        "cell": cell,
        "seed": job[2],
        "worker_seconds": summary["elapsed_s"],
    }
    for key, width in (("training", 112), ("predictions", 102)):
        stats = summary["performance"][key]
        seconds = stats["seconds"]
        if (
            stats["examples"] != 800
            or stats["prompt_tokens"] != width * 800
            or not 0 < seconds < out["worker_seconds"]
            or not math.isclose(stats["examples_per_second"], 800 / seconds)
            or not 0
            < stats["peak_cuda_tensor_bytes"]
            <= stats["peak_cuda_reserved_bytes"]
        ):
            raise ValueError(f"Invalid performance record for {job[0]} / {key}")
        for name in (
            "seconds",
            "examples_per_second",
            "peak_cuda_tensor_bytes",
            "peak_cuda_reserved_bytes",
        ):
            out[f"{key}_{name}"] = stats[name]
    return out


def verify(root):
    plan = io.checked(root, PIN)
    jobs = io.jobs(plan)
    returned = io.read(max(root.glob("dispatch-*/returned.json")))
    if returned["plan"] != PIN or set(returned["records"]) != {j[0] for j in jobs}:
        raise ValueError("Wrong dispatch")
    starts, rows = {}, []
    for job in jobs:
        key, _, seed = job
        folder = root / "cuda" / key
        if io.sha(folder / io.RECEIPT) != returned["records"][key]["digest"]:
            raise ValueError(f"Receipt differs from coordinator for {key}")
        summary = io.verify(folder, plan, PIN, job, "cuda")
        if (
            starts.setdefault(seed, summary["initial_sha256"])
            != summary["initial_sha256"]
        ):
            raise ValueError("Unmatched adapter starts within block")
        rows.append(performance(job, summary))
    if len(rows) != 24 or len(set(starts.values())) != 6:
        raise ValueError("Incomplete or repeated blocks")
    return rows


def export(root, out):
    from plot_crossover import plot
    from replay_crossover import replay

    if out.exists():
        raise FileExistsError(out)
    rows = verify(root)
    audit(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "tables"
        analyze(root / "inputs", root / "cuda", dest)
        if io.inventory(dest) != io.inventory(root / "analysis"):
            raise ValueError("Analysis changed on replay")
        with (dest / "performance.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        replay(dest / "tables.csv", dest / "effects.csv")
        plot(dest / "effects.csv", dest)
        dest.rename(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    export(args.root, args.out)
