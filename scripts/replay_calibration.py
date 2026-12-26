"""Verify the pinned transfer study and regenerate all decisions from response files."""

import argparse
import gzip
import json
import math
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import calibration_analysis as analysis
import calibration_composition as composition
import calibration_fold_check as fold_check
import calibration_intervals as intervals
import calibration_recount as recount
import calibration_sensitivity as sensitivity
import calibration_utility as utility
import calibration_worker as worker
import crossover_io as io
import numpy as np
import wording_worker as qwen
from audit_calibration import audit
from calibration_inputs import STUDY, rows

PIN = "677c718974c4e5d1ae6065544f76314d251b912cc9ab63db51cb69de1b4b57dc"
ROOT = io.ROOT / STUDY
DOC = analysis.DOC
PUBLIC = DOC / "observations"
PLACEMENT = Path("docs/research/placement/observations")


def verify_files(folder):
    """Read all partitions, checking response bytes before decoding or scoring."""
    raw = (folder / "plan.json").read_bytes()
    plan = worker.check(raw, PIN)
    if io.inventory(PLACEMENT) != plan["placement"]:
        raise ValueError("Changed calibration source files")
    for source, digest in plan["sources"].items():
        if source.startswith("docs/") and io.sha(Path(source)) != digest:
            raise ValueError(f"Changed source {source}")
    target, screen = rows(), rows(True)
    for dataset, items in (("calibration", target), ("screen", screen)):
        audit(items, screen=dataset == "screen")
        packed = "".join(json.dumps(r) + "\n" for r in items).encode()
        if sha256(packed).hexdigest() != plan["inputs"][dataset + ".jsonl"]:
            raise ValueError("Prompt regeneration failed")
    returned = io.read(folder / "receipts.json")
    if set(returned) != set(worker.JOBS):
        raise ValueError("Missing partitions")
    predictions = {}
    benchmark = []
    for job in worker.JOBS:
        dest = folder / job
        record = io.read(dest / io.RECEIPT)
        if (
            record["job"] != job
            or record["plan"] != PIN
            or returned[job]
            != {"plan": PIN, "job": job, "digest": io.sha(dest / io.RECEIPT)}
        ):
            raise ValueError("Receipt identity mismatch")
        meta = io.read(dest / "summary.json")
        if (
            meta["job"] != job
            or meta["plan"] != PIN
            or "L40S" not in meta["gpu"]
            or io.sha(dest / "summary.json") != record["files"]["summary.json"]
        ):
            raise ValueError("Wrong model environment or summary")
        is_gemma = job == "gemma"
        expected = worker.models(plan, job)
        if is_gemma:
            expected = ["screen", "gemma"] if meta["gate"]["pass"] else ["screen"]
            if meta["tokens"] != {k: plan["gemma_tokens"][k] for k in expected} or set(
                meta["stats"]
            ) != set(expected):
                raise ValueError("Incorrect second-family coverage")
        elif meta["tokens"] != plan["tokens"] or set(meta["fits"]) != set(expected):
            raise ValueError("Incorrect token or fit coverage")
        required = {"summary.json", *(k.replace("/", "-") + ".jsonl" for k in expected)}
        if set(record["files"]) != required:
            raise ValueError("Incorrect file set")
        for fit in expected:
            name = fit.replace("/", "-") + ".jsonl"
            payload = gzip.decompress((dest / (name + ".gz")).read_bytes())
            digest = sha256(payload).hexdigest()
            if fit in predictions or digest != record["files"][name]:
                raise ValueError(f"Duplicate or corrupted prediction file {fit}")
            data = [json.loads(s) for s in payload.splitlines()]
            if is_gemma:
                stat = meta["stats"][fit]
                worker.gemma_validate(data, screen if fit == "screen" else target)
                if fit == "screen" and worker.gate(data) != meta["gate"]:
                    raise ValueError("Different screen result")
                choices = (17480, 5349)
            else:
                info = meta["fits"][fit]
                if info["sha256"] != digest:
                    raise ValueError("Wrong model prediction identity")
                stat = info["stats"]["calibration"]
                qwen.validate(data, target)
                choices = (14004, 8996)
            if stat["examples"] != len(data) or stat["prompt_tokens"] != len(data) * (
                101 if is_gemma else 102
            ):
                raise ValueError("Wrong number of scores or tokens")
            predictions[fit] = data
            benchmark.append(
                {
                    "job": job,
                    "fit": fit,
                    "examples": len(data),
                    "seconds": stat["seconds"],
                    "examples_per_second": stat["examples_per_second"],
                    "peak_cuda_tensor_bytes": stat["peak_cuda_tensor_bytes"],
                    "tied": sum(r["logp_yes"] == r["logp_no"] for r in data),
                    "other_token": sum(r["top_token"] not in choices for r in data),
                }
            )
    if set(predictions) - {"screen", "gemma"} != set(analysis.FITS):
        raise ValueError("Missing fits")
    return target, predictions, benchmark


def release(root, destination):
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "observations"
        stage.mkdir()
        shutil.copyfile(root / "plan.json", stage / "plan.json")
        digests = {}
        for job in worker.JOBS:
            digests[job] = io.read(root / f"{job}.returned.json")
            src = root / "cuda" / job
            dest = stage / job
            dest.mkdir()
            for file in src.iterdir():
                if file.name in (io.RECEIPT, "summary.json"):
                    shutil.copyfile(file, dest / file.name)
                elif file.suffix == ".jsonl":
                    (dest / (file.name + ".gz")).write_bytes(
                        gzip.compress(file.read_bytes(), mtime=0)
                    )
                else:
                    raise ValueError("Unexpected output file")
        io.write(stage / "receipts.json", digests)
        verify_files(stage)
        stage.rename(destination)


def verify_estimate(target, records, panels, effects):
    weights, max_error = recount.refit(DOC / "coefficients.csv", analysis.FITS, *panels)
    # The public coefficients use the original solver. Allow negligible library drift.
    for row in analysis.coefficients(panels):
        pair = weights[row["source"], row["fit"], row["opening"]]
        if any(
            not math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-10)
            for x, y in zip(pair, (row["slope"], row["offset"]), strict=True)
        ):
            raise ValueError("Frozen conversion differed")
    blocks = intervals.table([s[1:] for s in effects])
    counts = recount.direct(
        target,
        records,
        weights,
        {k: blocks[:, i, 0] for i, k in enumerate(intervals.CONTRASTS)},
    )
    print(
        "Verified",
        len(weights),
        "coefficients, max second-solver difference",
        max_error,
        flush=True,
    )
    return counts


def replay(folder, out):
    target, records, perf = verify_files(folder)
    out.mkdir(parents=True)
    analysis.save(out / "workers.csv", perf)
    screen = records.pop("screen")
    io.write(out / "screen.json", worker.gate(screen))
    analysis.save(out / "screen_counts.csv", sensitivity.screen_counts(screen))
    gemma = None
    if "gemma" in records:
        gemma = analysis.margins(target, records, ["gemma"])
        del records["gemma"]
    panels = analysis.sources()
    raw = analysis.margins(target, records)
    effects = analysis.score_tables(out, raw, panels, target)
    policies = list(sensitivity.allocations(raw, panels))
    analysis.save(out / "allocations.csv", policies)
    overrides = list(sensitivity.overrides(raw, panels))
    analysis.save(out / "overrides.csv", overrides)
    for row in overrides:
        label = row["source"] + "_" + row["rule"] + "_pct"
        if not math.isclose(policies[0][label], row["accuracy_pct"], abs_tol=1e-10):
            raise ValueError("Override counts disagree with planned accuracy")
    for label, data in zip(analysis.SOURCES, effects, strict=True):
        if not math.isclose(
            policies[0][label + "_A_pp"], data[1:].mean(), abs_tol=1e-10
        ):
            raise ValueError("Uniform allocation and planned statistic disagree")
    check = verify_estimate(target, records, panels, effects)
    io.write(out / "literal.json", check)
    print("Literal count matches all blocks. Estimating intervals.", flush=True)
    draws = intervals.bootstrap(raw, panels, effects)
    estimates = list(intervals.records(effects, draws))
    analysis.save(out / "contrasts.csv", estimates)
    analysis.save(out / "endpoint_precision.csv", utility.endpoint_precision(draws[0]))
    print("Primary", estimates[0], flush=True)
    observed = composition.paired(raw, np.arange(len(target) // 40))
    counts = fold_check.recount(target, records, analysis.FITS, observed)
    analysis.save(out / "composition_check.csv", counts)
    print("Verified Qwen fold counts against a second solver.", flush=True)
    composition.report(out, raw, gemma)
    utility.report(out, raw, panels)
    print("Saved results to", out, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "--release", action="store_true", help="Compress and verify local responses"
    )
    args = cli.parse_args()
    if args.release:
        release(ROOT, PUBLIC)
    replay(PUBLIC, args.out)
