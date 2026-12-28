"""One offline audit. Write only aggregate files after independent checks pass."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from . import challenge, completions, confirmation, decision, history, stress, supplement
from .design import exact, require
from .estimates import (
    HERE,
    REPS,
    SEED,
    bootstrap,
    raw_counts,
    read,
    results,
    source_data,
    write_json,
    write_tables,
)
from .reviews import direct, disjoint, validate_limits
from . import repeat, coassignment
from .verify import compare
from .work import ledgers

PRIVATE = HERE.parents[1] / "artifacts/reviewer/panel_audit"
RESULTS = HERE / "results"
SUPPLIED = "f06894ba6ac791323623d4c98efcc94eb8e91867ff52830a20650b2e3f95b7a2"
OUTPUT = "750465e8abb9ffa6a16a5085a52ba7039a2d7e921f959176ffd4f4dfbe4231b9"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csvs(folder):
    data = {}
    for p in sorted(folder.glob("*.csv")):
        with p.open(encoding="utf8") as f:
            data[p.stem] = list(csv.DictReader(f))
    return data


def reference():
    folder = PRIVATE / "Fluoroscope_Panel_Audit"
    if not folder.exists():
        return "not installed"
    script = folder / "check_design.py"
    expected = folder / "verified_output.txt"
    require(
        sha(script) == SUPPLIED and sha(expected) == OUTPUT, "Unrecognized reference implementation"
    )
    out = subprocess.check_output(
        [sys.executable, "-I", "-B", str(script), "--repo", "."], cwd=HERE.parents[1]
    )
    require(out == expected.read_bytes(), "Reference output changed")
    return "exact byte match"


def public_checks(folder):
    """Verify public counts, every probability partition and paired result identities."""
    all_rows = csvs(folder)
    by_stage = defaultdict(dict)

    def value(x):
        return float(x) if x != "" else np.nan

    for row in all_rows["policies"]:
        key = tuple(row[x] for x in ("scope", "writer", "format", "stage", "arm"))
        x, n, d = (value(row[k]) for k in ("estimate", "numerator", "denominator"))
        if d > 1e-12:
            require(abs(x * d - n) < 3e-12, "Policy rate disagrees with numerator")
        else:
            require(not np.isfinite(x), "Empty population reported")
        by_stage[key][row["metric"]] = x
    for key, p in by_stage.items():
        if not np.isfinite(p["issued"]):
            continue
        require(abs(p["correct"] + p["wrong"] - p["issued"]) < 3e-12, "Issuance mismatch")
        require(p["unsafe"] <= p["coverage"] <= p["issued"], "Invalid coverage")
        if key[3] != "screened":
            require(abs(p["issued"] + p["defer"] - 1) < 3e-12, "Unbalanced actions")
    for row in all_rows["contrasts"]:
        tag = tuple(row[k] for k in ("scope", "writer", "format", "stage"))
        a, b = (by_stage[(*tag, row[k])] for k in ("left", "right"))
        metric = row["metric"]
        delta = (
            a[metric] - b[metric]
            if metric != "matched_unsafe"
            else min(a["coverage"], b["coverage"]) * (a["risk"] - b["risk"])
        )
        require(
            np.isclose(delta, value(row["estimate"]), atol=4e-12, rtol=0, equal_nan=True),
            "Broken paired contrast",
        )
        if tag[3] == "complete" and row["left"] == "A" and row["right"] == "B":
            require(
                abs(a["coverage"] - b["coverage"]) < 3e-12
                and abs(a["correct"] - b["correct"] - 2 * (a["unsafe"] - b["unsafe"])) < 4e-12,
                "Binary reversal failed",
            )
    for row in all_rows["history"]:
        for k, v in history.public_counts(row["task"]).items():
            if k != "task":
                require(abs(float(row[k]) - v) < 1e-10, "Historical aggregate changed")
    for table in all_rows.values():
        for r in table:
            if "undefined" in r:
                require(
                    (r["low"] == r["high"] == "")
                    == bool(int(r["undefined"]) or r["estimate"] == ""),
                    "Undefined-draw convention",
                )
    weights = {x["resolved"]: x["remaining_width"] for x in all_rows["annotation"]}
    for arm, actual in (
        ("A", by_stage["all", "both", "natural", "split", "A"]["unsafe"]),
        ("B", by_stage["all", "both", "natural", "split", "B"]["unsafe"]),
        (
            "A_minus_B",
            by_stage["all", "both", "natural", "split", "A"]["unsafe"]
            - by_stage["all", "both", "natural", "split", "B"]["unsafe"],
        ),
    ):
        pool = [x for x in all_rows["coassignment"] if x["arm"] == arm]
        require(
            float(pool[0]["minimum"]) <= actual <= float(pool[0]["maximum"]),
            "Observed risk outside unlabeled range",
        )
        require(float(pool[-1]["remaining_width"]) == 0, "Unresolved audit mass")
        if arm == "A_minus_B":
            require(
                {x["resolved"]: x["remaining_width"] for x in pool} == weights,
                "Adjudication leverage mismatch",
            )
    family = defaultdict(dict)
    for row in all_rows["disjoint"]:
        family[tuple(row[k] for k in ("scope", "writer", "subset", "metric"))][row["term"]] = value(
            row["estimate"]
        )
    for vals in family.values():
        if not np.isfinite(vals["disjoint"]):
            continue
        require(
            abs(vals["disjoint"] * vals["double_split"] - vals["all_screens_product"]) < 3e-12,
            "Disjoint product denominator",
        )
        require(
            abs(vals["disjoint"] + vals["one_half_difference_sq"] - vals["same"]) < 3e-12,
            "Disjoint product decomposition",
        )
    for row in all_rows["mixture"]:
        name = row["comparison"]
        metric = row["metric"]

        def value_of(rule, tag=row["writer"], metric=metric):
            p = by_stage["all", tag, "natural", "split", rule]
            return {
                "errors_avoided": p["unsafe"],
                "extra_correct": p["coverage"] - p["unsafe"],
                "extra_coverage": p["coverage"],
            }[metric]

        coin = (value_of("distributed") + value_of("unaided")) / 2
        require(abs(float(row["coin"]) - coin) < 3e-12, "Invalid mixed service")
        sign = -1 if metric == "errors_avoided" else 1
        if name != "all_common":
            require(
                abs(float(row["advantage"]) - sign * (coin - value_of(name))) < 4e-12,
                "Invalid mixed service advantage",
            )
        elif metric != "extra_correct":
            extreme = "minimum" if metric == "errors_avoided" else "maximum"
            outcome = "unsafe" if metric == "errors_avoided" else "coverage"
            endpoints = [
                float(r[extreme])
                for r in all_rows["schedule"]
                if r["scope"] == "all"
                and r["writer"] == "both"
                and r["stage"] == "split"
                and r["metric"] == outcome
            ]
            require(
                len(endpoints) == 1
                and abs(float(row["advantage"]) - sign * (coin - endpoints[0])) < 4e-12,
                "Incorrect comparison with optimized assignments",
            )
    checks = json.loads((folder / "verification.json").read_bytes())
    require(checks["finite"] == exact(), "Finite proof tests changed")
    for k, v in checks["csv_sha256"].items():
        require(Path(k).name == k and sha(folder / k) == v, "Aggregate digest mismatch")
    require(len(checks["csv_sha256"]) == len(all_rows), "Unexpected extra or missing table")
    print(f"Public checks passed on {len(all_rows)} tables and {len(by_stage)} policy rows.")


def build(folder, tick):
    details = dict(reps=REPS, seed=SEED, finite=exact())
    old = history.historical()
    reports = {"history": old, **confirmation.plan(old)}
    tick("historical_and_simulation")
    archive, links, banks = read()
    details["input_receipts"] = archive.digests
    data = source_data(banks)
    draws = bootstrap(data, links)
    reports.update(results(draws))
    reports["counts"] = raw_counts(banks, links)
    tick("paired_estimation")
    reports.update(completions.complete(banks))
    reports["schedule"] = stress.schedule(banks)
    reports.update(stress.sensitivities(data, draws, links))
    reports.update(stress.residuals(draws))
    tick("bounds")
    reports["costs"], details["cost_checks"] = ledgers(archive, banks)
    reports.update(decision.analyze(draws, reports["costs"]))
    reports.update(supplement.extras(banks, links, draws, reports["costs"]))
    reports.update(challenge.run(archive, banks, links, data, draws))
    reports.update(repeat.analyze(banks, links))
    reports["coassignment"] = coassignment.audit(reports["annotation"])
    write_tables(folder, reports)
    tick("costs_and_challenges")
    del data, draws, banks, archive
    direct.self_test()
    details["raw_recount"] = compare(reports, direct.run())
    details["disjoint_point_checks"] = disjoint.verify(reports)
    tick("independent_recount")
    validate_limits.compare(folder, validate_limits.calculate())
    tick("exact_integer_audit")
    details["csv_sha256"] = {p.name: sha(p) for p in folder.glob("*.csv")}
    write_json(folder / "verification.json", details)
    public_checks(folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--public", action="store_true", help="Verify released tables, no private records"
    )
    mode.add_argument(
        "--check", action="store_true", help="Rebuild and compare without replacing tables"
    )
    args = p.parse_args()
    PRIVATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    times = {}
    start = last = time.perf_counter()

    def tick(stage):
        nonlocal last
        now = time.perf_counter()
        times[stage] = round(now - last, 3)
        print(f"{stage} · {times[stage]:.3f} s", flush=True)
        last = now

    ref = "not requested"
    if args.public:
        public_checks(RESULTS)
        tick("public_checks")
    else:
        with tempfile.TemporaryDirectory(dir=PRIVATE) as temp:
            folder = Path(temp)
            build(folder, tick)
            ref = reference()
            print("Supplied reference", ref)
            tick("reference")
            RESULTS.mkdir(exist_ok=True)
            for f in sorted(folder.iterdir()):
                dst = RESULTS / f.name
                if args.check:
                    require(sha(dst) == sha(f), "Changed output: " + f.name)
                else:
                    shutil.copyfile(f, dst)
    receipt = dict(
        python=platform.python_version(),
        machine=platform.machine(),
        numpy=np.__version__,
        reference=ref,
        times=times,
        elapsed_s=round(time.perf_counter() - start, 3),
        mode="public" if args.public else "check" if args.check else "rebuild",
    )
    write_json(PRIVATE / f"{receipt['mode']}-timing.json", receipt)
    print("Analysis seconds", receipt["elapsed_s"])


if __name__ == "__main__":
    os.umask(0o077)
    main()
