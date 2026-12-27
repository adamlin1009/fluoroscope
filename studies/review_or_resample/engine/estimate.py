"""Rerunnable offline analysis from the single released join. No generation or fitting."""

import json
import lzma
import time
import math

from binding import X, V, W, must
from common import encode, put, digest
from exp_device import save_once
import release
from studies.review_or_resample import (
    analysis,
    policy_cost,
    stint_analysis,
    recount,
    gold_sensitivity,
    public_check,
    explanation,
)
from studies.review_or_resample.reference import six_draw
from studies.review_value import evaluation, audit_routing, perturbations

REPS = 10000
SEED = 730109


def check(a, b):
    must(math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-11), "Primary contrast disagreement")


def measured(key, fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    print(key, round(time.perf_counter() - start, 3), "s", flush=True)
    return result


def compute(inputs, reps=REPS):
    """Inputs can also be an entirely fabricated bank, with an injected replicate count."""
    rows, roster, links, keys, interventions = inputs
    reports = {}
    audits = {}
    options = dict(reps=reps, seed=SEED)
    main = reports["panel"] = measured(
        "assignment integration", analysis.run, rows, links=links, **options
    )
    must(main["extended_schema"], "No paired recovery")
    ref = reports["reference"] = measured("supplied reference", six_draw.run, rows, **options)
    audits["panel"] = measured(
        "separate integer recount", recount.audit, rows, main, roster=roster, links=links, **options
    )
    costs = reports["cost"] = measured("deployed work", policy_cost.run, rows, **options)
    audits["cost"] = measured("work recount", policy_cost.audit, rows, costs)
    change = reports["swaps"] = measured(
        "controlled changes",
        stint_analysis.summarize,
        keys,
        expected_ids=[r["id"] for r in roster if r["corpus"] == "stints"],
        reps=reps,
        **interventions,
    )
    must(stint_analysis.replay(change["histogram"], reps=reps) == change, "Swap replay mismatch")
    routing = reports["routing"] = measured(
        "quota transfer", evaluation.analyze, rows, links=links, **options
    )
    audits["routing"] = measured(
        "independent quotas", audit_routing.audit, rows, routing, reps=reps
    )
    reports["sensitivity"] = measured("extra inference", perturbations.analyze, rows, **options)
    gold = reports["references"] = measured("label sensitivity", gold_sensitivity.analyze, rows)
    detail = reports["explanation"] = measured(
        "paired decision decomposition", explanation.analyze, rows, **options
    )
    audits["explanation"] = explanation.verify(detail, main, gold=gold, transfer=routing)
    histogram = public_check.make(rows)
    rechecks = audits["independent_stream"] = public_check.replay(histogram)
    for m in (*W, "equal_writers"):
        for p in ("sample6", "fresh_panel"):
            integrated = main["suites"]["five_task"][m]["all20"]["review_minus"][p]["correct"]
            alternative = rechecks["five_task"]["review_minus_" + p + "_pp"][m]
            check(integrated[0], alternative[0])
            for a, b in zip(integrated, ref["five_task_review_minus_pp"][p][m], strict=True):
                check(a, b)
    primary = main["suites"]["five_task"]["equal_writers"]["all20"]["review_minus"]["sample6"][
        "correct"
    ]
    secondary = routing["primary_pp"]
    check(primary[0], gold["review_minus_sample6"]["correct_pp"])
    check(secondary[0], gold["value_minus_risk"]["correct_pp"])
    audits["main"] = {"panel_correct_pp": primary, "transfer_correct_pp": secondary}
    return reports, audits, histogram


def write_aggregates(reports, audits, locs):
    """No predictions, keys, scores attached to IDs or per-item records."""
    files = {}
    for k, obj in reports.items():
        folder = locs[int(k in {"routing", "sensitivity"})]
        path = folder / (k + ".json.xz")
        raw = encode(obj).encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            must(lzma.decompress(path.read_bytes()) == raw, "Changed report " + k)
        else:
            save_once(path, lzma.compress(raw, preset=4))
        must(
            encode(json.loads(lzma.decompress(path.read_bytes()))).encode() == raw,
            "Unstable aggregate",
        )
        files[k] = digest(path)
    for k, obj in audits.items():
        folder = locs[int(k == "routing")]
        path = folder / ("audit_" + k + ".json")
        put(path, obj)
        files["audit_" + k] = digest(path)
    return files


def main():
    inputs = release.analysis_inputs()
    reports, audits, histogram = compute(inputs)
    # Inspect frequency cells privately for disclosure risk. The independent
    # interval sensitivity and bin counts are released regardless of sparsity.
    put(release.JOIN / "joint_frequencies.json", histogram)
    receipts = write_aggregates(reports, audits, (X / "results", V / "results"))
    put(
        X / "results/manifest.json",
        dict(
            seed=SEED,
            resamples=REPS,
            join=release.verify(),
            reports=receipts,
            signed_intervals=audits["main"],
        ),
    )
    print(audits["main"], flush=True)


if __name__ == "__main__":
    main()
