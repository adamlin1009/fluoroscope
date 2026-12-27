"""Independent standard-library checks on public aggregates. Reads no model data."""

import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FROZEN = "3a03a5193a28e704868cbd9b0a83e6cb3125653d2e17f3906bf34d1dd21103ea"
TASKS = ("tabfact", "boolq")
STRATA = ("unanimous", "all", "varying_text", "identical_text", "split")
MODELS = ("text", "confidence", "final", "geometry", "prompt", "midpoint", "joint")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(x, y):
    require(
        math.isclose(float(x), float(y), abs_tol=1e-12, rel_tol=1e-12),
        "Aggregate arithmetic disagreement",
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(folder, name, *index):
    with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {tuple(r[k] for k in index): r for r in rows}
    require(len(rows) == len(data), "Repeated aggregate cell")
    return data


def verify(folder=HERE / "results"):
    plan = HERE / "frozen.sha256"
    require(digest(plan) == FROZEN, "Pre-score manifest drift")
    for line in plan.read_text().splitlines():
        expected, name = line.split("  ")
        require(digest(ROOT / name) == expected, "Changed frozen input")
    receipt = json.loads((folder / "receipts.json").read_bytes())
    require(
        receipt["plan"] == digest(HERE / "plan.md")
        and receipt["exclusive_holdout"]
        and receipt["checks"] == 315
        and receipt["resamples"] == 10_000
        and receipt["penalty"] == 8
        and receipt["seed"] == 730109,
        "Wrong scoring protocol",
    )
    for name, h in receipt["implementation"].items():
        require(Path(name).name == name and digest(HERE / name) == h, "Wrong implementation")
    for name, h in receipt["tables"].items():
        require(Path(name).name == name and digest(folder / name) == h, "Aggregate table changed")
    counts = table(folder, "population", "corpus")
    conf = table(folder, "confidence", "corpus", "stratum")
    layers = table(folder, "layers", "corpus", "stratum", "layer")
    absolute = table(folder, "brier", "corpus", "stratum", "model")
    gains = table(folder, "gain", "corpus", "stratum", "contrast")
    rates = table(folder, "heldout_conflict", "corpus", "stratum", "measure", "conflict")
    require(
        (len(counts), len(conf), len(layers), len(absolute), len(gains), len(rates))
        == (2, 10, 360, 105, 105, 24),
        "Incomplete public results",
    )
    for task in TASKS:
        pop = counts[task,]
        same(pop["roster"], int(pop["valid_excluded"]) + int(pop["invalid"]) + int(pop["matched"]))
        same(pop["matched"], int(pop["train"]) + int(pop["held_out"]))
        same(pop["matched"], conf[task, "all"]["n"])
        same(pop["held_out"], absolute[task, "all", "final"]["n"])
        for name in STRATA:
            summary = conf[task, name]
            end = layers[task, name, "36"]
            same(end["conflict"], summary["final_conflict"])
            # The device differences were formed in float32. The host repeats
            # the subtraction in float64 before taking the across-slot SD.
            require(
                math.isclose(
                    float(end["margin_sd"]), float(summary["margin_sd"]), abs_tol=2e-7, rel_tol=2e-7
                ),
                "Terminal margin drift",
            )
            same(end["any_opposition"], summary["any_opposition"])
            for k in range(1, 37):
                row = layers[task, name, str(k)]
                same(row["n"], summary["n"])
                same(row["cosine_prompt"], 1)
                same(row["rms_prompt"], 0)
                require(0 <= float(row["conflict"]) <= 1, "Impossible conflict rate")
            if name not in {"all", "split"}:
                for flag in ("any_early_conflict", "final_conflict"):
                    for key in ("n", "errors"):
                        total = sum(int(rates[task, name, flag, j][key]) for j in ("0", "1"))
                        same(total, absolute[task, name, "final"][key])
        for full, left, right in (
            ("all", "split", "unanimous"),
            ("unanimous", "varying_text", "identical_text"),
        ):
            parent, a, b = [conf[task, k] for k in (full, left, right)]
            same(int(a["n"]) + int(b["n"]), parent["n"])
            for k, v in parent.items():
                if k not in {"corpus", "stratum", "n"}:
                    same(
                        v,
                        (int(a["n"]) * float(a[k]) + int(b["n"]) * float(b[k])) / int(parent["n"]),
                    )
    for task in (*TASKS, "mean"):
        for name in STRATA:
            for model in MODELS:
                row = absolute[task, name, model]
                require(0 <= float(row["mean"]) <= 1, "Invalid Brier loss")
                if task == "mean":
                    for stat in ("mean", "auroc"):
                        values = [absolute[t, name, model][stat] for t in TASKS]
                        if all(values):
                            same(row[stat], sum(map(float, values)) / 2)
                        else:
                            require(not row[stat], "Filled missing comparison")
    for (task, name, contrast), row in gains.items():
        new, old = contrast.split("_vs_")
        diff = float(absolute[task, name, old]["mean"]) - float(absolute[task, name, new]["mean"])
        same(row["mean"], diff)
    control = json.loads((folder / "controls.json").read_bytes())
    principal = gains["mean", "unanimous", "final_vs_confidence"]
    tests = [
        float(gains["mean", "unanimous", "final_vs_" + model]["low"]) > 0
        for model in ("confidence", "prompt", "midpoint")
    ]
    tests.extend(float(gains[t, "unanimous", "final_vs_confidence"]["mean"]) > 0 for t in TASKS)
    tests.append(float(gains["mean", "varying_text", "final_vs_confidence"]["mean"]) > 0)
    for placebo in ("random_direction", "shuffled_labels"):
        diag = control["placebo"][placebo]
        require(diag["n"] == 256 and 0 <= diag["at_least_observed"] <= 256, "Invalid control count")
        tests.append(float(principal["mean"]) > diag["high"])
    require(all(tests) == control["screen"]["passed"], "Incorrect screening decision")
    return dict(
        frozen=FROZEN,
        layers=len(layers),
        models=len(absolute),
        gains=len(gains),
        conditions=len(tests),
        passed=all(tests),
    )


if __name__ == "__main__":
    print(verify())
