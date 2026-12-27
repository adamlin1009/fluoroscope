"""Pilot-only comparison of implementations, with no labels or accuracy scoring."""

from collections import Counter

from study import HERE, MODELS, json_read, must
from common import READERS, TASKS, TINY, put
from roster import readout
from metrics import unsigned_statistics
from collect import check_local, load, read_blocks, folder

PART = "bridge"
OUT = HERE / "bridge"


def roles(item):
    return ((f"{r}.{name}", c) for r in (*MODELS, "pooled") for name, c in item[r]["calls"].items())


def case(task, i, uid, kind, all_calls):
    base = {k: readout(k, task, i) for k in (*MODELS, "pooled")}
    must(all(v["id"] == uid for v in base.values()), "Unpaired stimulus")
    if kind == "mlx":
        return base
    fixed = kind == "saved"
    current = {"qwen": base["qwen"] if fixed else all_calls["qwen"][uid]}
    for model in READERS:
        calls = all_calls[model][uid]["calls"]
        primary = {k: v for k, v in calls.items() if "." not in k and k != "pooled"}
        if fixed:
            primary = {k: v for k, v in primary.items() if not k.startswith("d")}
            primary.update(
                {k.removeprefix("fixed."): v for k, v in calls.items() if k.startswith("fixed.d")}
            )
        current[model] = {"calls": primary}
    gemma = all_calls["gemma"][uid]["calls"]
    pool = "fixed.pooled" if fixed else "pooled"
    current["pooled"] = {"calls": {"pooled": gemma[pool]} if pool in gemma else {}}
    return current


def subset(role, k):
    return (
        "writer"
        if role == "qwen"
        else (
            "pooled"
            if role == "pooled"
            else "natural"
            if k.startswith("d")
            else "blind"
            if k == "blind"
            else "advice"
        )
    )


def compare(old, new, stimulus):
    rows = {}
    for a, b in zip(old, new, strict=True):
        for role in (*MODELS, "pooled"):
            ca = a[role]["calls"]
            cb = b[role]["calls"]
            for k in sorted(ca.keys() | cb.keys()):
                name = role + "." + subset(role, k)
                stats = rows.setdefault(name, Counter())
                if k not in ca or k not in cb:
                    stats["not_paired"] += 1
                    continue
                x = ca[k]
                y = cb[k]
                aa = x["attempts"]
                bb = y["attempts"]
                equal = aa[0]["input_hash"] == bb[0]["input_hash"]
                must(aa[0]["seed"] == bb[0]["seed"], "Unmatched seed")
                if stimulus == "saved" or subset(role, k) in ("writer", "blind", "advice"):
                    must(equal, "Fixed stimulus prompt drift")
                stats["paired"] += 1
                stats["same_prompt"] += equal
                stats["same_token_output"] += int(aa[0]["output_ids"] == bb[0]["output_ids"])
                stats["first_invalid_mlx"] += int(aa[0]["answer"] is None)
                stats["first_invalid_cuda"] += int(bb[0]["answer"] is None)
                stats["retries_mlx"] += len(aa) - 1
                stats["retries_cuda"] += len(bb) - 1
                stats["layout_mlx"] += int(bool(x.get("layout")))
                stats["layout_cuda"] += int(bool(y.get("layout")))
                vx = x["vote"]
                vy = y["vote"]
                both = vx is not None and vy is not None
                stats["final_invalid_mlx"] += int(vx is None)
                stats["final_invalid_cuda"] += int(vy is None)
                stats["valid_pair"] += int(both)
                stats["agree"] += int(both and vx == vy)
                stats[f"{vx}_to_{vy}"] += 1
    if stimulus == "saved":
        del rows["qwen.writer"]
    else:
        for name in list(rows):
            if name.endswith((".advice", ".blind")):
                del rows[name]
    for stats in rows.values():
        for a in (None, 0, 1):
            for b in (None, 0, 1):
                stats.setdefault(f"{a}_to_{b}", 0)
    return rows


def technical():
    from study import sources

    supplied = sources("bridge")
    saved = {m: load(PART, m) for m in MODELS}
    tasks = {}
    for task in TASKS:
        data = {
            k: [
                {**case(task, i, r["id"], k, saved), "group": r["group"]}
                for i, r in enumerate(supplied[task])
            ]
            for k in ("mlx", "saved", "new")
        }
        assert len(data["mlx"]) == TINY
        keep = (
            "complete_writer",
            "any_identical_text",
            "three_identical_text",
            "writer_disagreement",
            "complete",
            "at_least_two",
            "nonzero_complete",
            "pilot_absolute_effect_ceiling_pp",
            "complete_signals",
            "at_least_two_signal_changes",
            "varying_readers",
        )
        stats = {
            k: {
                metric: value
                for metric, value in unsigned_statistics(cases).items()
                if metric in keep
            }
            for k, cases in data.items()
        }
        tasks[task] = {
            "comparison": {k: compare(data["mlx"], data[k], k) for k in ("saved", "new")},
            "stats": stats,
        }
    return tasks


def receipt(model):
    p = folder(PART, model)
    check = check_local(PART, model)
    note = json_read(p / "complete.json")
    launches = list(p.glob("launch-*.json"))
    images = {json_read(v)["image"] for v in launches}
    must(len(images) == 1, "Mixed images")
    put(OUT / (model + ".environment.json"), note["env"])
    clocks = Counter()
    failed = Counter()
    log = []
    for _i, block in enumerate(read_blocks(PART, model)):
        count = Counter()
        for record in block["entries"]:
            for k, v in record["calls"].items():
                original = k.startswith("fixed.")
                count["saved" if original else "new"] += len(v["attempts"])
                for a in v["attempts"]:
                    clocks[a["clock"]] += 1
                    count["tokens"] += a["input_tokens"] + a["output_tokens"]
                    count["generated"] += a["output_tokens"]
                    if not original:
                        count["active_tokens"] += a["input_tokens"] + a["output_tokens"]
                if v["vote"] is None:
                    must(len(v["attempts"]) == 2, "Missing format attempt")
                    failed[
                        "both_stopped" if all(x["eos"] for x in v["attempts"]) else "length"
                    ] += 1
        log.append(
            dict(
                groups=len(block["entries"]),
                total_s=block["elapsed_s"],
                wave_s=sum(w["seconds"] for w in block["waves"]),
                **count,
            )
        )
    # Use only the warm, larger wave, including duplicate fixed-draft controls
    # for the conservative extrapolation, with all startup and repeat work once.
    warm = log[-1]
    must(warm["groups"] == 46, "Pilot split changed")
    fixed = max(0, note["elapsed_s"] - warm["total_s"])
    gross = warm["total_s"] * 2900 / 46
    return dict(
        check=check,
        image=images.pop(),
        time_s=note["elapsed_s"],
        startup_s=note["startup_s"],
        load_s=note["loaded_s"],
        peak_gib=note["gpu_peak"] / 2**30,
        clocks=clocks,
        failures=failed,
        blocks=log,
        projected_s=fixed + gross * warm["active_tokens"] / warm["tokens"],
        unscaled_s=fixed + gross,
        stress_s=fixed + gross * 1.50 + 240,
    )


WRITER_REPLAY = [
    "53c8ed96e39300d5f79725a8a6e4f0cacf7e0a3912ba88478f411e13efc42e45",
    "52e38ee5fcd9c21dc60c9ff0503388a5e08a29c87f1956dfb9bf7310e55f71e6",
]


def writer_replay():
    from wire import same_tokens

    result = [same_tokens(x["entries"]) for x in read_blocks(PART, "qwen")]
    must(result == WRITER_REPLAY, "Fresh CUDA container writer outputs changed")
    print("Both Qwen blocks reproduced, including all 144 seed and token sequences")
    return result


def summary():
    from collect import implementation
    from budget import RATES

    stats = {m: receipt(m) for m in MODELS}
    images = {v["image"] for v in stats.values()}
    must(len(images) == 1, "Software changed within the bridge")
    costs = {
        k: sum(v[k] for v in stats.values()) * RATES["L40S"]
        for k in ("projected_s", "unscaled_s", "stress_s")
    }
    data = dict(
        models=stats,
        image=images.pop(),
        replay=writer_replay(),
        tasks=technical(),
        projection_usd=costs,
        code=implementation(),
    )
    put(OUT / "summary.json", data)
    return data


def combine(values, pattern):
    result = Counter()
    for name, stats in values.items():
        if name.endswith("." + pattern):
            result.update(stats)
    return result


def write_note(checked):
    from common import write_frozen

    data = checked["tasks"]
    lines = []
    verdicts = []
    for task, t in data.items():
        for key in ("mlx", "saved", "new"):
            p = t["stats"][key]
            cols = [
                task,
                key,
                p["complete_writer"],
                p["any_identical_text"],
                p["three_identical_text"],
                p["writer_disagreement"],
                p["complete"],
                p["at_least_two"],
                p["nonzero_complete"],
                f"{p['pilot_absolute_effect_ceiling_pp']:.3f}",
            ]
            lines.append("| " + " | ".join(map(str, cols)) + " |")
        for pair, cond in (
            ("new", "writer"),
            ("saved", "blind"),
            ("saved", "advice"),
            ("saved", "natural"),
            ("saved", "pooled"),
            ("new", "natural"),
            ("new", "pooled"),
        ):
            s = combine(t["comparison"][pair], cond)
            cols = [
                task,
                pair,
                cond,
                s["same_prompt"],
                s["paired"],
                f"{s['agree']} / {s['valid_pair']}",
                *[
                    f"{s[k + '_mlx']} / {s[k + '_cuda']}"
                    for k in ("first_invalid", "layout", "retries", "final_invalid")
                ],
            ]
            verdicts.append("| " + " | ".join(map(str, cols)) + " |")
    resources = []
    for name, m in checked["models"].items():
        b = m["blocks"][-1]
        resources.append(
            f"| {name} | {m['startup_s']:.1f} | {m['load_s']:.1f} | {m['time_s']:.1f} | "
            f"{b['total_s']:.2f} | {46 / b['total_s']:.2f} | {b['generated'] / b['wave_s']:.0f} | "
            f"{m['peak_gib']:.2f} | {m['projected_s']:.0f} | {m['stress_s']:.0f} |"
        )
    money = checked["projection_usd"]
    write_frozen(
        OUT / "README.md",
        f"""# From MLX to CUDA · the 48-source bridge

No reference outcomes were used. Each task contributes the first 24 groups from the retained pilot. **mlx** is the original 8-bit MLX execution. **saved** holds its writer drafts fixed and reruns the readers with BF16. **new** uses new BF16 Qwen samples and BF16 reviews. Blind and bare-advice reviews use the same prompts across both CUDA views and were executed once. [All counts, response transitions, individual readers, runtime and hashes](summary.json) are available. The data do not reveal a winner.

| Task | Run | Valid triples | Any duplicates | All identical | Disputed | Complete grids | 2+ switch | Can move | Ceiling (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

Each ceiling is an unsigned bound only on those 24 pilot grids. It allows any binary completion of missing votes. The bridge does not change either evaluation roster or the original power calculation.

## Stimulus and output fidelity

Hash matches compare rendered input token sequences. Verdict agreement is among jointly valid pairs. Counts separated by a slash in the last four columns give MLX followed by CUDA. Initial parse failures can be resolved by changing layout or by one format-only model retry. The full transition tables include both directions and nulls. Counts of unpaired calls, if any, are recorded separately.

| Task | Run | Condition | Hash match | Paired | Agree / jointly valid | First invalid | Layout | Retry | Deferral |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(verdicts)}

The fixed-input comparison checks the reader pipeline. The end-to-end comparison also changes the realized drafts and any repair requests. Quantization, numerical kernels and sampler random-number streams change together. Differences cannot be attributed uniquely to precision. The two CUDA Qwen runs with the recovery changes produced identical seed and token digests, and the rank-zero repeat was checked for every model.

## Throughput and prospective cost

| Model | Startup and verification s | Load s | Full worker s | Warm 46 s | Warm groups/s | Output tokens/s | Peak Torch GiB | Projected s | Stress s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(resources)}

One L40S per worker. Measured wall seconds include loading the original checkpoints. The warm block excludes the two rank-zero sources and their repeats. Its seconds include tokenization and checking. Output throughput uses generation-wave seconds. The first projection uses the fraction of logical tokens attributable to evaluation conditions, dropping the extra fixed-draft controls. It scales warm work to 2,900 sources and counts recorded fixed overhead once. Costs assume the CPU and memory limits, before credits.

- Token-scaled estimate of USD {money["projected_s"]:.2f}, or USD {money["projected_s"] / 2900:.5f} per acquired source across all models.
- Keeping the extra fixed-draft work in the estimate gives USD {money["unscaled_s"]:.2f}.
- Allowing 50% longer warm batches without discounting that extra work and 240 extra seconds per model gives USD {money["stress_s"]:.2f}.

These estimates exclude the pilot, prior launches, storage and any extra recovery, which have separate reservations. Prefix caching, the fresh source mix, compilation, GPU availability, tail lengths and restarts can change actual prices. The cost controller reserves the maximum of each bounded job before dispatch. This is an acquisition budget. Deployment calls and tokens are a separate counterfactual calculation.
""",
    )


if __name__ == "__main__":
    updated = summary()
    write_note(updated)
    print(updated["projection_usd"])
