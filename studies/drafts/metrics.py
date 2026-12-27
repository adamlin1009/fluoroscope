"""Outcome-free technical reporting, written separately after the protocol freeze."""

import math
import statistics as st
from collections import Counter
from itertools import permutations, product

from common import MODELS, READERS, TASKS, TINY, N
from design import completion, planning, shift6
from roster import readout

GIB = 1024**3
SLOTS = range(3)


def work(batch):
    requests = list(batch["calls"].values())
    attempts = [a for v in requests for a in v["attempts"]]
    return {
        "requests": len(requests),
        "repairs": len(attempts) - len(requests),
        "layout_only": sum(bool(v.get("layout")) for v in requests),
        "failed": sum(v["vote"] is None for v in requests),
        "capped": sum(not a["eos"] for a in attempts),
        "logical_input": sum(a["input_tokens"] for a in attempts),
        "unique_input": batch.get("prefix_tokens", 0)
        + sum(a["input_tokens"] - a["cached_tokens"] for a in attempts),
        "generated": sum(a["output_tokens"] for a in attempts),
        "padded": sum(a.get("padded_steps", 0) for a in attempts),
        "prefill_s": batch.get("prefill_s", 0.0),
        "case_s": batch["wall_s"],
    }


def batch_summary(batches):
    if not batches:
        return {}
    rows = [work(x) for x in batches]
    total = {k: sum(r[k] for r in rows) for k in rows[0]}
    valid = [d for d in batches if d["calls"]]
    case_s = total["case_s"]
    times = [r["case_s"] for r in rows]
    maximum = lambda key: max((r.get(key, 0) for r in valid), default=0)
    return dict(
        **total,
        cases=len(rows),
        avg_seconds_per_case=st.fmean(times),
        median_seconds_per_case=st.median(times),
        p95_seconds_per_case=sorted(times)[math.ceil(0.95 * len(times)) - 1],
        calls_per_second=(total["requests"] + total["repairs"]) / case_s if case_s else None,
        output_tokens_per_second=total["generated"] / case_s if case_s else None,
        process_peak_rss_sampled_gib=maximum("rss") / GIB,
        metal_peak_gib=maximum("metal_peak") / GIB,
        maximum_live_swap_gib=maximum("swap_used") / GIB,
        maximum_prompt_tokens=max(
            (a["input_tokens"] for r in valid for c in r["calls"].values() for a in c["attempts"]),
            default=0,
        ),
    )


def unsigned_statistics(cases):
    """No labels, accuracy, directional contrasts or advice error rates."""
    count = Counter()
    planning_rows = []
    for row in cases:
        writer = [row["qwen"]["calls"][f"w{j}"] for j in SLOTS]
        readers = [row[name]["calls"] for name in READERS]
        grid = [[r.get(f"d{j}", {}).get("vote") for j in SLOTS] for r in readers]
        planning_rows.append({"votes": grid, "id": row["qwen"]["id"], "group": row["group"]})
        if all(w["vote"] is not None for w in writer):
            count["complete_writer"] += 1
            unique = len({w["delivered"] for w in writer})
            count["any_identical_text"] += int(unique < 3)
            count["three_identical_text"] += int(unique == 1)
            count["writer_disagreement"] += int(len({w["vote"] for w in writer}) == 2)
        advice = [[r["no"]["vote"], r["yes"]["vote"]] for r in readers]
        if all(None not in a for a in advice):
            count["complete_signals"] += 1
            count["at_least_two_signal_changes"] += int(sum(a != b for a, b in advice) >= 2)
        count["blind_failures"] += sum(r["blind"]["vote"] is None for r in readers)
        if any(None in r for r in grid):
            lo, hi = completion(grid)
            count["missing_span_sixths"] += hi - lo
            continue
        natural = writer + [r[f"d{j}"] for r in readers for j in SLOTS]
        retried = any(len(c["attempts"]) > 1 for c in natural)
        relaid = any(c.get("layout") for c in natural)
        count["grids_with_retry"] += int(retried)
        count["grids_with_layout"] += int(relaid)
        count["untouched_grids"] += int(not (retried or relaid))
        count["shift_with_retry"] += int(retried and shift6(grid) != 0)
        count["shift_untouched"] += int(not (retried or relaid) and shift6(grid) != 0)
        changed = [r for r in grid if len(set(r)) > 1]
        count["magnitude", abs(shift6(grid))] += 1
        if len(changed) == 2:
            stable = next(
                name for name, branch in zip(READERS, grid, strict=True) if len(set(branch)) == 1
            )
            count[stable] += 1
            a, b = changed
            cov = 3 * sum(u * v for u, v in zip(a, b, strict=True)) - sum(a) * sum(b)
            if not cov:
                raise ValueError("Unexpected zero covariance")
            count["aligned" if cov > 0 else "opposed"] += 1
    report = planning(planning_rows)
    report["completion_width_pp"] = 100 * count["missing_span_sixths"] / (6 * len(cases))
    for k in (
        "complete_writer",
        "any_identical_text",
        "three_identical_text",
        "writer_disagreement",
        "complete_signals",
        "at_least_two_signal_changes",
        "blind_failures",
        "grids_with_retry",
        "grids_with_layout",
        "untouched_grids",
        "shift_with_retry",
        "shift_untouched",
        "aligned",
        "opposed",
    ):
        report[k] = count[k]
    report["absolute_counts"] = [count["magnitude", i] for i in SLOTS]
    report["stable_readers"] = {k: count[k] for k in READERS}
    bound = report["pilot_absolute_effect_ceiling_pp"]
    report["fraction_ceiling_needed_for_one_pp"] = 1 / bound if bound else None
    if (
        sum(report["absolute_counts"]) != report["complete"]
        or sum(report["absolute_counts"][1:]) != report["nonzero_complete"]
        or sum(report["stable_readers"].values()) != report["varying_readers"][2]
    ):
        raise ValueError("Incorrect accounting of absolute magnitudes or readers")
    if report["aligned"] + report["opposed"] != report["varying_readers"][2]:
        raise ValueError("Partition failure")
    return report


def cases_for(t, n=N, pooled=True):
    from roster import inputs

    assigned = inputs()
    roles = (*MODELS, "pooled") if pooled else MODELS
    return [
        dict({role: readout(role, t, i) for role in roles}, group=assigned[t, i]["group"])
        for i in range(n)
    ]


def selected_batches(item, workflow, selected, assn):
    """Accounting views on recorded calls. Never instantiate a new model."""
    if workflow == "copy":
        return {"qwen": [f"w{assn}"]}
    if workflow == "writer_vote":
        return {"qwen": ["w0", "w1", "w2"]}
    if workflow == "blind_single":
        return {selected: ["blind"]}
    if workflow == "blind_panel":
        return {name: ["blind"] for name in READERS}
    if workflow == "pooled":
        return {"qwen": ["w0", "w1", "w2"], "pooled": ["pooled"]}
    if workflow == "one_reader":
        return {"qwen": ["w0", "w1", "w2"], READERS[assn]: ["d0", "d1", "d2"]}
    if workflow == "advice_pairs":
        return {name: ["no", "yes"] for name in READERS}
    if workflow == "shared":
        return {"qwen": [f"w{assn}"], **{name: [f"d{assn}"] for name in READERS}}
    if workflow in ("distributed", "iid"):
        return {
            "qwen": ["w0", "w1", "w2"],
            **{name: [f"d{assn[i]}"] for i, name in enumerate(READERS)},
        }
    raise ValueError(workflow)


ASSIGNMENTS = {
    "copy": list(SLOTS),
    "blind_single": [None],
    "blind_panel": [None],
    "writer_vote": [None],
    "shared": list(SLOTS),
    "pooled": [None],
    "distributed": list(permutations(SLOTS)),
    "iid": list(product(SLOTS, repeat=3)),
    "one_reader": list(SLOTS),
    "advice_pairs": [None],
}


def workflow_costs(cases, selected):
    """Average operation counts over exactly the original slots. Times are proxies."""
    output = []
    for workflow, variants in ASSIGNMENTS.items():
        values = []
        for item in cases:
            for variant in variants:
                view = selected_batches(item, workflow, selected, variant)
                v = {
                    "calls": 0,
                    "retries": 0,
                    "layout_only": 0,
                    "prompt": 0,
                    "completion": 0,
                    "defers": 0,
                    "trace_seconds": 0.0,
                }
                for name, keys in view.items():
                    b = item[name]
                    delays = []
                    for k in keys:
                        if k not in b["calls"]:
                            v["defers"] = 1
                            continue
                        answer = b["calls"][k]
                        if not (workflow == "iid" and name == "qwen" and int(k[1:]) not in variant):
                            v["defers"] |= int(answer["vote"] is None)
                        v["layout_only"] += int(bool(answer.get("layout")))
                        a = answer["attempts"]
                        v["calls"] += 1
                        v["retries"] += len(a) - 1
                        v["prompt"] += sum(x["input_tokens"] for x in a)
                        v["completion"] += sum(x["output_tokens"] for x in a)
                        delays.append(a[0]["wall_s"])
                        v["trace_seconds"] += sum(x["wall_s"] for x in a[1:])
                    if delays:
                        v["trace_seconds"] += b["prefill_s"] + (
                            max(delays) if b["parallel_decode"] else sum(delays)
                        )
                values.append(v)
        avg = {k: st.fmean(v[k] for v in values) for k in values[0]}
        times = sorted(v["trace_seconds"] for v in values)
        output.append(
            {
                "policy": workflow,
                "nominal": sum(map(len, view.values())),
                **avg,
                "attempts": avg["calls"] + avg["retries"],
                "trace_median_s": st.median(times),
                "trace_p95_s": times[math.ceil(0.95 * len(times)) - 1],
                "trace_cases_per_min": 60 / avg["trace_seconds"],
                "trace_generated_per_s": avg["completion"] / avg["trace_seconds"],
            }
        )
    return output


def feasibility(brief):
    """Keep the initial technical cohort diagnostic-only."""
    out = {}
    for task in TASKS:
        cases = cases_for(task, n=TINY, pooled=False)
        roles = {m: batch_summary([item[m] for item in cases]) for m in MODELS}
        total = batch_summary([item[m] for item in cases for m in MODELS])
        if any(r["cases"] != TINY for r in roles.values()):
            raise ValueError("Incomplete stage")
        out[task] = {
            "roles": roles,
            "all": total,
            "seconds_per_item": total["case_s"] / TINY,
            "completeness": brief["stats"][task],
        }
    return out
