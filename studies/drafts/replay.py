"""Audit and rebuild pilot-only summaries without opening any label files or generating."""

import argparse
import csv
import math
import statistics as st
from io import StringIO

import diagnosis
from common import (
    MODELS,
    READERS,
    TASKS,
    TINY,
    N,
    digest,
    encode,
    json_read,
    put,
    records,
    sha,
    write_frozen,
)
from design import check_reference
from metrics import batch_summary, cases_for, feasibility, unsigned_statistics, work, workflow_costs
from pilot import validate
from roster import PUBLIC, ROOT, output, projected, readout
from seal import check
from size_and_choose import reference, verify_choice


def csv_export(path, rows):
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_frozen(path, buffer.getvalue())


def verify_tiny():
    check()
    obj = validate("tiny")
    if obj != json_read(PUBLIC / "tiny.json"):
        raise ValueError("Unverified technical data")
    brief = feasibility(obj)
    put(PUBLIC / "timing_48.json", brief)
    for task, res in brief.items():
        print(
            task,
            "48-stage; 21 requests per case before missingness/repairs",
            round(res["seconds_per_item"], 2),
            "s/item",
            res["completeness"],
        )
    diagnosis.require("tiny", json_read(PUBLIC / "tiny.json"))
    return brief


def resources():
    wall = []
    for path in sorted((ROOT / "runtime").glob("*.begin.json")):
        a = json_read(path)
        end = path.with_name(path.name.replace(".begin.", ".end."))
        status = "complete"
        if not end.is_file():
            interrupted = path.with_name(path.name.replace(".begin.", ".interrupted."))
            if not interrupted.is_file():
                raise ValueError("Missing receipt for an interrupted loop")
            stop = json_read(interrupted)
            assert stop["load_sha256"] == digest(path)
            assert all(digest(ROOT / k) == v for k, v in stop["batches"].items())
            status = "interrupted through last saved record"
            b = {
                "role": a["role"],
                "stage": a["stage"],
                "completed": stop["last_record_utc"],
                "duration_s": stop["elapsed_through_last_s"],
                "power": {"swapout_pages": stop["last_preflight_swapout_pages"]},
            }
        else:
            b = json_read(end)
        assert a["seal"] == check() and a["role"] == b["role"] and a["stage"] == b["stage"]
        wall.append(
            {
                "stage": a["stage"],
                "status": status,
                "role": a["role"],
                "loaded_utc": a["loaded"],
                "finished_utc": b["completed"],
                "load_s": a["device"]["load_s"],
                "runner_s": b["duration_s"],
                "system_swapout_pages_before": a["power"]["swapout_pages"],
                "system_swapout_pages_after": b["power"]["swapout_pages"],
            }
        )
    return wall


def incremental_metrics(tasks, choice):
    costs = []
    totals = []
    case_timing = []
    events = []
    role_rows = []
    repeats = []
    signature = {}
    shape = []
    all_stats = {}
    for task, items in tasks.items():
        planning = unsigned_statistics(items)
        masked = PUBLIC / (task + ".blind.jsonl")
        plan_obj = json_read(PUBLIC / "sizes.json")["results"][task]
        exact = check_reference(list(records(masked)), reference(masked))
        if plan_obj["plan"] != exact or any(planning[k] != v for k, v in exact.items()):
            raise ValueError("Sizing drift")
        for i, project in enumerate(records(masked)):
            if projected(task, i, inputs_by_task(items[i])) != project:
                raise ValueError("A released grid differs from its recorded calls")
        policy = workflow_costs(items, choice)
        costs.extend([dict(task=task, **p) for p in policy])
        for role in (*MODELS, "pooled"):
            role_rows.append(
                dict(task=task, role=role, **batch_summary([item[role] for item in items]))
            )
            repeats.append(readout(role, task, 0, True))
        batches = []
        for i, row in enumerate(items):
            line = {"task": task, "rank": i, "stage": "tiny" if i < TINY else "rest"}
            for r in (*MODELS, "pooled"):
                b = row[r]
                batches.append(b)
                line[r] = b["wall_s"]
                for repeat in (False, True) if not i else (False,):
                    f = output(r, task, i, repeat)
                    signature[str(f.relative_to(ROOT))] = digest(f)
                    rec = readout(r, task, i, True) if repeat else b
                    events.append(
                        {
                            "task": task,
                            "rank": i,
                            "role": r,
                            "repeat": repeat,
                            "model": rec["model"],
                            **work(rec),
                        }
                    )
                for k, c in b["calls"].items():
                    for idx, a in enumerate(c["attempts"]):
                        shape.append(
                            {
                                "task": task,
                                "rank": i,
                                "role": r,
                                "key": k,
                                "attempt": idx + 1,
                                "seed": a["seed"],
                                "input_tokens": a["input_tokens"],
                                "output_tokens": a["output_tokens"],
                                "input_hash": a["input_hash"],
                                "output_hash": sha(encode(a["output_ids"])),
                                "stop": a["eos"],
                                "format_valid": a["answer"] is not None,
                                "layout": c.get("layout") or "",
                                "delivered": c["vote"] is not None,
                                "cached_tokens": a["cached_tokens"],
                                "pad_steps": a.get("padded_steps", 0),
                                "latency_s": a["wall_s"],
                                "ttft_s": a["first_s"],
                            }
                        )
            line["total"] = sum(line[role] for role in (*MODELS, "pooled"))
            case_timing.append(line)
        totals.extend(batches)
        groups = plan_obj["size"]
        latency = [r["total"] for r in case_timing if r["task"] == task]
        summaries = batch_summary(batches)
        gross = summaries["requests"] + summaries["repairs"]
        costs_per_item = summaries["case_s"] / N
        n_short = math.floor(groups * planning["complete"] / N)
        agg = {
            "planning": planning,
            "measured": summaries,
            "median_s": st.median(latency),
            "p95_s": sorted(latency)[math.ceil(0.95 * N) - 1],
            "technical_s": st.fmean(latency[:TINY]),
            "expansion_s": st.fmean(latency[TINY:]),
            "seconds_per_item": costs_per_item,
            "fresh": groups,
            "fresh_calls": groups * 22,
            "calls_observed_rate": groups * gross / N,
            "complete_at_pilot_rate": n_short,
            "projected_hours": costs_per_item * groups / 3600,
            "projected_hours_retained_only": st.fmean(latency[TINY:]) * groups / 3600,
            "total_tokens_projected": groups
            * (summaries["generated"] + summaries["logical_input"])
            / N,
        }
        all_stats[task] = agg
    return (
        {"tasks": all_stats, "all": batch_summary(totals), "repeats": batch_summary(repeats)},
        {
            "call_trace": shape,
            "workflows": costs,
            "batches": events,
            "models": role_rows,
            "timing": case_timing,
            "stages": resources(),
        },
        signature,
    )


def inputs_by_task(case):
    return {"id": case["qwen"]["id"], "group": case["group"]}


def audit():
    verify_tiny()
    for name in ("rest", "pooled"):
        if validate(name) != json_read(PUBLIC / (name + ".json")):
            raise ValueError("Unverified calls")
    diagnosis.require("rest", json_read(PUBLIC / "rest.json"))
    choice = verify_choice()
    x = json_read(PUBLIC / "sizes.json")
    y = json_read(PUBLIC / "choice.json")
    access = json_read(ROOT / "label-access.json")
    if not (x["recorded_before_label_access"] <= access["opened"] <= y["selected_at"]):
        raise ValueError("Unexpected chronology")
    if x["stage"] != digest(PUBLIC / "rest.json") or access["sizes"] != digest(
        PUBLIC / "sizes.json"
    ):
        raise ValueError("Unexpected selection inputs")
    if access["blind_digest"] != digest(ROOT / "blind-panel.json"):
        raise ValueError("Unaided file changed")
    tasks = {t: cases_for(t) for t in TASKS}
    blind = {
        t: {row["qwen"]["id"]: [row[m]["calls"]["blind"]["vote"] for m in READERS] for row in items}
        for t, items in tasks.items()
    }
    if blind != json_read(ROOT / "blind-panel.json"):
        raise ValueError("Selection input contains more than unaided predictions")
    summary, tables, sigs = incremental_metrics(tasks, choice)
    present = {
        str(f.relative_to(ROOT))
        for k in ["predictions", "repeat"]
        for f in (ROOT / k).rglob("*.json")
    }
    if present != set(sigs):
        raise ValueError("Unexpected call artifacts")
    combined = summary["all"]
    seen = summary["repeats"]
    initial = sum(r["runner_s"] for r in tables["stages"])
    loading = sum(r["load_s"] for r in tables["stages"])
    if not initial or not loading:
        raise ValueError("No timing receipts")
    projected = sum(x["projected_hours"] for x in summary["tasks"].values())
    costs = {
        k: sum(x[k] for x in summary["tasks"].values())
        for k in ("fresh", "fresh_calls", "calls_observed_rate", "total_tokens_projected")
    }
    costs.update(
        hours_inference=projected,
        hours_with_pilot_overhead=projected
        * (initial + loading)
        / (combined["case_s"] + seen["case_s"]),
        hours_using_later_cases_only=sum(
            x["projected_hours_retained_only"] for x in summary["tasks"].values()
        ),
    )
    summary.update(
        freeze=check(),
        reader=choice,
        runtime_s=initial + loading,
        load_s=loading,
        total_measured_calls=sum(r["requests"] + r["repairs"] for r in (combined, seen)),
        planned=costs,
        run_digest=sha(encode(sigs)),
    )
    return summary, tables, sigs


def replay():
    summary, tables, sigs = audit()
    put(PUBLIC / "technical.json", summary)
    put(PUBLIC / "outputs.sha256.json", sigs)
    for k, rows in tables.items():
        csv_export(PUBLIC / (k + ".csv"), rows)
    print(
        "Verified",
        len(sigs),
        "batches, including repeats.",
        summary["total_measured_calls"],
        "measured calls",
    )
    print("Projected hours", round(summary["planned"]["hours_inference"], 2))
    from recount import run as direct_recount
    from report import render

    direct_recount()

    render(PUBLIC, summary, tables)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--technical", action="store_true")
    options = args.parse_args()
    if options.technical:
        verify_tiny()
    else:
        replay()
