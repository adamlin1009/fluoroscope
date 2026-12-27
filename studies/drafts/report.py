"""Render a feasibility note strictly from unsigned summaries and execution logs."""

from common import (
    HERE,
    MODELS,
    READERS,
    TASKS,
    TINY,
    N,
    digest,
    json_read,
    put,
    records,
    write_frozen,
)
from design import Z
from roster import COHORT, VERSION

TASK_NAMES = {"tabfact": "TabFact", "boolq": "BoolQ"}
NAMES = {
    "llama": "Llama",
    "mistral": "Mistral",
    "gemma": "Gemma",
    "qwen": "Qwen",
    "pooled": "Pooled",
}
WORKFLOWS = {
    "copy": "Copy one draft",
    "blind_single": "Selected reader, unaided",
    "blind_panel": "Unaided majority",
    "writer_vote": "Writer majority",
    "shared": "One draft, three readers",
    "pooled": "Three drafts, selected reader",
    "distributed": "Three drafts, three readers",
    "iid": "Three slots with replacement",
    "one_reader": "One random reader, three separate calls",
    "advice_pairs": "Both advice cells per reader",
}


def compact(values):
    return " / ".join(str(v) for v in values)


def diagnostic_rows(data, intake):
    """Flat aggregate rows are also portable as CSV. Keep denominators explicit."""
    out = []
    for task in TASKS:
        t = data["tasks"][task]
        p = t["planning"]
        m = t["measured"]
        u = p["pilot_rms_upper"] ** 2
        out.append(
            dict(
                task=task,
                eligible=intake["report"]["corpora"][task]["eligible_groups"],
                groups=p["groups"],
                writer_complete=p["complete_writer"],
                any_duplicate=p["any_identical_text"],
                triplicate=p["three_identical_text"],
                writer_verdict_disagreement=p["writer_disagreement"],
                complete=p["complete"],
                grids_with_layout=p["grids_with_layout"],
                grids_with_retry=p["grids_with_retry"],
                untouched=p["untouched_grids"],
                shift_with_retry=p["shift_with_retry"],
                shift_untouched=p["shift_untouched"],
                **{f"varying_{k}": v for k, v in enumerate(p["varying_readers"])},
                two_or_more=p["at_least_two"],
                aligned=p["aligned"],
                opposed=p["opposed"],
                **{f"stable_{k}": v for k, v in p["stable_readers"].items()},
                nonzero=p["nonzero_complete"],
                one_sixth=p["absolute_counts"][1],
                one_third=p["absolute_counts"][2],
                ceiling_pp=p["pilot_absolute_effect_ceiling_pp"],
                completion_width_pp=p["completion_width_pp"],
                signal_complete=p["complete_signals"],
                signal_two_or_more=p["at_least_two_signal_changes"],
                blind_invalid=p["blind_failures"],
                u=u,
                nominal_unrounded_n=Z**2 * u / 0.01**2,
                rounded_with_floor=p["requested_fresh_groups"],
                cap_binds=p["capped"],
                planned=t["fresh"],
                planned_at_pilot_rate=t["complete_at_pilot_rate"],
                mde_pp=p["approx_mde_pp_at_plan"],
                mde_with_missing_pp=p["approx_mde_pp_at_pilot_completeness"],
                requests=m["requests"],
                retries=m["repairs"],
                layout=m["layout_only"],
                invalid=m["failed"],
                input_tokens=m["logical_input"],
                output_tokens=m["generated"],
                seconds=t["seconds_per_item"],
                nominal_future_calls=t["fresh_calls"],
                projected_device_hours=t["projected_hours"],
            )
        )
    return out


def review_receipts(out, before):
    data = {}
    for phase in ("tiny", "rest"):
        stage = out / f"{phase}.json"
        if not json_read(stage)["review_required"]:
            continue
        p = out / f"{phase}.diagnosis.json"
        token = out / f"{phase}.technical-check.json"
        report = json_read(p)
        checks = json_read(token)
        assert digest(token) == report["format_check_sha256"]
        assert report["reviewed_at"] <= before
        assert checks["receipt_sha256"] == report["stage_sha256"] == digest(stage)
        assert sorted(f["raw_digest"] for f in report["failures"]) == sorted(
            f["raw_digest"] for f in checks["failures"] if f["role"] == "natural"
        )
        if "original_receipt" in report:
            first = out / f"{phase}.diagnosis.original.json"
            assert digest(first) == report["original_receipt"]
            assert sorted(v["raw_digest"] for v in json_read(first)["failures"]) == sorted(
                v["raw_digest"] for v in report["failures"]
            )
        data[phase] = {
            "file": p.name,
            "sha256": digest(p),
            "invalid_attempt_pairs": len(checks["failures"]),
            "invalid_natural": len(report["failures"]),
            "diagnosis": report["diagnosis"],
            "risk": report["risk"],
        }
    return data


def manifest(out, summary):
    """Reference both presizing commitments, then the single allowed control choice."""
    from roster import ROOT

    sizes = json_read(out / "sizes.json")
    choice = json_read(out / "choice.json")
    audit = json_read(ROOT / "label-access.json")
    tasks = {}
    for task in TASKS:
        row = sizes["results"][task]
        f = out / f"{task}.proposed.jsonl"
        assert (
            digest(f) == row["roster_checksum"] and summary["tasks"][task]["fresh"] == row["size"]
        )
        ids = {r["group"] for r in records(f)}
        links = [
            v
            for v in json_read(HERE / "source_links.json")
            if v["left"] in ids and v["right"] in ids
        ]
        tasks[task] = {
            "containment_sensitivity_links": links,
            "order": "use entire file in given order",
            "groups": row["size"],
            "file": f.name,
            "sha256": row["roster_checksum"],
            "reserve_sha256": digest(HERE / "rosters" / "future" / (task + ".jsonl")),
            "pilot_ballots_sha256": row["ballots_checksum"],
        }
    return {
        "status": "proposed only, no evaluation inference",
        "version": VERSION,
        "technical_reviews": review_receipts(out, sizes["recorded_before_label_access"]),
        "cohort": COHORT,
        "seal": summary["freeze"],
        "protocol_sha256": digest(HERE / "protocol.md"),
        "model_revisions_sha256": digest(HERE / "models.json"),
        "source_sha256": digest(HERE / "intake.json"),
        "dependencies_sha256": digest(HERE / "uv.lock"),
        "seed": 20261226,
        "primary": "tabfact",
        "transfer": "boolq",
        "both_required": True,
        "roster_locked_at": sizes["recorded_before_label_access"],
        "sizes_sha256": digest(out / "sizes.json"),
        "eligible_label_use": "unaided pilot selection only",
        "selection_opened_at": audit["opened"],
        "pooled_reader": choice["selected"],
        "selection_saved_at": choice["selected_at"],
        "choice_sha256": digest(out / "choice.json"),
        "tasks": tasks,
        "model_files_sha256": {r: digest(HERE / "checksums" / (r + ".json")) for r in MODELS},
    }


def table(headers, values):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [headers, ["---", *(["---:"] * (len(headers) - 1))], *values]
    )


def pilot_table(rows):
    def by(label, apply):
        return [label, *[apply(r) for r in rows]]

    return table(
        ["Feasibility metric", *TASK_NAMES.values()],
        [
            by("Eligible source groups", lambda r: f"{r['eligible']:,}"),
            by("Pilot groups", lambda r: r["groups"]),
            by("Complete writer triples", lambda r: r["writer_complete"]),
            by(
                "Any identical text / all identical",
                lambda r: compact([r["any_duplicate"], r["triplicate"]]),
            ),
            by("Writer verdicts disagree", lambda r: r["writer_verdict_disagreement"]),
            by("Complete 3 × 3 grids", lambda r: r["complete"]),
            by(
                "Any layout correction / model retry",
                lambda r: compact([r["grids_with_layout"], r["grids_with_retry"]]),
            ),
            by("No corrections or retries", lambda r: r["untouched"]),
            by("Nonzero shift among those untouched", lambda r: r["shift_untouched"]),
            by("Nonzero shift among grids with a retry", lambda r: r["shift_with_retry"]),
            by(
                "Changing readers, 0 / 1 / 2 / 3",
                lambda r: compact([r[f"varying_{k}"] for k in range(4)]),
            ),
            by("At least two readers change", lambda r: r["two_or_more"]),
            by("Exactly two, aligned / opposed", lambda r: compact([r["aligned"], r["opposed"]])),
            by(
                "Stable reader, Llama / Gemma / Mistral",
                lambda r: compact([r["stable_" + n] for n in READERS]),
            ),
            by("Can change the probability of a majority", lambda r: r["nonzero"]),
            by("Absolute change, 1/6 / 1/3", lambda r: compact([r["one_sixth"], r["one_third"]])),
            by("Conservative pilot ceiling (pp)", lambda r: f"{r['ceiling_pp']:.3f}"),
            by("Missing-vote completion width (pp)", lambda r: f"{r['completion_width_pp']:.3f}"),
            by("Complete six-cell advice sets", lambda r: r["signal_complete"]),
            by("At least two respond to verdict-only advice", lambda r: r["signal_two_or_more"]),
            by(f"Invalid unaided calls out of {3 * N}", lambda r: r["blind_invalid"]),
        ],
    )


def plan_table(rows):
    return table(
        [
            "Corpus",
            "Upper moment",
            "Raw n",
            "Rounded with floor",
            "Fresh n",
            "Detectable pp",
            "At pilot completeness",
            "Nominal calls",
            "Device hours",
        ],
        [
            [
                TASK_NAMES[r["task"]],
                f"{r['u']:.6f}",
                f"{r['nominal_unrounded_n']:.1f}",
                f"{r['rounded_with_floor']:,}",
                f"{r['planned']:,}",
                f"{r['mde_pp']:.3f}",
                f"{r['mde_with_missing_pp']:.3f} pp ({r['planned_at_pilot_rate']:,})",
                f"{r['nominal_future_calls']:,}",
                f"{r['projected_device_hours']:.2f}",
            ]
            for r in rows
        ],
    )


def workflow_table(rows, task):
    return table(
        [
            "Workflow",
            "Nominal",
            "Calls¹",
            "Model retries",
            "Layout fixes",
            "Input",
            "Output",
            "Trace s",
            "Trace cases/min",
            "Deferred",
        ],
        [
            [
                WORKFLOWS[r["policy"]],
                r["nominal"],
                f"{r['attempts']:.3f}",
                f"{r['retries']:.3f}",
                f"{r['layout_only']:.3f}",
                f"{r['prompt']:.1f}",
                f"{r['completion']:.1f}",
                f"{r['trace_seconds']:.2f}",
                f"{r['trace_cases_per_min']:.2f}",
                f"{100 * r['defers']:.2f}%",
            ]
            for r in rows
            if r["task"] == task
        ],
    )


def capacity_line(row):
    name = TASK_NAMES[row["task"]]
    c = row["ceiling_pp"]
    start = f"{name} has {row['nonzero']} potentially consequential grids out of {row['complete']} complete ones."
    if c < 1:
        return (
            start
            + " A full point is arithmetically impossible on these particular pilot grids, even allowing either sign on each item and the most favorable binary completions."
        )
    return (
        start
        + f" Reaching one point here would require at least {100 / c:.1f}% of the conservative ceiling after gains and losses cancel."
    )


def runtime_table(stats):
    return table(
        [
            "Stage",
            "Base calls",
            "Retries",
            "Layout fixes",
            "Invalid",
            "Input tokens",
            "Generated",
            "Output tok/s",
            "s / case",
            "Peak GiB",
        ],
        [
            [
                TASK_NAMES[r["task"]] + " · " + NAMES[r["role"]],
                r["requests"],
                r["repairs"],
                r["layout_only"],
                r["failed"],
                f"{r['logical_input']:,}",
                f"{r['generated']:,}",
                f"{r['output_tokens_per_second']:.1f}",
                f"{r['avg_seconds_per_case']:.2f}",
                f"{r['metal_peak_gib']:.2f}",
            ]
            for r in stats
        ],
    )


def note(data, tables, rows, lock, history):
    all_ = data["all"]
    repeated = data["repeats"]
    plan = data["planned"]
    reader = NAMES[data["reader"]]
    timings = table(
        ["Corpus", "First 24, s", "Next 168, s", "All, s", "Median, s", "95th pct, s"],
        [
            [
                TASK_NAMES[t],
                *[
                    f"{x[k]:.2f}"
                    for k in ["technical_s", "expansion_s", "seconds_per_item", "median_s", "p95_s"]
                ],
            ]
            for t in TASKS
            for x in [data["tasks"][t]]
        ],
    )
    changes = sum(
        z["system_swapout_pages_after"] - z["system_swapout_pages_before"] for z in tables["stages"]
    )
    cap_text = ", ".join(TASK_NAMES[r["task"]] for r in rows if r["cap_binds"]) or "neither corpus"
    overlap = ", ".join(
        TASK_NAMES[t]
        + " "
        + str(len(lock.get("tasks", {}).get(t, {}).get("containment_sensitivity_links", [])))
        for t in TASKS
    )
    from opportunity import describe

    extra = describe(tables["opportunity"]) if "opportunity" in tables else ""
    review_text = "\n\n".join(
        f"**[{label} review]({event['file']})** — {event['diagnosis']} {event['risk']}"
        for phase, label in [("tiny", "48-case"), ("rest", "384-case")]
        if (event := lock.get("technical_reviews", {}).get(phase))
    )
    return f"""# When three reviewers read the same draft

**Pilot feasibility report · {VERSION} · {2 * N} groups · local inference only**

The two evaluation rosters have been fixed for review. No main-set generation has run. The only pilot labels used after intake selected **{reader}** from the three unaided readers. No pilot accuracy difference, directional comparison or advice-accuracy simulation was computed.

## What could change?

Each case has three stochastic Qwen drafts and three readers. Sharing averages the three same-column panels. Distribution averages the six one-to-one assignments. Every reader encounters every draft equally often in these averages. A change in expected majority agreement can only come from the way votes co-occur. The underlying table or passage remains available to every reader.

{pilot_table(rows)}

Exact text comparisons include punctuation and case after outer whitespace removal and any recorded repair. Writer summaries require three valid drafts. Correction counts use the three writers and nine natural reviews in each complete grid. Both correction types can occur on the same grid. Untouched grids may represent easier cases. Responsiveness requires the corresponding complete grid. A reader changes if its verdict differs across slots. For exactly two varying readers, alignment means positive covariance across the three slots. The stable reader counts are in fixed roster order. The controlled check compares each reader's responses to bare NO and YES advice, regardless of natural draft agreement.

{" ".join(capacity_line(r) for r in rows)}

These are feasibility statements about the sampled votes. An absolute ceiling is the average magnitude of the paired changes, with the largest feasible magnitude used at any incomplete grid. It neither establishes a gain nor bounds performance on new cases. Agreement between a majority and the reference could improve or deteriorate. Even identical drafts contribute to the denominator.

The additional missing-vote width is the difference between the largest and smallest attainable contrast over all binary fills, holding observed cells and unknown reference labels fixed. Exchanging reference directions leaves each item's width unchanged. This exploratory quantity measures potential sensitivity to missing votes on the pilot alone. It does not quantify uncertainty from sampling new cases.

{review_text}

{extra}

## A proposed evaluation, still sealed

{plan_table(rows)}

The locked calculation uses the largest squared paired change over completions at each group. It adds a one-sided Hoeffding allowance of √(log(20)/(2m))/9 to the mean and caps the result at 1/9. Multiply that upper moment by (z(0.975) + z(0.80))² / 0.01² to size for 80% nominal power at two-sided 5%. Round up by hundreds, with a floor of 1,200 and a cap of 4,000 per task. The cap binds for {cap_text}. The last precision column rounds retained groups down at the pilot's completeness rate. This is approximate planning under independent group sampling. Correlated sources, rare changes, distribution shifts and selective missingness can make the approximation unreliable.

The [original planner](../../reference/fluoroscope_drafts.py) and an [independent algebraic recount](../../design.py) agree. The [size receipt](sizes.json) predates the unaided selection. The [proposed lock](manifest.json) points to separate [TabFact](tabfact.proposed.jsonl) and [BoolQ](boolq.proposed.jsonl) manifests. Together they contain {plan["fresh"]:,} fresh groups. Selection used equal weights for the two corpora, invalid votes counted as errors and roster-order tie breaking. Any reported agreement for the selected reader on the same pilot would be optimistic.

## What the Mac measured

{runtime_table(tables["models"])}

{timings}

The collection used {all_["requests"]:,} first attempts out of {2 * N * 22:,} nominal pilot calls, {all_["repairs"]:,} model retries and {all_["layout_only"]:,} deterministic layout edits. The latter consume no extra model calls. {all_["failed"]} attempted calls ended invalid, and {2 * N * 22 - all_["requests"]} calls were skipped. {repeated["requests"]:,} additional repeat requests and {repeated["repairs"]} repeat retries matched the original token IDs exactly. Total retained-run model executions including repeats were **{data["total_measured_calls"]:,}**.

Measured, excluding repeats, there were {all_["logical_input"]:,} logical input tokens, {all_["unique_input"]:,} input tokens after prompt-prefix reuse, and {all_["generated"]:,} generated tokens including stop tokens. Another {all_["padded"]:,} greedy batch slots were padding after a row finished. Generation batches took {all_["case_s"] / 3600:.2f} device-hours, averaging {all_["calls_per_second"]:.2f} model attempts/s and {all_["output_tokens_per_second"]:.1f} generated tokens/s. The model loops with repeats, per-case checks, loading and weight verification took {data["runtime_s"] / 3600:.2f} hours. This excludes process startup, fixture runs, the retired check, conversion and pauses. An AC interruption in the first 48 cases is counted through the last saved record, and resumed model loads count toward the measured total. Peak Metal allocation reached {max(all_["metal_peak_gib"], repeated["metal_peak_gib"]):.2f} GiB. System-wide swapouts changed by {changes:,} pages during the recorded model loops.

**Projection for the proposed rosters.** {plan["fresh_calls"]:,} nominal calls, about {plan["calls_observed_rate"]:,.0f} attempts at pilot retry and skip rates and {plan["total_tokens_projected"] / 1e6:.2f} million logical input plus output tokens. At the same serial model schedule, estimate {plan["hours_inference"]:.2f} device-hours from all retained cases or {plan["hours_using_later_cases_only"]:.2f} from ranks after the short check. Applying the observed model-loop overhead fraction gives {plan["hours_with_pilot_overhead"]:.2f} hours. The latter scales even fixed overhead, so it is a scheduling scenario. These use the same pinned weights, caches and machine, with no allowance for charging interruptions, other workloads or unexpected failures.

## Accounting for each workflow

### TabFact

{workflow_table(tables["workflows"], "tabfact")}

### BoolQ

{workflow_table(tables["workflows"], "boolq")}

¹ Averages over uniform policy assignments and all cases. Calls include actual retries and exclude skipped calls. Input and output columns are logical token counts per item, including retries. The replacement comparison draws from a precomputed three-draft bank. The one-reader control averages the three possible readers. The advice row covers collection of the six experimental cells. Any unavailable required response causes deferral.

The **trace** columns reconstruct elapsed time for selected calls. Count one measured shared prefill per selected model, add serial writer and retry time and the latest selected stop within each parallel reader batch, then sum models. Other rows were still present in those batches. Standalone policy latency and throughput have not been benchmarked. Only the collection-stage timings above are direct measurements. Four calls do not imply equal latency, token volume or price.

## Boundaries and audit

{history}

- [Direct enumeration](independent.json) checks the magnitude and frequency of changes against a second implementation. The [anonymous counts](anonymous_counts.json) preserve these unsigned quantities across every completion. The public checker recalculates them without identities or reference labels. [Environment and stage records](environment.json) identify the execution platform and libraries.
- [Source eligibility](../../intake.json), [model revisions](../../models.json), [weight hashes](../../checksums), [input budgets](../../context.json) and [protocol](../../protocol.md) describe the sample and limits. Training-pool overlap with model pretraining is possible. Near-duplicate grouping and title matching can leave unobserved dependence. The [all-pairs audit](../../source_check.json) refers to the full banks. The proposed manifests contain these counts of flagged pairs under the alternative overlap denominator — {overlap}. The proposed lock carries their group IDs for a later cluster sensitivity check.
- A controlled finding about advice reuse would leave open the effects of independently collected evidence, different model families, free-form discussion, larger panels and other tasks. The [technical log](../../log.md) includes failures, AI assistance and decisions.
- The [case timings](timing.csv), [workflows](workflows.csv), [aggregate measurements](technical.json) and [stage records](stages.csv) are derived from preserved, checksummed private outputs. Per-call traces and vote matrices stay local. The [pilot-only replay](../../README.md) requires no reference files or generation. The [public check](../../public_review.py) verifies the published arithmetic and reproduces the figures from aggregates.
- The proposed evaluation roster lock was recorded at {lock["roster_locked_at"]}. Selection opened at {lock["selection_opened_at"]}. The pre-inference seal is `{data["freeze"]}`. This is a local commitment. A later full experiment requires a separate decision.
"""


def retired():
    from history import verify

    notes = []
    for p in sorted((HERE / "results").glob("v*/quarantine.json")):
        v = p.parent.name
        verify(v)
        q = json_read(p)
        c = json_read(p.with_name("timing_48.json"))
        batches = [q["repeated"], *[item["all"] for item in c.values()]]
        total = sum(x["requests"] + x["repairs"] for x in batches)
        seconds = sum(x["case_s"] for x in batches)
        failures = compact([c[t]["completeness"]["incomplete"] for t in TASKS])
        notes.append(
            f"The [retired {v} check](../{v}/quarantine.json) involved {2 * TINY} separate cases, {total:,} model executions including repeats and {seconds / 60:.2f} active minutes. Incomplete grids (TabFact / BoolQ) were {failures}. Those groups and their whole pilot block remain quarantined. [Archived code](../../frozen/{v}.code.zip) and the original receipts remain available."
        )
    return "\n\n".join(notes)


def render(out, data, tables):
    from figures import draw
    from replay import csv_export

    intake = json_read(HERE / "intake.json")
    rows = diagnostic_rows(data, intake)
    csv_export(out / "feasibility.csv", rows)
    from roster import ROOT

    runs = {}
    for f in sorted((ROOT / "runtime").glob("*.begin.json")):
        device = json_read(f)["device"]
        role = device["model"]
        info = {k: device[k] for k in ("device", "libs", "python", "stop", "system")}
        if role in runs and runs[role] != info:
            raise ValueError("Execution environment changed")
        runs[role] = info
    put(out / "environment.json", runs)
    from opportunity import flow_rows
    from opportunity import run as count_events

    tables["opportunity"] = count_events()
    csv_export(out / "opportunity.csv", flow_rows(tables["opportunity"]))
    lock = manifest(out, data)
    put(out / "manifest.json", lock)
    history = retired()
    write_frozen(out / "PILOT.md", note(data, tables, rows, lock, history))
    draw(out, data, tables, rows, lock)
