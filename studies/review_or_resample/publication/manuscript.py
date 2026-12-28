"""Generate numerical exhibits for LaTeX from verified aggregate files."""

from collections import Counter
import csv

from .evidence import FIVE, NEW, TASK, V, WRITER, point, number, interval, scale


def cell(value, d=2, mult=1, signed=False):
    v = point(value)
    return number(None if v is None else v * mult, d, signed)


def pm(x, d=2):
    return cell(x, d, 1, True)


def replace(text):
    return str(text).replace("−", r"\ensuremath{-}").replace("—", r"\textemdash{}")


def table(root, key, caption, heads, rows, note="", place="ht", align=None, size="small"):
    cols = align or ("l" + "r" * (len(heads) - 1))

    def row(fields):
        if len(fields) != len(heads):
            raise ValueError("Ragged table " + key)
        return " & ".join(replace(v) for v in fields) + r" \\"

    lines = [
        r"\begin{table}[" + place + r"]\centering",
        r"\caption{" + caption + r"}\label{tab:" + key + "}",
        "\\" + size,
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + cols + "@{}}",
        r"\toprule",
        row(heads),
        r"\midrule",
    ]
    lines.extend(row(v) if v is not None else r"\midrule" for v in rows)
    lines += [r"\bottomrule", r"\end{tabular*}"]
    if note:
        lines.append(r"\note{" + note + "}")
    lines.append(r"\end{table}")
    (root / (key + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def actions(e, path):
    from .replication import display

    names = {
        "writer3": "Splits $-$ keep three",
        "random": "Splits $-$ random",
        "always_review": "Splits $-$ always",
        "distributed_minus_shared": "Distributed $-$ shared",
    }
    prior = []
    for task, key, n, m, old, new in display(e):
        if key == "writer3" and prior:
            prior.append(None)
        prior.append(
            [
                TASK[task] if key == "writer3" else "",
                names[key],
                f"{n:,}",
                interval(old),
                f"{m:,}",
                interval(new),
            ]
        )
    table(
        path,
        "replication",
        r"Repeating the original Qwen comparisons. Change in correct yield (points) on two disjoint sets of groups. The new study uses slots 1--3 only. No pooling.",
        ["Task", "Comparison", "Earlier $n$", "Development", "New $n$", "Replication"],
        prior,
        note=r"Splits means review on valid disagreement. The first three rows per task include all inputs. The last requires complete three-by-three grids. Earlier intervals use 5,000 paired source draws, new intervals 10,000. Input eligibility, batching and context constraints can differ.",
        size="footnotesize",
    )
    rows = []
    x = e.panel()
    for k, label in [
        ("writer3", "Keep original three"),
        ("review", "Review on split"),
        ("sample6", "Six votes on split"),
        ("stop5", "Early stopping"),
        ("fresh_panel", "Unaided on split"),
        ("fresh_gemma", "Gemma on split"),
        ("one_expert", "Phi on split"),
        ("random", "Random review"),
        ("always_review", "Review all valid"),
        ("always_shared", "One shared draft"),
        ("panel_alone", "Panel alone"),
        ("gemma_alone", "Gemma alone"),
        ("expert_alone", "Phi alone"),
        ("writer1", "One writer draw"),
    ]:
        if k == "panel_alone":
            rows.append(None)
        pol = x["policies"][k]
        cost = e.work()["policies"][k]
        rows.append(
            [
                label,
                *[cell(pol[m], 1, 10) for m in ("correct", "wrong", "defer")],
                cell(pol["conditional_accuracy"]),
                cell(cost["calls"]),
                cell(cost["tokens"], 0),
                cell(cost["usd"], 4, 1000),
            ]
        )
    table(
        path,
        "actions",
        r"Decisions per 1,000 inputs on five tasks. Correct, wrong and deferred use the full denominator. Acc.\ is percent correct among issued decisions. Work includes retries. One shared draft uses one draw and three reviews. The last four rows use no advice.",
        ["Policy", "Correct", "Wrong", "Defer", "Acc.", "Calls", "Tokens", "USD/1k"],
        rows,
        "Calls and tokens are means per input. Estimates weight writers and tasks equally. The dollar scenario uses amortized measured inference time. Rounding can affect sums.",
        size="footnotesize",
    )
    rows = []
    for w, writer in (("qwen", "Qwen"), ("olmo", "OLMo")):
        if w == "olmo":
            rows.append(None)
        for t in FIVE:
            block = e.panel(t, w)
            n = block["counts"]
            sign = n["contrasts"]["sample6"]
            rows.append(
                [
                    writer,
                    TASK[t],
                    f"{n['sources']:,}",
                    n["sources_any_split"],
                    cell(block["rates"]["trigger"]),
                    sign["positive_sources"],
                    sign["negative_sources"],
                    interval(block["split_conditional"]["review_minus_sample"], 1),
                ]
            )
    table(
        path,
        "support",
        r"Support for the split-trigger comparison. Any counts sources with a split among the 20 starts. Split is the percentage of all starts that trigger. Signs count sources with positive or negative net differences. The last column conditions on triggering.",
        ["Writer", "Task", "Groups", "Any", "Split", r"$+$", r"$-$", "Conditional pp"],
        rows,
        align="llrrrrrr",
        size="footnotesize",
    )
    rows = []
    for tag, block in e.decomposition().items():
        label = {
            "review_minus_sample6": "Review $-$ sampling",
            "fresh_panel_minus_sample6": "Unaided $-$ sampling",
            "review_minus_fresh_panel": "Review $-$ unaided",
        }.get(tag)
        if label:
            rows.append(
                [
                    label,
                    *[
                        interval(block[m], 2)
                        for m in ("both_issued", "left_only", "right_only", "net")
                    ],
                ]
            )
    table(
        path,
        "issuance",
        r"Accounting for coverage. Each entry is a signed contribution in points of correct yield per original input. Both means that both methods answered. If only the second answered, its correct decisions enter with negative sign.",
        ["Comparison", "Both", "First only", "Second only", "Total"],
        rows,
        size="footnotesize",
    )
    rows = []
    for c, label in [
        ("five_task", "Five tasks"),
        ("original_pair", "Original two"),
        ("new_three", "New three"),
        *[(t, TASK[t]) for t in FIVE],
    ]:
        base = e.panel(c)
        if c == "tabfact":
            rows.append(None)
        rows.append(
            [
                label,
                interval(e.x1(c)),
                interval(e.x1(c, bank="first3")),
                interval(e.x1(c, bank="recovered")),
                pm(base["bounds"]["sample6"]["lower"]),
                pm(base["bounds"]["sample6"]["upper"]),
            ]
        )
    table(
        path,
        "interface",
        r"Review minus six samples in points, averaging both writers. The first start fixes the first three slots. Recovery retains writer failures. Last two columns are the prespecified bounds for missing reader and additional writer votes. They exclude sampling uncertainty.",
        ["Suite", "Natural", "First start", "Recovery", "Min", "Max"],
        rows,
        size="footnotesize",
    )
    rows = []
    for tag, label in (("split", "Split"), ("unanimous", "Unanimous")):
        for w, writer in (("qwen", "Qwen"), ("olmo", "OLMo")):
            x = e.panel(writer=w)["transitions"][tag]["per_input"]
            rows.append(
                [
                    writer,
                    label,
                    *[
                        cell(x[k], 2, 10)
                        for k in ("rescued", "spoiled", "correct_deferred", "wrong_deferred")
                    ],
                    interval(scale(x["net"], 10), 2),
                ]
            )
    table(
        path,
        "flows",
        r"Review instead of keeping the starting majority. Expected changes per 1,000 original inputs from each vote stratum, across all 20 starting triples. $C$ and $W$ in the last two transition columns denote originally correct and wrong.",
        [
            "Writer",
            "Start",
            "Corrected",
            "Spoiled",
            r"$C\to$ defer",
            r"$W\to$ defer",
            "Net correct",
        ],
        rows,
        size="footnotesize",
        align="llrrrrr",
    )


def allocation_table(e, path):
    """Express the same primary contrast in two ways for every transfer task."""
    from .evidence import close

    rows = []
    for task in (*NEW, "new"):
        if task == "new":
            rows.append(None)
        cell_data = e.route(task)
        metrics = cell_data["operating_10"]["value_minus_risk"]
        columns = ["detected", "panel_wrong", "panel_defer", "net"]
        captured, wrong, deferred, gain = (point(metrics[k]) for k in columns)
        close(captured - wrong - deferred, gain, "Difference of targeted failures")
        close(
            gain * 100, cell_data["contrasts_pp"]["10"]["value_minus_risk"][0], "Allocation units"
        )
        close(
            gain,
            point(metrics["corrected"]) - point(metrics["spoiled"]) - point(metrics["lost"]),
            "Transitions",
        )
        rows.append(
            [
                TASK.get(task, "Equal mean"),
                *[interval(scale(metrics[k], 1000), 2) for k in columns],
            ]
        )
    table(
        path,
        "allocation",
        r"Value minus risk at the 10\% quota per 1,000 original OLMo inputs. Writer errors are those sent to review. Subtract the differences in wrong and deferred panel answers to obtain the net difference in correct yield.",
        ["Task", "Writer errors", "Panel wrong", "Panel defers", "Net correct"],
        rows,
        size="footnotesize",
        note=r"All entries are signed counts per 1,000, including their paired 95\% limits. Only point estimates add, up to rounding. A rule can send more errors to review but also incur more review failures.",
    )


def rankers(e, path):
    allocation_table(e, path)
    r = e.route()
    rows = []
    for label, meth in [
        ("Random", "random"),
        ("Split first", "disagreement"),
        ("Low log confidence", "confidence"),
        ("Writer risk", "risk"),
        ("Review value", "value"),
    ]:
        a = r["absolute"]["10"]
        rows.append(
            [
                label,
                *[cell(a[meth + "_" + k], 1, 1000) for k in ("correct", "wrong", "defer")],
                interval(r["gain_pp"]["10"][meth]),
                cell(a[meth + "_usd"], 4, 1000),
                interval(r["normalized_area_gain_pp"][meth]),
            ]
        )
    value = r["operating_10"]["value"]
    base = value["defer"][0] - value["panel_defer"][0]
    table(
        path,
        "quota",
        r"OLMo on the three new tasks. The middle columns count decisions per 1,000 inputs at 10\% review. Gain compares with stopping at that capacity. Area is mean gain over the common modeled dollar span. Both use percentage points.",
        ["Ranking", "Correct", "Wrong", "Defer", "Gain", "USD/1k", "Area"],
        rows,
        note=(
            "All rates weight tasks equally. Counts in the text pool cases. "
            f"Of 1,000 inputs, {base * 1000:.2f} defer immediately. "
            f"Value ranking adds {value['panel_defer'][0] * 1000:.2f} through missing reader votes."
        ),
        size="footnotesize",
    )
    rows = []
    for label, tag in (
        ("Full ridge", ""),
        ("Votes only", "_votes"),
        ("No vote features", "_no_vote"),
        ("No LSA", "_no_semantic"),
        ("No task input", "_no_source"),
        ("Task alone", "_question"),
        ("Boosting", "_boost"),
        ("Same penalty", "common"),
    ):
        x = "value" + tag if tag != "common" else "value_raw"
        y = "risk" + tag if tag != "common" else "risk_same_penalty"
        g = r["gain_pp"]["10"]
        delta = r["contrasts_pp"]["10"].get(x + "_minus_" + y)
        rows.append(
            [
                label,
                interval(g[x]),
                interval(g[y]),
                interval(delta) if delta else pm(point(g[x]) - point(g[y])),
            ]
        )
    table(
        path,
        "ablations",
        r"Paired models on OLMo and the three new tasks at 10\%. Both gains are over stopping in points. Differences without limits have no registered paired interval. Same penalty uses raw ridge scores and the value penalty for both targets.",
        ["Feature set or fit", "Value gain", "Risk gain", "Value $-$ risk"],
        rows,
        size="footnotesize",
    )
    rows = []
    a = r["actions_10_pp"]
    for tag, label in [
        ("review", "Review"),
        ("blind", "Unaided panel"),
        ("shared", "Shared draft"),
        ("sample6", "Sample six"),
        ("stop5", "Early stopping"),
        ("adasc", "Adaptive sampling"),
        ("solo", "Phi"),
        ("recovered", "Reader recovery"),
    ]:
        if tag == "review":
            rows.append(
                [
                    label,
                    interval(r["gain_pp"]["10"]["value"]),
                    interval(r["gain_pp"]["10"]["risk"]),
                    interval(e.v1()),
                ]
            )
        else:
            rows.append(
                [
                    label,
                    *[
                        interval(a[tag + "_" + suffix])
                        for suffix in ("value", "risk", "value_minus_risk")
                    ],
                ]
            )
    table(
        path,
        "alternative",
        r"Hold each ranking and the 10\% quota fixed, then change the action. Gains compare with keeping the original majority in points. Policies can require different numbers of calls.",
        ["Intervention", "Value gain", "Risk gain", "Value $-$ risk"],
        rows,
        size="footnotesize",
    )
    rows = []
    for t in NEW:
        n = e.route(t)
        stats = n["targeting"]
        for k in ("risk", "value"):
            chosen = e.raw["diagnostics"]["boundary"][t][k]
            rows.append(
                [
                    TASK[t] if k == "risk" else "",
                    "Risk" if k == "risk" else "Value",
                    chosen["eligible"],
                    chosen["distinct"],
                    chosen.get("above", 0),
                    chosen.get("at", 0),
                    cell(chosen.get("fraction"), 3),
                    cell(stats["expected_only_value"], 1) if k == "risk" else "",
                    stats["net_nonzero_groups"] if k == "risk" else "",
                ]
            )
    table(
        path,
        "boundaries",
        r"OLMo selection at 10\%. Counts of distinct scores, cases strictly above and tied at the last accepted score and the inclusion probability at that score. Moved is the sum of positive differences in inclusion probabilities. Active counts sources contributing a nonzero net difference.",
        ["Task", "Ranker", "Valid", "Scores", "Above", "Tied", "Prob.", "Moved", "Active"],
        rows,
        size="footnotesize",
        align="llrrrrrrr",
    )


def science(e, path):
    rows = []
    for tag, label in (
        ("frozen", "Fixed draft"),
        ("blind", "Unaided"),
        ("recovered", "Draft recovery"),
        ("blind_recovered", "Unaided recovery"),
    ):
        s = e.raw["swaps"][tag]
        rows.append(
            [
                label,
                *[
                    cell(s[k], 2, 100)
                    for k in (
                        "coverage",
                        "flip_changes",
                        "sham_changes",
                        "flip_correct_changes",
                        "sham_correct_changes",
                    )
                ],
                interval(scale(s["all_three_correct"], 100), 2, False),
            ]
        )
    table(
        path,
        "worlds",
        r"Matched synthetic groups. Percent of all groups with all verdicts issued (Cov.), a changed majority on the truth reversal (Rev.) or preserving edit (Keep), and a change to a correct verdict on each. Final column requires three correct answers.",
        ["Panel", "Cov.", "Rev.", "Keep", "Rev. right", "Keep right", "All three right"],
        rows,
        size="footnotesize",
    )
    data = V / "predictor" / "validation"

    def read(p):
        with p.open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    checks = {
        (v["validation"], v["corpus"], v["score"]): float(v["gain_per_input"]) * 100
        for v in read(data / "routing.csv")
        if v["stratum"] == "all"
    }
    rows = []
    for tag, label in (
        ("random", "Random"),
        ("risk", "Writer risk"),
        ("value", "Review value"),
        ("risk_votes", "Risk, votes"),
        ("value_votes", "Value, votes"),
        ("risk_boost", "Risk, boosted"),
        ("value_boost", "Value, boosted"),
    ):
        rows.append(
            [
                label,
                *[
                    pm(checks[validation, c, tag], 3)
                    for validation in ("nested", "transfer")
                    for c in ("tabfact", "boolq")
                ],
            ]
        )
    table(
        path,
        "development",
        r"Development yield over stopping at 10\% of valid triples. Percentage points of all inputs. Nested columns pool out-of-fold predictions. Transfer columns use the other task for supervised fitting. Only the original writer appears.",
        ["Rule", "Nested tables", "Nested passages", "To tables", "To passages"],
        rows,
    )
    h = V / "whitebox" / "results"
    gains = {
        r["contrast"]: r
        for r in read(h / "gain.csv")
        if r["corpus"] == "mean" and r["stratum"] == "unanimous"
    }
    rows = []
    for tag, label in (
        ("confidence_vs_text", "Confidence vs. text"),
        ("final_vs_confidence", "Final state vs. confidence"),
        ("final_vs_prompt", "Final vs. prompt state"),
        ("geometry_vs_confidence", "Geometry vs. confidence"),
        ("joint_vs_final", "Joint vs. final state"),
    ):
        r = gains[tag]
        rows.append([label, *[pm(float(r[k]), 5) for k in ("mean", "low", "high")]])
    table(
        path,
        "internals",
        r"Held-out unanimous cases within development. Equal-task Brier loss reductions. Positive values favor the first readout. The confidence features augment text. Final and prompt-state readouts both include text and confidence.",
        ["Comparison", "Reduction", "Lower", "Upper"],
        rows,
    )
    rows = []
    layouts = {}
    for name, entry in sorted(e.raw["technical"]["work"].items()):
        job = entry["book"]
        charges = Counter()
        for data in entry["by_task"].values():
            charges.update(data)
        if name in ("evaluation_olmo", "evaluation_qwen"):
            layouts[name] = f"{charges['layout']:,} of {charges['chains']:,}"
        seconds = sum(job["elapsed"].values())
        total = sum(job["attempts"].values())
        if charges["calls"] != total:
            raise ValueError("Work count differs from phase totals")
        model = name.split("_")[1]
        rows.append(
            [
                WRITER.get(model, model.capitalize())
                + (" probe" if name.startswith("probe_") else ""),
                f"{job['attempts'].get('first', 0):,}",
                f"{job['attempts'].get('retry', 0):,}",
                f"{job['attempts'].get('forced0', 0) + job['attempts'].get('forced1', 0):,}",
                f"{total:,}",
                cell(seconds, 1),
                cell(total / seconds, 1),
                cell(job["hot_usd"], 3),
            ]
        )
    table(
        path,
        "waves",
        r"Acquisition work for the sealed blocks. Initial, retry and constrained calls count dispatched generations. Seconds include generation waves only. Throughput is attempts per wave second. The last column uses requested GPU and host rates.",
        ["Job", "Initial", "Retry", "Constrained", "Total", "Seconds", "Rate", "USD"],
        rows,
        note=(
            f"The layout rule recovered an existing verdict on {layouts['evaluation_olmo']} "
            f"initial OLMo responses and {layouts['evaluation_qwen']} Qwen responses. "
            "These counts include synthetic groups and exclude the instruction probes."
        ),
        size="footnotesize",
    )


def loss_table(e, path):
    from .evidence import load_file
    from .loss import CHANNELS, ENDS, OUT, SINGLES, WRITERS, validate

    report = validate(e, load_file(OUT))
    rows = []
    for channel, channel_label in zip(CHANNELS, ("Natural", "Recovery"), strict=True):
        if rows:
            rows.append(None)
        for name in SINGLES:
            cells = [
                report["curves"][f"{writer}/{channel}/{name}/{end}"]["joint"]
                for writer in WRITERS
                for end in ENDS
            ]
            rows.append(
                [channel_label, name.capitalize()]
                + [pm(v) for v in cells]
                + [pm(min(v[1] for v in cells[-2:]), 3)]
            )
    table(
        path,
        "singles",
        r"Exploratory loss reduction per 100 inputs when one unaided reader replaces review on splits. Each pair reports errors avoided (E) and correct answers added (C). The last column is the smaller joint lower endpoint for the equal-writer mean.",
        ["Channel", "Reader", "Qwen E", "C", "OLMo E", "C", "Mean E", "C", "Lower"],
        rows,
        r"Use E for a costless deferral, C when a deferral costs as much as an error, or interpolate for an intermediate cost. Positive values favor the single reader. Recovery changes how missing reader verdicts are handled.",
        align="llrrrrrrr",
        size="footnotesize",
    )


def manuscript(e, path, table_dir):
    from .technical import availability

    cells = {(r["task"], r["writer"]): r for r in availability(e.raw["technical"])}
    rows = []
    for task in (*FIVE, "stints"):
        for w in ("qwen", "olmo"):
            r = cells[task, w]
            fields = (
                "inputs",
                "eligible",
                "writer_incomplete_6",
                "reader_only_6",
                "complete_6",
                "valid_single_text_6",
                "valid_all_distinct_6",
            )
            rows.append([TASK[task], WRITER[w], *(f"{r[k]:,}" for k in fields)])
    table(
        path,
        "availability",
        r"Availability and diversity by input. Eligible requires three valid initial samples. The next three columns partition all six-draw grids into missing at least one draft, at least one missing reader answer despite complete drafts, and complete grids. The final columns count banks containing one or six distinct draft texts among six valid slots.",
        ["Task", "Writer", "Inputs", "Eligible", "Draft", "Reader", "Full", "One", "Six"],
        rows,
        align="llrrrrrrr",
        size="footnotesize",
    )
    actions(e, path)
    rankers(e, path)
    science(e, path)
    loss_table(e, path)
