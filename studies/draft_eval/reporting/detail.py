"""Matched controls, referral workflows and two separately labeled analytical checks."""

from graphics import NAMES, signed
from metrics import percent, fmt, classic, band
from printkit import LEFT, TASKS, NAME, SEA, HEAD, INDIGO


def factors(p, d):
    p.title("Why shared advice can protect a panel")
    y = p.main(
        111,
        "Post-outcome derivation. No additional model calls. Write the three votes x, y and z as +1 when correct and -1 when wrong. For three such votes, the indicator of a correct majority is",
    )
    p.text(306, y + 8, "1/2 + (x + y + z - xyz) / 4.", 15, SEA, HEAD, "center")
    y = p.main(
        y + 34,
        "The individual means cancel between policies. Only the change in the expected product matters. A follower (F) echoes both possible recommendations. A reverser (R) gives the opposite verdict in both cases. A fixed reader gives the same verdict twice. These names describe two responses on one question.",
    )
    y = p.main(
        y + 4,
        "For k changing readers, let s be the product of the fixed readers’ correctness signs and one minus sign for each R. With shared advice the expected product is s for even k and s(1 - 2p) for odd k. With independent advice the sign s multiplies k factors of (1 - 2p). Subtract the latter from the former and divide by four.",
    )
    y = p.section(y + 12, "Two counts determine the complete-grid curve")
    y = p.main(
        y,
        "Sum s over the questions where k = 2 to get A. Sum it over k = 3 to get B. For k = 0 or 1 the product does not change. With a common recommendation error probability p, the mean gain on N complete grids is",
    )
    p.text(
        306,
        y + 8,
        "Independent minus shared = p(1 - p) [A + (1 - 2p)B] / N.",
        14.7,
        SEA,
        HEAD,
        "center",
    )
    rows = []
    for t in TASKS:
        z = d["post"]["advice_identity"]["coefficients"][t]
        a = d[t]["advice"]
        rows.append(
            [
                NAME[t],
                fmt(z["n"], 0),
                str(z["A"]),
                str(z["B"]),
                *[str(a["types"][r]["10"]) for r in ("llama", "gemma", "mistral")],
            ]
        )
    y = p.table(
        LEFT,
        y + 24,
        ["Task", "N", "A", "B", "Llama R", "Gemma R", "Mistral R"],
        [90, 65, 49, 49, 89, 89, 89],
        rows,
        step=18,
    )
    y = p.caption(
        y + 15,
        "The last three columns count recorded reversals by reader. The identity was checked by exact arithmetic on all 64 complete binary response matrices, both reference values and seven error probabilities, then against all 14 observed points.",
    )
    y = p.main(
        y + 7,
        "On TabFact the two-follower stratum contributed +0.681 pp at p = 0.25, while the F/R pair with a fixed third reader contributed -0.951 pp. On BoolQ those contributions were -0.117 and -0.301. Three changing readers contributed -0.329 and -0.033 pp. Two reversers and one fixed reader added +0.017 pp on one BoolQ question and never occurred on TabFact. The TabFact curve changes sign at 79/112, but the observed +0.059 pp at p = 0.75 is uncertain. The BoolQ curve stays negative between its endpoints.",
    )
    return p.note(
        y + 4,
        "What the equation leaves open",
        "Llama supplied most reversals. Across all bare-advice calls, only four Llama replies on tables and two on passages required any repair, too few to explain those counts. Prompt interpretation remains an alternative. The formula assumes the same error probability on every item. Real writers can fail disproportionately on particular questions.",
        INDIGO,
    )


def coverage(p, d):
    p.title("Did selective review prevent wrong answers?")
    y = p.main(
        111,
        "Compared with reviewing everything, adaptive review changes only valid unanimous cases. It preserves the writer’s answer when the panel would overturn or drop it. It also misses every chance to repair a unanimous error. The balance depends on how a system treats an unanswered question.",
    )
    rows = []
    for t in TASKS:
        op = d[t]["operational"]
        u = op["strata"]["unanimous"]
        rows.append(
            [
                NAME[t],
                fmt(u["n"], 0),
                *[
                    fmt(1000 * u[q]["all"]["mean"], 2)
                    for q in (
                        "writer_error",
                        "rescued",
                        "spoiled",
                        "lost_to_deferral",
                        "error_to_deferral",
                    )
                ],
                signed(1000 * op["comparisons"]["distributed"]["correct"]["mean"], 2),
            ]
        )
    y = p.table(
        LEFT,
        y + 5,
        [
            "Task",
            "Cases",
            "Initial errors",
            "Rescued",
            "Spoiled",
            "Right to defer",
            "Error to defer",
            "Net saved",
        ],
        [57, 46, 73, 54, 55, 79, 82, 74],
        rows,
        step=20,
        fs=8.8,
    )
    y = p.caption(
        y + 16,
        "Cases are valid unanimous triples. Other entries count expected decisions per 1,000 original inputs. The middle columns show what review would do. Skipping review saves the correct decisions spoiled or deferred, less the errors rescued. Errors sent to deferral by review would instead remain wrong.",
    )
    y = p.main(
        y + 6,
        "On TabFact, skipping review avoided 10.39 lost correct answers per 1,000 inputs. Spoils exceeded rescues by only 0.78. On BoolQ, reviewing unanimity actually fixed 3.89 more errors than it introduced, but it also deferred 20.00 correct answers. Every failed natural reader vote came from Mistral (71/5,098 and 81/3,599 requests). Missing one vote defers the assignment even when the two available votes agree.",
    )
    y = p.section(y + 13, "Different denominators give different answers")
    rows = []
    for t in TASKS:
        x = d[t]
        v = x["operational"]["comparisons"]["distributed"]
        z = x["matched"]["distributed"]["effect"]
        for j, (name, a) in enumerate(
            [
                ("Correct per input", v["correct"]),
                ("Incorrect per input", v["incorrect"]),
                ("Deferred per input", v["defer"]),
                ("Accuracy if answered", v["conditional"]),
                ("Complete grids only", z),
            ]
        ):
            rows.append(
                [
                    NAME[t] if not j else "",
                    name,
                    signed(a.get("gain_pp", 0) if j == 4 else 100 * a["mean"], 3),
                    classic(a, 3) if j == 4 else band(a, 3),
                ]
            )
    y = p.table(
        LEFT,
        y - 5,
        ["Task", "Adaptive minus distributed", "Gain (pp)", "95% interval"],
        [76, 194, 95, 155],
        rows,
        step=16,
        fs=8.3,
        first=2,
        highlight=[0, 5],
        seps=[5],
    )
    y = p.main(
        y + 19,
        "Neither task shows a clear decrease in wrong decisions. Both matched-grid intervals extend below -0.5 pp. The interval for the primary practical comparison uses all inputs and credits only correct decisions. A service that can refer questions cheaply may rationally prefer more deferrals to more errors.",
    )
    return p.note(
        y + 5,
        "Worst-case sensitivity to unanswered assignments",
        "With the trigger and shared branches fixed, assigning unknown correctness to unanswered mass gives adaptive minus distributed ranges of [-0.098, +1.118] pp and [-0.556, +1.611] pp. The latter extends below the margin even before sampling uncertainty. These bounds treat an unanswered decision as unknown even when both available votes agree. In contrast, binary completion of just the missing vote can leave the majority known.",
    )


def matched(p, d):
    p.title("The baselines on common inputs")
    y = p.main(
        111,
        "For each contrast, keep exactly the cases the matched comparison requires. Independent slots draw from the three drafts with replacement. One reader selects a reader uniformly, then takes the majority over that reader’s three isolated calls. Blind means a three-reader majority with no recommendation.",
    )
    rows = []
    pairs = [
        ("Distributed minus blind", "distinct_minus_blind"),
        ("Distributed minus writers", "distinct_minus_drafts"),
        ("Independent slots minus shared", "iid_minus_shared"),
        ("One reader minus shared", "one_reader_minus_shared"),
        ("Pooled Gemma minus shared", "four_call_pooled_minus_shared"),
        ("Distributed minus pooled Gemma", "distinct_minus_pooled"),
        ("Verdict-only routing", "verdict_only_distinct_minus_shared"),
        ("Full minus verdict-only routing", "full_minus_verdict_only_interaction"),
        ("Shared advice minus blind", "stress_p25_shared_minus_blind"),
        ("Independent advice minus blind", "stress_p25_independent_minus_blind"),
    ]
    for t in TASKS:
        r = d[t]["reference"]
        for i, (label, key) in enumerate(pairs):
            x = r[key]
            rows.append(
                [NAME[t] if not i else "", label, fmt(x["n"], 0), signed(x["gain_pp"]), classic(x)]
            )
    y = p.table(
        LEFT,
        y + 4,
        ["Task", "Contrast", "Matched", "Gain (pp)", "95% interval"],
        [58, 213, 64, 69, 116],
        rows,
        fs=8.1,
        first=2,
        step=15.3,
        seps=[6, 8, 10, 16, 18],
        highlight=[4, 14],
    )
    y = p.caption(
        y + 16,
        "Each comparison uses 5,000 paired draws. The last two rows per task use a common simulated error probability of 0.25. The two advice policies can both outperform a blind panel even when one performs worse than the other.",
    )
    y = p.section(y + 15, "One draft plus three readers or three drafts plus one reader?")
    y = p.main(
        y,
        "Both policies use four planned calls. On complete grids the shared panel led pooled Gemma by 1.96 pp on TabFact. The BoolQ difference was uncertain. On all inputs, the pooled-minus-shared gap narrowed to -0.65 pp [-2.02, +0.71] on TabFact and changed sign to +0.97 [-0.45, +2.36] on BoolQ. Pooling changes both draft exposure and who decides.",
    )
    return p.main(
        y + 4,
        "Verdict-only routing replays each writer verdict through the reader’s bare YES or NO response. The difference from full-draft routing is near zero with uncertainty in both directions. The accompanying text and prompt length both change. The result cannot isolate the causal value of a rationale.",
    )


def approval(p, d):
    p.title("What if only unanimous YES passes?")
    y = p.main(
        111,
        "This separate accounting rule accepts a YES only when the three deciding votes all say YES. All other inputs require further checking, including incomplete assignments. It measures potential referral workload. It is distinct from the adaptive decision to seek reviews when writers disagree.",
    )
    rows = []
    for t in TASKS:
        for i, k in enumerate(
            (
                "blind_panel",
                "writer",
                "shared",
                "distributed",
                "adaptive",
                "random",
                "iid",
                "one_reader",
            )
        ):
            z = d[t]["operational"]["totals"][k]
            rows.append(
                [
                    NAME[t] if not i else "",
                    NAMES[k],
                    fmt(1000 * z["yes_error"]["mean"], 2),
                    fmt(1000 * z["yes_valid"]["mean"], 2),
                    fmt(1000 * z["review_unless_unanimous_yes"]["mean"], 2),
                    percent(z["negative_approval"]["mean"]),
                    percent(z["positive_approval"]["mean"]),
                ]
            )
    y = p.table(
        LEFT,
        y + 5,
        ["Task", "Deciding votes", "False", "Valid", "Refer", "If NO", "If YES"],
        [59, 115, 59, 66, 72, 72, 77],
        rows,
        step=16.7,
        first=2,
        highlight=[2, 3, 10, 11],
        seps=[8],
        fs=8.35,
    )
    y = p.caption(
        y + 15,
        "False and valid approvals and referrals are per 1,000 original inputs. The last two columns give approval probability conditional on the reference being NO or YES. Base rates are 955 YES among 1,700 tables and 758 among 1,200 passages. The full intervals and denominators are in tables/all_metrics.csv and the task records.",
    )
    y = p.section(y + 13, "Fewer unanimous mistakes can accompany lower accuracy")
    y = p.main(
        y,
        "For three binary votes on a complete item, let S be the sum of individual correctness probabilities. Majority accuracy equals S minus one, minus the probability all are right, plus the probability all are wrong. This follows by checking zero through three correct voters. The shared and distributed policies have identical S.",
    )
    y = p.main(
        y + 5,
        "On complete TabFact grids distribution reduced unanimous errors of either polarity by 1.042 points and unanimous successes by 1.184. Subtracting these changes gives the +0.142 point majority effect. On BoolQ those changes were -0.043 and -0.014, yielding -0.029 pp. A panel can become less often unanimously wrong while also becoming less accurate overall.",
    )
    return y


def resampling(p, d):
    p.title("How stable is the random benchmark?")
    y = p.main(
        111,
        "Adaptive and random review spend the same expected number of nominal calls. We recomputed their common trigger rate in every paired draw, including when restricting the analysis to complete grids. A point just above zero can change sign with ordinary Monte Carlo variation.",
    )
    stats = d["post"]["monte_carlo"]
    rows = []
    for t in TASKS:
        for name, z in stats[t].items():

            def interval(field, z=z):
                lo, hi = z[field]
                return f"[{signed(lo, 4)}, {signed(hi, 4)}]"

            rows.append(
                [
                    NAME[t] if name == "all" else "",
                    "Full" if name == "all" else "Complete",
                    str(z["disputed"]),
                    signed(z["adaptive_minus_random_pp"], 3),
                    interval("registered_5000_interval_pp"),
                    interval("empirical_law_quantiles_pp"),
                ]
            )
    y = p.table(
        LEFT,
        y + 5,
        ["Task", "Inputs", "Disputes", "Gain", "Registered 95%", "Summed 95%"],
        [59, 70, 63, 53, 138, 137],
        rows,
        step=19,
        fs=8.45,
        first=2,
        seps=[2],
    )
    y = p.caption(
        y + 16,
        "Adaptive minus random in percentage points. Full uses all source groups and complete requires all nine reviews. The registered analysis is unchanged. The last column is a post-outcome numerical diagnostic of the same empirical bootstrap distribution.",
    )
    y = p.section(y + 16, "Integrating out simulation noise")
    y = p.main(
        y,
        "Let t and u count disputed and unanimous writer triples in a bootstrap sample of size n. For each valid item define its gain as distributed minus writer correctness, expressed in integer sixths. Let X and Y be the summed gains in the two strata. The random rate is t / (t + u). Adaptive minus random is exactly",
    )
    p.text(306, y + 8, "(uX - tY) / [6n(t + u)]", 16, SEA, HEAD, "center")
    y = p.main(
        y + 34,
        "when at least one triple is valid, and zero otherwise. Conditional on the three stratum counts, X and Y are independent sums. We convolved their discrete distributions and averaged over the multinomial counts. The retained mass differs from one by less than 0.00000000001. An exhaustive five-item test checked the calculation.",
    )
    y = p.main(
        y + 5,
        "On BoolQ, 2.4739% of the empirical bootstrap distribution is at or below zero. The 2.5th percentile of 5,000 draws interpolates the 125th and 126th ordered values. A binomial calculation therefore places the chance of a nonpositive lower limit in another such run between 42.9% and 46.5%. This quantifies Monte Carlo uncertainty on the same data. It says nothing about the chance of replication in a fresh sample.",
    )
    y = p.section(y + 15, "Other dependence checks")
    y = p.main(
        y,
        "Combining linked sources left 1,699 components on TabFact and 1,200 on BoolQ. With those units the full adaptive minus random intervals were [+0.319, +1.627] and [+0.009, +0.980] pp. The complete BoolQ comparison spans zero. Treat the passage evidence as fragile.",
    )
    return p.note(
        y + 5,
        "How much weight should the random comparison carry?",
        "The prospective comparison against writer majority has priority over the random control. On BoolQ its correct-per-input interval crosses zero. The 35 disputes and the complete-case results give little support for transferring a recommendation from tables to passages.",
        INDIGO,
    )


def formatting(p, d):
    p.title("Why did Mistral defer?")
    y = p.main(
        111,
        "The delivery rule requires a standalone verdict on the last line. An unambiguous initial layout error can be repaired without another call. Otherwise the model gets a single reformatting attempt. A retry that still misses the grammar stays invalid. The original failure counts were recorded before the reference join. The syntax breakdown below is a post-outcome diagnostic.",
    )
    y = p.section(y + 13, "Where requests leave the pipeline")
    rows = []
    for k, label in [("natural", "One draft"), ("advice", "Bare verdict"), ("blind", "Unaided")]:
        a = d["syntax"]["counts"][k]
        rows.append(
            [
                label,
                *[
                    fmt(a[key], 0)
                    for key in (
                        "requests",
                        "valid_first",
                        "layout",
                        "retries",
                        "valid_retry",
                        "rejected",
                    )
                ],
                percent(a["rejected"] / a["requests"]),
            ]
        )
    y = p.table(
        LEFT,
        y - 6,
        ["Input", "Asked", "Valid first", "Layout", "Retried", "Recovered", "Failed", "Failure"],
        [90, 56, 68, 55, 57, 72, 58, 64],
        rows,
        fs=8.35,
        step=20,
        highlight=[0],
    )
    y = p.caption(
        y + 16,
        "The first three paths are mutually exclusive. Valid first plus Layout plus Retried equals Asked. Among retries, Recovered plus Failed equals Retried. Counts include both tasks and exclude repeat sentinels.",
    )
    y = p.main(
        y + 6,
        "Mistral returned a usable vote on 98.25% of natural requests, with substantial repair work. Among the 8,697 delivered draft prompts, 2,196 first answers failed the direct parse. Layout changes fixed 1,563 and the reformatting call recovered 481 more. The 152 remaining failures comprise 71 of 5,098 on TabFact and 81 of 3,599 on BoolQ.",
    )
    y = p.section(y + 12, "What the 152 failed natural retries contained")
    failed = d["syntax"]["retry_syntax_among_rejections"]["natural"]
    rows = [
        [label, str(failed[name]), percent(failed[name] / 152, 1)]
        for name, label in [
            ("embedded marker", "Verdict embedded in a longer final line"),
            ("trailing content", "Content after an initial verdict on the last line"),
            ("no marker", "No verdict marker"),
            ("early marker", "Verdict marker only before the last line"),
            ("other noncanonical", "Other nonconforming syntax"),
        ]
    ]
    y = p.table(
        LEFT,
        y - 6,
        ["Terminal syntax", "Count", "Share of failures"],
        [305, 84, 131],
        rows,
        fs=8.7,
        step=18,
    )
    y = p.main(
        y + 20,
        "All 152 initial responses and retries ended with a stop token. A length increase alone has little empirical motivation. A separate marker search found one explicit YES or NO verdict in 129 rejected retries. In 50 cases both attempts contained the same single marker and polarity. We assigned none of those a score. A text match cannot establish intent, correctness or stability under another decoder.",
    )
    return p.note(
        y + 7,
        "A falsifiable repair for a future replication",
        "Preserve the rationale step and restrict the final answer to a short list including an explicit abstention. Test that interface against the frozen one on fresh sources. Measure changed verdicts, residual deferrals, wrong decisions and latency. A drop in format failures accompanied by more wrong answers would count against the repair.",
        INDIGO,
    )
