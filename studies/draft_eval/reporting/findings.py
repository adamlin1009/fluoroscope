"""Main results pages. Display values come from the committed summary dictionaries."""

from graphics import effects, movement, corrections, stress, signed
from printkit import LEFT, RIGHT, INK, SEA, INDIGO, HEAD, BOLD, TASKS, NAME, show
from metrics import fmt, percent, band, classic
from interpretation import NOTES


def overview(p, d):
    p.text(LEFT, 94, "When three reviewers", 36, INK, HEAD)
    p.text(LEFT, 132, "read the same draft", 36, INK, HEAD)
    p.text(RIGHT, 130, "2,900 SOURCES    /    4 MODELS", 8.0, SEA, BOLD, "right")
    p.rule(LEFT, 148, RIGHT, 148, INK, 1)
    p.text(LEFT, 171, "ABSTRACT", 9, SEA, BOLD)
    y = p.main(191, NOTES["abstract"], fs=12.05, leading=15.8)
    y = show(p, y + 10, 260, effects, d)
    y = p.caption(
        y + 11,
        "The first row compares majority agreement on complete grids. The remaining rows compare correct decisions on all inputs, including deferrals. Intervals use 5,000 paired source resamples. A point is one percentage point (pp).",
    )
    return p.note(y + 5, "Decision for this panel", NOTES["lead"])


def primary(p, d):
    p.title("Does distributing drafts improve the vote?")
    y = p.main(111, NOTES["primary"])
    rows = []
    for t in TASKS:
        a = d[t]
        r = a["reference"]
        gap = r["primary_distinct_minus_shared"]
        s = r["complete_majority_agreement"]
        rows.append(
            [
                NAME[t],
                f"{gap['n']:,} / {a['n']:,}",
                percent(s["shared"]),
                percent(s["distinct"]),
                signed(gap["gain_pp"], 3),
                classic(gap, 3),
            ]
        )
    y = p.table(
        LEFT,
        y + 5,
        ["Task", "Complete", "Shared", "Distributed", "Gain (pp)", "95% interval"],
        [66, 100, 75, 78, 71, 130],
        rows,
        fs=8.9,
        step=20,
    )
    y = p.section(y + 25, "How many individual questions carry the result?")
    h = [d[t]["natural"]["histogram"] for t in TASKS]
    rows = [
        [
            NAME[t],
            *[str(h[i][str(k)]) for k in range(-2, 3)],
            fmt(d[t]["reference"]["absolute_gain_ceiling_pp"], 3),
        ]
        for i, t in enumerate(TASKS)
    ]
    y = p.table(
        LEFT,
        y - 6,
        ["Signed D", "-1/3", "-1/6", "0", "+1/6", "+1/3", "Mean |D| (pp)"],
        [86, 61, 61, 61, 61, 61, 129],
        rows,
        fs=8.7,
        step=18,
    )
    y = p.caption(
        y + 16,
        "Each bin counts source groups. A negative D favors sharing and a positive D favors distribution. The mean absolute change bounds the gain from the observed complete grids if every sign were favorable.",
    )
    y = p.main(y + 6, NOTES["sparsity"])
    y = p.main(
        y + 4,
        "The three sampled slots often repeated text. At least two drafts were identical on 1,179/1,647 tables and 841/1,157 passages. All three matched on 525 and 373. Equal inputs gave identical reader responses in all 11,631 pair checks. This experiment leaves deliberately diverse drafting untested.",
    )
    y = p.section(y + 14, "Does the result depend on which reviews were usable?")
    rows = []
    for t in TASKS:
        a = d[t]
        s = a["primary"]
        for j, (name, z) in enumerate(
            [
                ("Complete with source links", s["linked_primary"]),
                ("No model retry", a["natural"]["active_repairs"]["no_retry"]),
                ("No retry or layout change", a["natural"]["active_repairs"]["untouched"]),
                (
                    "All inputs, correct decisions",
                    a["operational_pairs"]["distributed_minus_shared"]["correct"],
                ),
            ]
        ):
            rows.append(
                [
                    NAME[t] if j == 0 else "",
                    name,
                    fmt(z.get("n", a["n"] if j == 3 else s["complete"]), 0),
                    signed(z["gain_pp"] if "gain_pp" in z else z["mean"] * 100, 3),
                    classic(z, 3) if "gain_pp" in z else band(z, 3),
                ]
            )
    y = p.table(
        LEFT,
        y - 5,
        ["Task", "Comparison set", "n", "Gain (pp)", "95% interval"],
        [58, 190, 55, 79, 138],
        rows,
        seps=[4],
        fs=8.1,
        first=2,
        step=15.75,
    )
    return p.main(y + 19, NOTES["missing"])


def mechanism(p, d):
    p.title("Which judgments can change a majority?")
    y = show(p, 106, 195, movement, d)
    y = p.main(y + 10, NOTES["why"])
    y = p.section(y + 13, "Where the signed change comes from")
    rows = []
    for t in TASKS:
        n = d[t]["natural"]
        z = d[t]["reference"]
        for i, name in enumerate(("Llama", "Gemma", "Mistral")):
            r = z["exactly_two_vary_by_stable_reader"][i]
            rows.append(
                [
                    NAME[t] if not i else "",
                    name,
                    percent(n["correct_individuals"][i]),
                    str(n["mechanism"]["varying_by_reader"][name.lower()]),
                    str(r["n"]),
                    str(r["stable_correct_n"]),
                    signed(r["contribution_pp"], 3),
                ]
            )
    y = p.table(
        LEFT,
        y - 5,
        ["Task", "Reader", "Accuracy", "Switched", "Sole stable", "Stable right", "Contribution"],
        [62, 73, 68, 73, 80, 79, 85],
        rows,
        step=16.8,
        first=2,
        seps=[3],
    )
    y = p.caption(
        y + 15,
        "Accuracy averages each reader’s three responses. Sole stable counts cases in which both other readers switched. Contribution in pp divides the sole-stable signed change by all complete groups. Tables include separate aligned, opposed and three-switch contributions.",
    )
    y = p.main(y + 7, NOTES["stable"])
    return p.note(y + 5, "Copying as a competing explanation", NOTES["copy"], INDIGO)


def controlled(p, d):
    p.title("When independent advice helps or hurts")
    y = p.main(
        111,
        "Each reader separately received the source with a bare NO and a bare YES. For error probability p, the shared policy puts weight 1 - p on no errors and p on three errors. Independent errors give each of eight patterns with k errors weight p raised to k times (1 - p) raised to 3 - k. Each reader’s chance of receiving wrong advice stays fixed.",
    )
    y = show(p, y + 6, 226, stress, d)
    y = p.caption(
        y + 10,
        "Dots and paired 95% intervals use complete bare-advice grids. Orange marks the prespecified 25% error rate. Lines join the seven evaluated settings. At 0% and 100% the two advice distributions coincide by construction.",
    )
    rows = []
    for t in TASKS:
        line = d[t]["advice"]["curve"][2]
        z = line["complete_gain"]
        rows.append(
            [
                NAME[t],
                fmt(z["n"], 0),
                percent(line["shared"]["complete_accuracy"]),
                percent(line["independent"]["complete_accuracy"]),
                signed(z["gain_pp"], 3),
                classic(z, 3),
            ]
        )
    y = p.table(
        LEFT,
        y + 6,
        ["At 25%", "Complete", "Shared", "Independent", "Gain (pp)", "95% interval"],
        [70, 72, 75, 92, 72, 139],
        rows,
        step=18,
    )
    y = p.main(y + 21, NOTES["advice"])
    return p.note(
        y + 7,
        "A calculation, separate from the model measurements",
        "Suppose two readers follow advice and the third never changes. At a 25% error rate the shared panel is 75% correct. If the stable reader is right, independent majority accuracy is 1 - 0.25² = 93.75%. If the stable reader is wrong it is 0.75² = 56.25%. How often those configurations occur is an empirical question.",
    )


def selective(p, d):
    p.title("Does disagreement locate useful review?")
    y = p.main(
        111,
        "The pilot suggested that verdict conflicts might be useful. Reassignment changed the probability of a YES majority for 14 of 19 disputed complete TabFact groups and 4 of 169 unanimous groups. That comparison did not use the answers. Before fresh inference we committed to three drafts on every input, no review for unanimous verdicts, and uniformly distributed review for disputed verdicts. An invalid writer triple defers.",
    )
    y = show(p, y + 9, 246, corrections, d)
    y = p.caption(
        y + 11,
        "Whiskers indicate pointwise paired 95% intervals. Column scales differ. Net change subtracts spoiled and newly deferred correct decisions from rescued errors. See the next two pages and tables/strata.csv for wrong decisions that become deferrals.",
    )
    y = p.main(y + 6, NOTES["disputes"])
    y = p.section(y + 12, "Targeting and skipping are different decisions")
    y = p.main(
        y,
        "Let q be the fraction of valid triples and r the disputed fraction among them. Let g and u be the net gains of always reviewing instead of voting on the drafts, within disputed and unanimous triples. Relative to writers, adaptive adds qrg. Relative to always reviewing, adaptive gives up q(1 - r)u.",
    )
    y = p.main(
        y + 3,
        "A matched random policy reviews each valid triple with probability r, independently of its contents. Adaptive minus random equals qr(1 - r)(g - u). Targeting can beat random by avoiding harm even when review adds no correct decisions over the writers. We recompute r within every resample.",
    )
    return p.note(
        y + 4,
        "Assignment sensitivity and review value can separate",
        "In the 156 disputed complete tables, review gained 16 expected correct decisions over writer majority. Of those, 8.67 came from 53 grids where sharing and distributing had equal average accuracy. Reviewing the work could help even when regrouping the reviews made no difference.",
        INDIGO,
    )


def adaptive(p, d):
    from graphics import NAMES

    p.title("How much does selective review buy?")
    y = p.main(111, NOTES["adaptive"])
    for t in TASKS:
        o = d[t]["operational"]
        rows = []
        for k in ("writer", "distributed", "random", "gemma", "blind_panel", "shared", "pooled"):
            z = o["comparisons"][k]
            c = z["correct"]
            rows.append(
                [
                    NAMES[k],
                    signed(100 * c["mean"], 3),
                    band(c, 3),
                    signed(z["incorrect"]["mean"] * 100, 3),
                    signed(100 * z["defer"]["mean"], 3),
                    signed(z["calls"]["mean"], 3),
                ]
            )
        y = p.section(y + 24, f"{NAME[t]}   /   adaptive minus comparator")
        y = p.table(
            LEFT,
            y - 6,
            ["Comparator", "Correct", "95% interval", "Incorrect", "Defer", "Calls"],
            [137, 68, 115, 74, 64, 62],
            rows,
            fs=8,
            step=16,
            highlight=[0],
            seps=[2],
        )
    y = p.caption(
        y + 15,
        "Outcome differences use percentage points over all original inputs. Intervals refer to correct decisions. Calls are expected differences per input including model retries. Reducing incorrect decisions can coincide with an increase in deferrals.",
    )
    y = p.main(y + 7, NOTES["margin"])
    y = p.main(
        y + 3,
        "The random control matches expected review frequency. Disputes cost more tokens on TabFact. Adaptive used an extra 24.2 logical tokens per input [10.6, 39.0] versus random. BoolQ used 0.5 more [-1.4, 2.7].",
    )
    return p.note(y + 4, "Why coverage matters", NOTES["coverage"], INDIGO)


def decision(p, d):
    p.title("What would justify changing a review system?")
    y = p.main(112, NOTES["conclusion"], fs=12.7, leading=16.4)
    for title, key in [
        ("What survived the checks", "survives"),
        ("The strongest remaining alternative", "alternative"),
        ("Where this comparison stops", "limits"),
        ("The experiment that could change the decision", "next"),
    ]:
        y = p.section(y + 13, title)
        y = p.main(y, NOTES[key])
    return p.note(y + 6, "Assessment for a paper", NOTES["paper"])
