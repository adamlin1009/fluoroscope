"""Report pages that transcribe the public account, support counts and intervals."""

from printkit import LEFT, SEA, TASKS, NAME, BOLD, show
from graphics import NAMES, signed, efficiency


def fmt(x, d=2):
    return "n/a" if x is None else f"{x:,.{d}f}"


def percent(p, places=2):
    return fmt(100 * p, places) + "%"


def band(v, n=2):
    if v["low"] is None:
        return "undefined"
    return f"[{signed(v['low'] * 100, n)}, {signed(v['high'] * 100, n)}]"


def classic(v, n=2):
    return "[" + ", ".join(signed(x, n) for x in v["paired_percentiles_pp"]) + "]"


def pts(v, n=2):
    return f"{signed(v['gain_pp'], n)} pp {classic(v, n)}"


def score(v, n=2):
    return f"{signed(100 * v['mean'], n)} pp {band(v, n)}"


def workflows(p, d):
    p.title("What each policy buys per 1,000 inputs")
    y = p.main(
        111,
        "The three outcome columns sum to 1,000 before rounding. Accuracy is conditional on answering. Calls include model retries. Tokens include prompts and completions, counted in each model’s tokenizer. Work is per input. The trigger comparison uses the same expected review rate on valid triples.",
    )
    names = list(NAMES)
    for t in TASKS:
        result = d[t]["operational"]
        y = p.section(y + 22, f"{NAME[t]}   /   {result['n']:,} source groups")
        cells = []
        for k in names:
            v = {a: b["mean"] for a, b in result["totals"][k].items()}
            cells.append(
                [
                    NAMES[k],
                    *[fmt(1000 * v[a], 1) for a in ("correct", "incorrect", "defer")],
                    percent(v["conditional"], 1),
                    fmt(v["calls"], 4),
                    fmt(v["retries"], 3),
                    fmt(v["tokens"], 0),
                    fmt(v["seconds"], 3),
                ]
            )
        y = p.table(
            LEFT,
            y - 7,
            [
                "Policy",
                "Correct",
                "Errors",
                "Defer",
                "Accuracy",
                "Calls",
                "Retries",
                "Tokens",
                "Sec.",
            ],
            [122, 54, 47, 45, 56, 45, 54, 53, 44],
            cells,
            highlight=[names.index("adaptive")],
            fs=8.25,
            step=16.75,
            header=7.6,
        )
    y = p.caption(
        y + 16,
        "The three-vote blind panel, writer majority and single-draft copy use no draft review. Independent slots sample the same three-draft bank with replacement. One reader picks a reader uniformly and takes a majority over its three isolated judgments. Pooled Gemma reads all drafts in a single call.",
    )
    return p.caption(
        y + 5,
        "Seconds estimate ready-replica service latency. For each assignment, take the longest serial chain including retries in each parallel stage, then add the stages. The measured calls came from batched acquisition. Queueing, cold starts, model changes and backpressure in deployment can produce different times.",
    )


def work(p, d):
    p.title("What costs change when review is selective?")
    y = show(p, 105, 252, efficiency, d)
    y = p.caption(
        y + 8,
        "Filled points are nondominated on the observed mean calls and correct decisions. The diamond marks adaptive review. Other dots are open. The step curves connect observed choices. They carry no confidence guarantee.",
    )
    y = p.section(y + 14, "Correct decisions per 1,000 additional calls")
    y = p.main(
        y,
        "Compare adaptive review with seven prespecified alternatives. Positive values favor the policy spending more calls. For a given comparison keep that cost orientation fixed in each paired draw. The interval is withheld if any denominator vanishes or reverses.",
    )
    rows = []
    for name in ["writer", "distributed", "random", "shared", "pooled", "gemma", "blind_panel"]:
        cells = [NAMES[name]]
        for t in TASKS:
            x = d[t]["operational"]["comparisons"][name]
            z = x["per_1000_extra_calls"]
            expensive = {"comparator": "Other", "tie": "Neither", "adaptive": "Adaptive"}[
                x["more_expensive"]
            ]
            ci = (
                "  n/a"
                if z["low"] is None
                else f"  [{signed(z['low'], 1)}, {signed(z['high'], 1)}]"
            )
            point = "n/a" if z["mean"] is None else signed(z["mean"], 1)
            if len(point + ci) > 27:
                point = fmt(z["mean"], 1)
                ci = " *"
            cells.extend([expensive, point + ci])
        rows.append(cells)
    y = p.table(
        LEFT,
        y + 2,
        ["Other policy", "Costlier", "TabFact benefit [95%]", "Costlier", "BoolQ benefit [95%]"],
        [100, 59, 151, 59, 151],
        rows,
        fs=7.9,
        step=16.7,
        header=7.55,
    )
    y = p.caption(
        y + 15,
        "For matched random, retries cause tiny cost differences. Only 3,351 and 4,115 draws preserve cost order. For the BoolQ blind panel, 4,122 do. Treat these large ratios as unstable. See tables/adaptive.csv. Overlapping points include distributed and independent slots.",
    )
    return p.note(
        y + 5,
        "Replayed compute versus always distributing",
        "Adaptive review saved 45.48% and 49.33% of calls, 45.61% and 52.83% of logical tokens, and an estimated 47.91% and 52.30% of parallel-stage time. A single draft also lies on the token frontier for both tasks. No ratio here measures dollars or observed service latency.",
    )


def backend(p, d):
    p.title("What changed when inference moved to CUDA?")
    y = p.main(
        111,
        "We finished the original 384-group MLX 8-bit pilot before evaluating new groups. We then replayed 24 retained pilot sources per task on L40S in BF16 without references. Saved-draft checks hold the text fixed. Fresh-draft checks also change the sampled recommendations. We never scored either pilot path against the natural or controlled labels.",
    )
    y = p.table(
        LEFT,
        y + 5,
        ["Task", "Backend and drafts", "Complete", "Disputed", "Changeable", "Upper limit"],
        [78, 152, 75, 65, 78, 72],
        [
            ["TabFact", "MLX original", "22 / 24", "5 / 24", "5 / 22", "9.03 pp"],
            ["TabFact", "BF16 saved", "22 / 24", "5 / 24", "4 / 22", "8.33 pp"],
            ["TabFact", "BF16 fresh", "21 / 24", "2 / 24", "2 / 21", "5.56 pp"],
            ["BoolQ", "MLX original", "22 / 24", "0 / 24", "0 / 22", "0.00 pp"],
            ["BoolQ", "BF16 saved", "22 / 24", "0 / 24", "0 / 22", "0.00 pp"],
            ["BoolQ", "BF16 fresh", "23 / 24", "1 / 24", "0 / 23", "0.00 pp"],
        ],
        seps=[3],
        step=16.5,
        first=2,
    )
    y = p.caption(
        y + 15,
        "Changeable means that the assignment changes the probability of majority YES. The unsigned limit includes the worst binary fills. None of these quantities determines the direction of an accuracy change.",
    )
    y = p.main(
        y + 8,
        "All 432 reader input token arrays for the saved drafts matched MLX. The readers agreed on 415 of 426 jointly valid verdicts. Qwen agreed on 136 of 144 writer verdicts across platforms. Two separate CUDA writer jobs reproduced all 144 seed and token sequences exactly. Different quantization, kernels and random streams moved together. The check cannot isolate the effect of precision.",
    )
    y = p.section(y + 12, "Acquisition on the fresh rosters")
    rows = []
    for m in ("qwen", "llama", "gemma", "mistral"):
        r = d["checks"]["charges"][m]
        x = r["total"]
        rows.append(
            [
                m.capitalize(),
                fmt(x["requests"], 0),
                fmt(x["retries"], 0),
                fmt(x["layouts"], 0),
                fmt(x["invalid"], 0),
                fmt(r["measured_worker_s"], 1),
                fmt(r["generated_per_s"], 0),
                fmt(r["last_peak_gib"], 2),
            ]
        )
    y = p.table(
        LEFT,
        y - 7,
        ["Model", "Requests", "Retries", "Layouts", "Invalid", "Worker s", "Output/s", "Peak GiB"],
        [75, 72, 57, 58, 54, 74, 66, 64],
        rows,
        step=17,
        fs=8.25,
    )
    y = p.caption(
        y + 15,
        "Call counts exclude repeat sentinels. Worker time includes verified startup, loading and repeats. Output/s divides generated tokens by generation-wave time. Peak GiB is maximum CUDA memory allocated by PyTorch, which can differ from total device residency.",
    )
    y = p.main(y + 6, d["acquisition_text"])
    return p.note(
        y + 5,
        "Original predictions recovered without rerunning inference",
        "Mistral finished all 47 blocks before a DNS error interrupted its return upload. We recovered its committed Volume copy. An additional read matched all 188 blocks across four models byte for byte. One delivered TabFact draft had conflicting markers. The frozen final-line rule stood.",
    )


def reproduce(p, d):
    p.title("How to verify the study")
    y = p.main(
        110,
        "The repository contains frozen software, aggregate frequencies and an audit trail. You can rebuild the tables, vector graphics, offline explorer and this report on CPU. Run the following command from the repository root with uv installed. The first run resolves a pinned Python 3.12 environment.",
    )
    p.text(LEFT, y + 8, "bash studies/draft_eval/reproduce.sh", 11, SEA, BOLD)
    y = p.main(
        y + 34,
        "The public checker validates file hashes, then reconstructs the primary point and interval in signed sixths. It also recovers the copying residual, the seven controlled comparisons from the eight response-pattern counts, and all adaptive, random, distributed and writer masses. A separate resample of the published histogram refits the random rate. Its distribution matches the group bootstrap. The individual Monte Carlo draws can differ because group order is private.",
    )
    y = p.section(y + 11, "What was checked on the private records")
    checks = [d[t]["recount"] for t in TASKS]
    y = p.main(
        y,
        "A second implementation using only the sealed joined rows matched 414 aggregate fields with exact fractional arithmetic before comparison. It also exported joint frequencies of the minimum and maximum feasible changes of incomplete grids. The original scorer, majority calculation and rational enumeration agreed. The cost checker integrates marginal inclusion and the probability of exceeding each possible latency. It shares no assignment planner with the main calculation.",
    )
    y = p.table(
        LEFT,
        y + 2,
        ["Independent numerical checks", "TabFact", "BoolQ"],
        [307, 105, 108],
        [
            [title, *[fmt(c[k], 0) for c in checks]]
            for k, title in [
                ("assignment_masses", "Policy outcome masses across all 11 policies"),
                ("cost_values", "Policy work values across eight fields"),
                ("completion_pairs", "Minimum and maximum binary completion pairs"),
                ("controlled_pairs", "Shared and independent pairs over seven rates"),
            ]
        ],
        step=17,
    )
    y = p.main(
        y + 20,
        "Model calls used isolated token arrays. Every initial prompt and repair was reconstructed locally. We checked decoded responses, stop IDs, call order, selection, parser output, repair eligibility, block digests and repeated token sequences before sealing. Both complete rosters had to pass together. The local join hashed the entire two answer banks for integrity and parsed only their fixed prefixes. No reference file went to Modal.",
    )
    y = p.section(y + 13, "Cost of acquiring the evidence")
    y = p.main(y, d["spend_text"])
    return p.caption(
        y + 5,
        "Files under results and predictions contain the machine-readable receipts. Restricted input material, reference keys, raw generations, private execution logs and model weights are excluded from the repository. The original study environment and necessary access rights are required to replay these checks from raw calls.",
    )
