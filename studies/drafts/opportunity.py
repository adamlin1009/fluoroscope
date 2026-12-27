"""Exploratory opportunity counts. No reference labels and no signed comparison."""

from collections import Counter
from itertools import combinations
from math import isclose

from common import READERS, TASKS, json_read, put
from metrics import cases_for
from recount import absolute
from reference.fluoroscope_drafts import rare_ceiling
from roster import PUBLIC

PATTERNS = ("identical", "same_verdict", "different_verdicts", "missing_writer")
LEVELS = range(3)


def upper(n, k):
    """If an event is necessary for change, |population contrast| <= Pr(event)/3."""
    from scipy.stats import beta

    if not (0 <= k <= n and n > 0):
        raise ValueError("Invalid counts")
    exact = 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))
    cap = 100 * exact / 3
    if n <= 192 and not isclose(cap, rare_ceiling(n, k), abs_tol=1e-10):
        raise RuntimeError("Rare-event verification failed")
    return {"events": k, "groups": n, "one_sided_95_rate": exact, "magnitude_cap_pp": cap}


def question(case):
    writer = [case["qwen"]["calls"][f"w{i}"] for i in LEVELS]
    if any(x["vote"] is None for x in writer):
        category = "missing_writer"
    elif len({x["vote"] for x in writer}) > 1:
        category = "different_verdicts"
    elif len({x["delivered"] for x in writer}) > 1:
        category = "same_verdict"
    else:
        category = "identical"
    rows = [case[r]["calls"] for r in READERS]
    ballot = [[r.get(f"d{j}", {}).get("vote") for j in LEVELS] for r in rows]
    signals = [[r[k]["vote"] for k in ("no", "yes")] for r in rows]
    bare = not any(None in r for r in signals)
    sensitive = bare and sum(a != b for a, b in signals) >= 2
    max_abs, missing = absolute(ballot)
    changes = sum(len(set(r)) > 1 for r in ballot) if not missing else 0
    duplicate_comparisons = 0
    token_differences = 0
    response_differences = 0
    for a, b in combinations(LEVELS, 2):
        if writer[a]["delivered"] is not None and writer[a]["delivered"] == writer[b]["delivered"]:
            for cells in rows:
                left, right = cells[f"d{a}"], cells[f"d{b}"]
                assert left["attempts"][0]["input_hash"] == right["attempts"][0]["input_hash"]
                duplicate_comparisons += 1
                token_differences += int(
                    [q["output_ids"] for q in left["attempts"]]
                    != [q["output_ids"] for q in right["attempts"]]
                )
                response_differences += int(left["vote"] != right["vote"])
    return category, {
        "items": 1,
        "complete": int(not missing),
        "two_change": int(changes >= 2),
        "mobile": int(not missing and max_abs > 0),
        "possible": int(max_abs > 0),
        "signal_grids": int(bare),
        "signal_switch": int(sensitive),
        "duplicate_comparisons": duplicate_comparisons,
        "token_differences": token_differences,
        "response_differences": response_differences,
    }


def opportunity(cases):
    groups = {k: Counter() for k in PATTERNS}
    totals = Counter()
    for c in cases:
        category, counts = question(c)
        groups[category].update(counts)
        totals.update(counts)
    if not totals["complete"]:
        raise ValueError("No complete observations")
    return {
        "complete_only": upper(totals["complete"], totals["mobile"]),
        "any_completion": upper(totals["items"], totals["possible"]),
        "sum": dict(totals),
        "patterns": {k: dict(v) for k, v in groups.items() if v},
    }


def run():
    sizes = json_read(PUBLIC / "sizes.json")["results"]
    data = {}
    for t in TASKS:
        out = opportunity(cases_for(t, pooled=False))
        g = out["sum"]
        s = sizes[t]["plan"]
        if (g["mobile"], g["complete"], g["two_change"]) != (
            s["nonzero_complete"],
            s["complete"],
            s["at_least_two"],
        ):
            raise ValueError("Missingness or assignment mismatch")
        data[t] = out
    put(PUBLIC / "opportunity.json", data)
    return data


if __name__ == "__main__":
    for task, result in run().items():
        print(
            task,
            "duplicate-text same-reader comparisons",
            result["sum"]["duplicate_comparisons"],
            "responses differing",
            result["sum"]["response_differences"],
        )
        for k in ("complete_only", "any_completion"):
            r = result[k]
            print(k, r["events"], r["groups"], round(r["magnitude_cap_pp"], 4))
        for k, p in result["patterns"].items():
            print(
                k,
                {
                    a: p[a]
                    for a in (
                        "items",
                        "complete",
                        "two_change",
                        "mobile",
                        "possible",
                        "signal_grids",
                        "signal_switch",
                    )
                },
            )

PATTERN_NAMES = {
    "identical": "All draft texts identical",
    "same_verdict": "Varied text, one verdict",
    "different_verdicts": "Draft verdicts disagree",
    "missing_writer": "Missing writer response",
}


def flow_rows(data):
    return [
        {"task": t, "pattern": k, **data[t]["patterns"][k]}
        for t in TASKS
        for k in PATTERNS
        if k in data[t]["patterns"]
    ]


def describe(data):
    from report import TASK_NAMES, table

    frame = table(
        [
            "Corpus",
            "Writer outputs",
            "Complete / total",
            "2+ change",
            "Can shift",
            "2+ switch on bare advice / valid",
        ],
        [
            [
                TASK_NAMES[r["task"]],
                PATTERN_NAMES[r["pattern"]],
                f"{r['complete']} / {r['items']}",
                r["two_change"],
                r["mobile"],
                f"{r['signal_switch']} / {r['signal_grids']}",
            ]
            for r in flow_rows(data)
        ],
    )

    def rate(t, k):
        q = data[t][k]
        return f"{q['events']} / {q['groups']}", f"{q['magnitude_cap_pp']:.3f} pp"

    bounds = table(
        ["Corpus", "Complete", "95% cap", "Any completion", "95% cap"],
        [[TASK_NAMES[t], *rate(t, "complete_only"), *rate(t, "any_completion")] for t in TASKS],
    )
    comparisons = sum(v["sum"]["duplicate_comparisons"] for v in data.values())
    inconsistent = sum(v["sum"]["token_differences"] for v in data.values())
    return f"""## Where the two policies can differ

This exploratory check was added after the unsigned plans were recorded. It never reads reference labels. A grid can shift if the chance of a YES majority differs between the two assignments, regardless of which answer is correct.

{frame}

Within the same item and reader, {inconsistent:,} of {comparisons:,} duplicate-text comparisons produced different greedy token sequences. These comparisons overlap. They check execution consistency. The source group remains the sampling unit. Two or more changing readers are necessary for any shift. Even when writers agree, different explanations can accompany different votes. These associations can also reflect underlying task difficulty. The bare-advice counts use a separate denominator and do not establish an improvement under misinformation.

### A rare-event sensitivity check

{bounds}

Under an independent, identically distributed group model, let q be the probability that a group's majority probability can change. The absolute expected accuracy difference is at most q/3 because the maximum item-level shift is 1/3. The complete-case column uses only observed complete grids. The final column treats a partially observed group as potentially movable whenever **any** completion allows a change. This counts an observable superset of the changes possible under a particular binary fill. It does not model the operational costs of abstention.

Each pointwise cap is 100/3 times the one-sided 95% Clopper–Pearson upper bound for q. The supplied calculation and an independent beta quantile agree. This is an exploratory sensitivity analysis conditional on the sampling model, separate from the exact pilot arithmetic and the prespecified normal-approximation size. Correlated sources, a changed distribution or a different output format can invalidate an extrapolation. No direction or replication is established. See [the counts](opportunity.csv) and [calculation](opportunity.json)."""
