"""Independent pilot recount. Read the recorded outputs, never a reference file.

All arithmetic delivered here is unsigned. Unlike the main reports we explicitly
enumerate the assignment space and use rational numbers up to final conversion.
"""

import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations, product
from math import isclose
from pathlib import Path

from common import BASE, HERE, put
from roster import VERSION


def read(path):
    return json.loads(path.read_bytes())


def raw(path):
    obj = read(path)
    payload = json.dumps(obj["data"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == obj["checksum"]
    return obj["data"]


def absolute(grid):
    """Direct marginal and majority count under all binary completions."""
    holes = [(i, j) for i in range(3) for j in range(3) if grid[i][j] is None]
    bank = []
    for options in product([0, 1], repeat=len(holes)):
        x = [list(row) for row in grid]
        for (i, j), v in zip(holes, options, strict=True):
            x[i][j] = v
        common = [tuple(x[r][j] for r in range(3)) for j in range(3)]
        spread = [tuple(x[r][j] for r, j in enumerate(perm)) for perm in permutations(range(3))]
        for r in range(3):
            assert 2 * sum(v[r] for v in common) == sum(v[r] for v in spread)

        def prob(policy):
            return Fraction(sum(sum(v) >= 2 for v in policy), len(policy))

        bank.append(abs(prob(common) - prob(spread)))
    return max(bank), bool(holes)


def tally(grid, magnitude, missing, count):
    count["cases"] += 1
    count["sixths"] += int(magnitude * 6)
    count["squared_sixths"] += int(36 * magnitude * magnitude)
    if missing:
        return
    count["complete"] += 1
    count["nonzero"] += int(magnitude > 0)
    switch = sum(min(row) != max(row) for row in grid)
    count[f"varying_{switch}"] += 1
    if switch < 2:
        assert not magnitude


def anonymous_pattern(grid):
    """Forget reader names, draft order and which bit means YES, separately per grid.

    For each of six common column permutations and both polarities, sorting
    the three rows minimizes the row-major string over all reader permutations.
    No reference, group, run order or reader identity is retained.
    """

    def cell(x, flip):
        return "x" if x is None else str(x ^ flip)

    return min(
        "".join(sorted("".join(cell(r[j], flip) for j in cols) for r in grid))
        for flip in (0, 1)
        for cols in permutations(range(3))
    )


def run():
    p = HERE / "results" / VERSION
    root = BASE / "runs" / VERSION
    summary = read(p / "technical.json")
    stages = read(p / "outputs.sha256.json")
    readers = ("llama", "gemma", "mistral")
    roles = ("qwen", *readers, "pooled")
    calls = Counter()
    originals = defaultdict(set)
    repeat_count = Counter()
    digest = hashlib.sha256
    record_count = Counter()
    signatures = {}
    for path, expected in sorted(stages.items()):
        raw_file = root / path
        assert digest(raw_file.read_bytes()).hexdigest() == expected
        batch = raw(raw_file)
        side, role, task, position = Path(path).parts
        assert side in ("predictions", "repeat") and role in roles
        record_count[side] += 1
        logical = side == "predictions"
        for name, call in batch["calls"].items():
            signatures[role, task, position, name, side] = [
                (a["input_hash"], a["seed"], a["output_ids"]) for a in call["attempts"]
            ]
            counts = calls if logical else repeat_count
            counts["requests"] += 1
            counts["failed"] += int(call["vote"] is None)
            counts["layout_only"] += int(bool(call.get("layout")))
            for attempt_n, a in enumerate(call["attempts"]):
                counts["repairs"] += int(attempt_n > 0)
                counts["generated"] += len(a["output_ids"])
                counts["logical_input"] += a["input_tokens"]
                if logical and not a["sample"]:
                    originals[batch["model"], a["input_hash"]].add(tuple(a["output_ids"]))
                    counts["greedy_calls"] += 1
    for key, signature in signatures.items():
        if key[-1] == "repeat":
            assert signatures[(*key[:-1], "predictions")] == signature
    for counts, name in ((calls, "all"), (repeat_count, "repeats")):
        for field in ("requests", "failed", "layout_only", "repairs", "generated", "logical_input"):
            assert summary[name][field] == counts[field]
    results = {}
    patterns = {}
    assert record_count == {"repeat": 10, "predictions": 1920}
    for task in ["tabfact", "boolq"]:
        stats = summary["tasks"][task]["planning"]
        rows = [json.loads(row) for row in (p / f"{task}.blind.jsonl").read_text().splitlines()]
        assert len(rows) == 192 and len({r["group"] for r in rows}) == 192
        total = Counter()
        patterns[task] = Counter()
        for index, ballot in enumerate(rows):
            assert set(ballot) == {"id", "group", "votes"}
            panel = [raw(root / "predictions" / m / task / f"{index:03d}.json") for m in readers]
            assert {v["id"] for v in panel} == {ballot["id"]}
            grid = [[v["calls"].get("d" + str(j), {}).get("vote") for j in range(3)] for v in panel]
            assert ballot["votes"] == grid
            tally(grid, *absolute(grid), total)
            patterns[task][anonymous_pattern(grid)] += 1
        assert total["complete"] == stats["complete"]
        assert total["nonzero"] == stats["nonzero_complete"]
        assert [total[f"varying_{j}"] for j in range(4)] == stats["varying_readers"]
        bound = Fraction(100 * total["sixths"], 6 * total["cases"])
        assert isclose(float(bound), stats["pilot_absolute_effect_ceiling_pp"], abs_tol=1e-12)
        results[task] = dict(**total, absolute_ceiling_pp_exact=str(bound))
    detail = {
        "batches": dict(record_count),
        "counts": dict(calls),
        "repeated": dict(repeat_count),
        "sources": results,
        "repeated_greedy_inputs": calls["greedy_calls"] - len(originals),
        "differing_greedy_input_groups": sum(len(v) > 1 for v in originals.values()),
    }
    put(p / "independent.json", detail)
    put(p / "anonymous_counts.json", patterns)
    print(
        "Direct recount agrees. Greedy collisions beyond first / different outputs",
        detail["repeated_greedy_inputs"],
        detail["differing_greedy_input_groups"],
    )


if __name__ == "__main__":
    run()
