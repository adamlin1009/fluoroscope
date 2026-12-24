"""Descriptive conflict breakdown specified after reading aggregate pilot outcomes."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from selection_inputs import panels


def layout_counts(trials):
    prompts = {p["request_id"]: p for p in panels([])["selection"]}
    pairs = defaultdict(dict)
    seen = set()
    for record in trials:
        fit, key = record["fit"], record["request_id"]
        if (fit, key) in seen:
            raise ValueError("Duplicate response")
        seen.add((fit, key))
        p = prompts[key]
        if p["left"] == p["right"]:
            continue
        layout = (
            fit,
            p["cue"],
            p["named"],
            p["first"],
            p["target"],
            "left" if p["left"] == p["named"] else "right",
        )
        pair = pairs[layout, p["case"]]
        pair[p["truth"]] = float(record["logp_yes"]) - float(record["logp_no"])
    if len(seen) != 3840 or len(pairs) != 960:
        raise ValueError("Incomplete pilot")
    counts = defaultdict(lambda: [0] * 7)
    for (layout, _), pair in pairs.items():
        t, f = pair["YES"], pair["NO"]
        category = 3 if t > 0 >= f else 4 if f > 0 >= t else 5 if t > 0 else 6
        row = counts[layout]
        row[0] += 1
        row[1] += int(t > f)
        row[2] += int(t == f)
        row[category] += 1
    if len(counts) != 240 or any(c[0] != 4 for c in counts.values()):
        raise ValueError("Unbalanced layout coverage")
    yield (
        "fit",
        "cue",
        "claim",
        "first",
        "target",
        "claim_win",
        "pairs",
        "rank_wins",
        "rank_ties",
        "both_correct",
        "both_wrong",
        "always_yes",
        "always_no",
    )
    for layout, values in sorted(counts.items()):
        yield (*layout, *values)


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as f:
        csv.writer(sys.stdout, lineterminator="\n").writerows(
            layout_counts(csv.DictReader(f))
        )
