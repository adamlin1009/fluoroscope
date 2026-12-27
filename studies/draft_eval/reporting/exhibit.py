"""Offline HTML. Only the public task summaries are included."""

import json
from pathlib import Path

from graphics import NAMES


def exhibit(path, data):
    def embed(d):
        return json.dumps(d, separators=(",", ":"), sort_keys=False, allow_nan=False).replace(
            "<", r"\u003c"
        )

    template = Path(__file__).with_name("explorer.in.html").read_text(encoding="utf8")
    slim = {}
    for t, x in data.items():
        o = x["operational"]
        slim[t] = dict(
            n=x["n"],
            duplicates=x["natural"]["any_duplicate"],
            operational={
                k: o[k]
                for k in (
                    "comparisons",
                    "disputed",
                    "strata",
                    "totals",
                    "adaptive_vs_distributed_margin",
                    "frontier",
                )
            },
            reference={
                k: x["reference"][k]
                for k in (
                    "primary_distinct_minus_shared",
                    "complete_majority_agreement",
                    "all_item_binary_completion_bounds_pp",
                )
            },
            advice=dict(curve=x["advice"]["curve"]),
        )
    path.write_text(
        template.replace("__AGGREGATES__", embed(slim)).replace("__LABELS__", embed(NAMES)),
        encoding="utf8",
    )
