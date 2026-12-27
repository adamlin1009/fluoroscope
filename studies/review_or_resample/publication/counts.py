"""Counts pooled for the denominator illustrations, without changing study weights."""

import argparse
import json

from .evidence import X, NEW, FIVE, load, load_file, close
from .technical import reconcile, availability

FILE = X / "results/denominators.json"


def counts(e):
    cases = [e.route(x) for x in NEW]
    consensus = [e.consensus(x, "olmo") for x in NEW]
    total = {
        k: sum(d[k] for d in consensus)
        for k in ("valid", "errors", "unanimous", "unanimous_errors")
    }
    total["inputs"] = sum(x["inputs"] for x in cases)
    total["invalid"] = total["inputs"] - total["valid"]
    for k in (
        "different_inputs",
        "expected_common",
        "net_nonzero_groups",
        "positive_groups",
        "negative_groups",
    ):
        total[k] = sum(x["targeting"][k] for x in cases)
    total["review_mass"] = total["valid"] / 10
    for policy in ("value", "risk"):
        for x in cases:
            totals = x["operating_10"][policy]
            close(totals["reviewed"][0] * x["inputs"], 0.10 * x["valid"], "Quota")
        total[policy + "_unanimous"] = sum(
            x["operating_10"][policy]["unanimous_reviewed"][0] * x["inputs"] for x in cases
        )
    close(total["positive_groups"] + total["negative_groups"], total["net_nonzero_groups"], "Signs")
    tech = e.raw["technical"]
    jobs, grand, _ = reconcile(tech)
    cells = list(availability(tech))
    cohort = {
        k: sum(d[k] for d in cells)
        for k in ("inputs", "reader_only_6", "writer_incomplete_6", "eligible", "complete_6")
    }
    cohort["incomplete"] = cohort["reader_only_6"] + cohort["writer_incomplete_6"]
    cohort["repeated"] = sum(v["checks"].get("repeated", 0) for v in tech["work"].values())
    cohort["olmo_layout"] = jobs["evaluation_olmo"]["layout"]
    cohort["olmo_draws"] = jobs["evaluation_olmo"]["chains"]
    for w in ("qwen", "olmo"):
        for param in ("valid_single_text_6", "valid_all_distinct_6"):
            cohort[w + "_" + param] = sum(d[param] for d in cells if d["writer"] == w)
        cohort[w + "_valid6"] = sum(
            d["inputs"] - d["writer_incomplete_6"] for d in cells if d["writer"] == w
        )
    for k in ("chains", "skipped", "retry", "input", "output", "cached"):
        cohort[k] = grand[k]
    close(cohort["inputs"], cohort["incomplete"] + cohort["complete_6"], "Availability")
    omitted = [e.x1(task="without_" + t)[0] for t in FIVE]
    return dict(
        olmo_transfer=total, bank=cohort, min_omit_pp=min(omitted), max_omit_pp=max(omitted)
    )


def verify(e):
    actual = counts(e)
    if actual != load_file(FILE):
        raise ValueError("Incorrect pooled denominators")
    return actual


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    data = load()
    if args.record:
        with FILE.open("x") as fp:
            print(json.dumps(counts(data), indent=2, sort_keys=True, allow_nan=False), file=fp)
    print(verify(data))
