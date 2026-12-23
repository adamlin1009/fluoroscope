"""Evaluate both practical bounds per block from public error counts."""

import csv
from pathlib import Path


def decisions(rows):
    panel = {}
    for row in rows:
        if row["subset"] != "full" or row["group"] != "all" or row["block"] == "mean":
            continue
        key = row["block"], row["truth"], row["metric"]
        if key in panel:
            raise ValueError("Repeated effect")
        panel[key] = row
    for block in map(str, range(6)):
        record = {"block": block}
        for truth, name in (("NO", "false_approval"), ("YES", "false_rejection")):
            orig, avg, change = [
                panel[block, truth, k]
                for k in ("original", "averaged", "averaged_minus_original")
            ]
            if any(int(r["decisions"]) != 1600 for r in (orig, avg)):
                raise ValueError("Expected four fits, four cues and 100 tables")
            # One percentage point equals exactly 16 errors per block and truth.
            delta = (int(avg["errors"]) - int(orig["errors"])) / 16
            if float(change["effect_pp"]) != delta:
                raise ValueError("Contrast does not match counts")
            record[name + "_change_pp"] = delta
        record["meets_both"] = (
            record["false_approval_change_pp"] <= -5
            and record["false_rejection_change_pp"] <= 1
        )
        yield record


if __name__ == "__main__":
    import argparse
    import sys

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "effects",
        nargs="?",
        type=Path,
        default=Path("docs/research/ensemble/results/effects.csv"),
    )
    with cli.parse_args().effects.open(newline="") as src:
        records = list(decisions(csv.DictReader(src)))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(records[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)
