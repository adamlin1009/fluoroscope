"""Build an outcome-free source worksheet for a human reviewer."""

import argparse
import csv
from pathlib import Path
from random import Random

import crossover_io as io
from centered_inputs import requests

MATERIAL = Path("docs/research/centered")


def prepare(dest):
    cases = io.read(MATERIAL / "cases.json")
    rows = requests(cases)
    selected = {
        r["paper"]: r
        for r in rows
        if r["mode"] == "main"
        and r["variant"] == "false"
        and r["order"] == "early"
        and r["procedure"] == "direct"
    }
    rng = Random(1106)
    rng.shuffle(cases)
    lines = [
        """# Source check

Review only these files and the cited source versions before recording your judgment.
Each card reproduces a comparison in the original source order. The claim direction has been randomized for review.
We compare the reported scores only. We make no claim of statistical significance.

1. Check the method labels, common setting, task names, metric, direction and six printed scores against the cited table. Confirm that the tasks can be reordered independently. Check for aggregates and overlapping tasks.
2. Record the target values in displayed row order from the original. Decide whether the sentence is supported by the table. Enter YES, NO or UNCLEAR. Keep a separate eligibility decision of PASS, FAIL or UNCLEAR.
3. Record the source revision, name or reviewer ID, UTC date and reasons for any ambiguity in worksheet.csv. Preserve the initial decisions before reviewing any differences.

"""
    ]
    dest.mkdir(parents=True)
    with (dest / "worksheet.csv").open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "card",
                "revision",
                "first_value",
                "second_value",
                "claim_supported",
                "eligible",
                "notes",
                "reviewer",
                "utc_date",
            ]
        )
        for i, c in enumerate(cases, 1):
            r = selected[c["paper"]]
            target = r["prompt"].splitlines()[1].split(" | ")[2]
            a, b = rng.sample(c["methods"], 2)
            table = [" | ".join(["Method", *c["tasks"]]), "--- | --- | --- | ---"]
            table.extend(
                " | ".join([m, *v])
                for m, v in zip(c["methods"], c["values"], strict=True)
            )
            lines.extend(
                [
                    f"## Card {i}",
                    f"[Source]({c['source']}) · {c['locator']}",
                    f"{c['metric']} · {c['better']} is better.",
                    "\n".join(table),
                    f"**Claim**  {a} scored better than {b} on {target}.",
                ]
            )
            w.writerow([i, *[""] * 8])
    (dest / "cards.md").write_text("\n\n".join(lines).rstrip() + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("new_folder", type=Path)
    prepare(cli.parse_args().new_folder)
