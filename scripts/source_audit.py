"""Prepare a private source worksheet. No model calls, labels or remote requests."""

import argparse
import csv
import json
from bisect import bisect_left
from collections import defaultdict
from html import escape
from math import comb
from pathlib import Path
from random import Random

from arxiv_table_inventory import DIGEST, inventory

SEED = 20261225
N, SAMPLE, NEED = 1785, 60, 620


def panel(candidates):
    by_id = defaultdict(list)
    for key in sorted(candidates):
        by_id[key.split("_table_")[0]].append(key)
    if len(by_id) != N:
        raise ValueError("The source population changed")
    return {key: by_id[key] for key in Random(SEED).sample(sorted(by_id), SAMPLE)}


def remaining_interval(k):
    """Exact equal-tail 95% interval for successes among the N - SAMPLE unseen IDs."""
    if not 0 <= k <= SAMPLE:
        raise ValueError("Invalid number of eligible papers")

    # Invert P(X >= k) >= 0.025 at total K = k + remaining. The numerator
    # is nondecreasing in remaining. Use the same lower bound on failures
    # to get the upper bound on successes. All comparisons are exact.
    denom = comb(N, SAMPLE)
    unseen = N - SAMPLE

    def lower(hits):
        def scaled_tail(remaining):
            total = hits + remaining
            return 40 * sum(
                comb(total, j) * comb(N - total, SAMPLE - j)
                for j in range(hits, SAMPLE + 1)
            )

        return bisect_left(range(unseen + 1), denom, key=scaled_tail)

    return lower(k), unseen - lower(SAMPLE - k)


def decision(k):
    """Compare the interval to a planning example, without setting study size."""
    low, high = remaining_interval(k)
    if low >= NEED:
        return "enough"
    if high < NEED:
        return "short"
    return "uncertain"


def render_table(rows):
    def row(values, tag):
        cells = "".join(f"<{tag}>{escape(v)}</{tag}>" for v in values)
        return f"<tr>{cells}</tr>"

    body = "".join(row(values, "td") for values in rows[1:])
    return f'<div class="grid"><table><thead>{row(rows[0], "th")}</thead><tbody>{body}</tbody></table></div>'


def prepare(path, out):
    candidates = {}
    counts = inventory(path, candidates)
    sample = panel(candidates)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    artifacts = {
        "source_sha256": DIGEST,
        "seed": SEED,
        "counts": counts,
        "sample": sample,
        "planning_example": {
            "need_after_excluding_audit": NEED,
            "maximum_short": max(
                k for k in range(SAMPLE + 1) if decision(k) == "short"
            ),
            "minimum_enough": min(
                k for k in range(SAMPLE + 1) if decision(k) == "enough"
            ),
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(artifacts, indent=2) + "\n", encoding="utf-8"
    )
    sections, links = [], []
    with (out / "worksheet.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "index",
                "paper",
                "source",
                "table_ids",
                "status",
                "chosen_table",
                "rows",
                "target",
                "other_columns",
                "units_and_direction",
                "exclusion_or_notes",
                "reviewer",
            ]
        )
        for i, (paper, keys) in enumerate(sample.items(), start=1):
            url = f"https://arxiv.org/abs/{paper}"
            writer.writerow([i, "arXiv:" + paper, url, " ".join(keys)] + [""] * 8)
            links.append(f'<a href="#p{i}">{i:02}</a>')
            tables = "".join(
                f"<h3>{key}</h3>{render_table(candidates[key])}" for key in keys
            )
            sections.append(
                f'<article id="p{i}"><h2><span>{i:02} / {SAMPLE}</span> &nbsp; '
                f'<a href="{url}" target="_blank" rel="noreferrer">arXiv {paper} ↗</a></h2>'
                f'{tables}<a href="#start">Back to index ↑</a></article>'
            )
    template = Path(__file__).with_name("source_audit.html").read_text(encoding="utf-8")
    html = template.replace("<!-- INDEX -->", "".join(links)).replace(
        "<!-- TABLES -->", "\n".join(sections)
    )
    (out / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train", type=Path)
    cli.add_argument(
        "--out",
        required=True,
        type=Path,
        help="New local directory for private review material",
    )
    args = cli.parse_args()
    prepare(args.train, args.out)
