"""Draw a development sample with the source audit reserved. No inference."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random

from arxiv_table_inventory import inventory
from source_audit import panel


def draw(path):
    candidates = {}
    inventory(path, candidates)
    reserved = set(panel(candidates))
    papers = defaultdict(dict)
    for key, grid in candidates.items():
        paper, tid = key.split("_table_")
        if paper not in reserved:
            papers[paper][int(tid)] = grid
    if len(papers) != 1725:
        raise ValueError("Source pool changed")
    return [
        {
            "index": i,
            "paper": p,
            "tables": {str(t): grid for t, grid in sorted(papers[p].items())},
        }
        for i, p in enumerate(Random(20261226).sample(sorted(papers), 360), 1)
    ]


def sheet(rows):
    lines = []
    for r in rows:
        seen = set()
        for t, grid in r["tables"].items():
            header = "|".join(grid[0])
            if header not in seen:
                lines.append(f"{r['index']} {r['paper']} {t} {header}")
                seen.add(header)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    args.folder.mkdir(exist_ok=False, parents=True)
    rows = draw(args.train)
    (args.folder / "draw.json").write_text(json.dumps(rows, indent=1) + "\n")
    (args.folder / "headers.txt").write_text(sheet(rows))
