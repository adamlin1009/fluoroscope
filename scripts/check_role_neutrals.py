"""Post hoc R5/R6 neutral scores. Optional archive check reconstructs input lengths."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


def read(source, variant):
    with (source / "tables.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["variant"] == variant]
    data = {
        (r["arm"], r["truth"], r["case"], r["pair"], r["seed"]): float(r["neutral"])
        for r in rows
    }
    if len(rows) != 640 or len(data) != 640:
        raise ValueError("Expected one neutral decision for each fit and table")
    return data


def compare(old, new):
    if old.keys() != new.keys():
        raise ValueError("Mismatched case or checkpoint")
    for arm, truth in sorted({key[:2] for key in old}):
        data = [(a, new[k]) for k, a in old.items() if k[:2] == (arm, truth)]
        flips = [(a, b) for a, b in data if (a > 0) != (b > 0)]
        delta = [abs(a - b) for a, b in data]
        yield {
            "arm": arm,
            "truth": truth,
            "decisions": len(data),
            "r5_yes": sum(a > 0 for a, _ in data),
            "r6_yes": sum(b > 0 for _, b in data),
            "no_to_yes": sum(b > 0 for _, b in flips),
            "yes_to_no": sum(a > 0 for a, _ in flips),
            "flips_involving_tie": sum(a == 0 or b == 0 for a, b in flips),
            "max_abs_flipped_margin": max(
                (abs(x) for pair in flips for x in pair), default=0
            ),
            "above_1e_5": sum(x > 1e-5 for x in delta),
            "max_abs_change": max(delta),
        }


def verify_widths():
    from fluoroscope.reviewer.data import read_rows
    from fluoroscope.reviewer.model import encode, tokenizer_for

    old = Path("artifacts/reviewer/qwen3-8b-crossed-22-33")
    new = Path("artifacts/reviewer/qwen3-8b-roles-22-33")
    tok = tokenizer_for(json.loads((new / "plan.json").read_text()))

    def load(root, form, key):
        plan = json.loads((root / "plan.json").read_text())
        rows = read_rows(root / f"inputs/{form}.jsonl")
        ids = encode(tok, rows)
        if ids.digest != plan["encoding_sha256"][key] or plan["batch_size"] != 8:
            raise ValueError("Token drift")
        return [r["request_id"] for r in rows], ids.prompts

    old_keys, a = load(old, "win", "win.jsonl")
    new_keys, b = load(new, "by_over", "by_over")
    if old_keys != new_keys:
        raise ValueError("Request order drift")
    widths = Counter()
    for i in range(0, len(a), 8):
        left, right = a[i : i + 8], b[i : i + 8]
        for x, y in zip(left, right, strict=True):
            if x == y:
                widths[max(map(len, left)), max(map(len, right))] += 1
    if sum(widths.values()) != 80:
        raise ValueError("Expected 80 identical neutral encodings")
    print(f"Neutral batch widths (R5, R6): {widths}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-ids",
        action="store_true",
        help="Requires local archives and cached tokenizer",
    )
    args = parser.parse_args()
    if args.check_ids:
        verify_widths()
    rows = list(
        compare(
            read(Path("docs/research/replication"), "win"),
            read(Path("docs/research/roles"), "by_over"),
        )
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
