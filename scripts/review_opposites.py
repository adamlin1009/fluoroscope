"""Review-only checks on the same claim pairs, using the two saved pilots."""

import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import centered_analysis as first
import crossover_io as io
import isolation_analysis as second
import numpy as np
from centered_inputs import parse_copy
from isolation_inputs import key, original


def group(rows):
    """The two opposite claims have the same physical display, including row order."""
    displays = defaultdict(dict)
    for r in rows:
        if r["variant"] not in ("false", "reverse"):
            continue
        caption, header, a, b, _, question = r["prompt"].splitlines()
        pair = displays[r["paper"], caption, header, a, b, question]
        if r["claim_row"] in pair:
            raise ValueError("Duplicate claim")
        pair[r["claim_row"]] = r
    papers = Counter()
    for (paper, *_), pair in displays.items():
        a, b = pair[0], pair[1]
        if (
            a["gold"] != b["gold"]
            or a["truth"] == b["truth"]
            or first.copy_key(a) != first.copy_key(b)
        ):
            raise ValueError("Expected two opposite claims on one table")
        papers[paper] += 1
    if len(displays) != len(rows) // 4 or set(papers.values()) != {4}:
        raise ValueError("Need both orders and both row positions")
    return list(displays.values())


def response(r, arm, new, old):
    if arm == "full":
        return first.direct_value(new[key(r, arm)]), None
    p = new[key(r, arm)] if arm == "implied" else old[first.copy_key(r)]
    return first.copy_value(p, r), first.identify(parse_copy(p["text"]), r)


def pair_counts(pairs, arm, new, old, draws):
    counts = Counter()
    polarity = defaultdict(list)
    for pair in pairs:
        # Orient the pair by the first-mentioned method's row.
        (a, x), (b, y) = [response(pair[i], arm, new, old) for i in (0, 1)]
        positive = pair[0]["truth"]
        if a < 0 or b < 0:
            tag = "invalid"
        elif a != b:
            tag = "both_correct" if a == positive else "both_wrong"
        else:
            tag = ("yes" if a else "no") + ("_winner1" if positive else "_winner2")
        counts[tag] += 1
        counts["exact_to_reverse"] += int(x == "correct" and y == "reversed")
        counts["reverse_to_exact"] += int(x == "reversed" and y == "correct")
        counts["target_both"] += int(
            x in ("correct", "reversed") and y in ("correct", "reversed")
        )
        score = {
            "yes_winner1": 1,
            "no_winner2": 1,
            "yes_winner2": -1,
            "no_winner1": -1,
        }.get(tag, 0)
        polarity[pair[0]["paper"]].append(score)
    values = np.array(list(polarity.values())).mean(1)
    lo, hi = first.interval(values, draws)
    fields = (
        "both_correct",
        "both_wrong",
        "yes_winner1",
        "yes_winner2",
        "no_winner1",
        "no_winner2",
        "invalid",
    )
    copy_fields = ("exact_to_reverse", "reverse_to_exact", "target_both")
    return {
        "procedure": arm,
        "n": len(pairs),
        **{k: counts[k] for k in fields},
        **{k: counts[k] if arm != "full" else None for k in copy_fields},
        "signed_rate": values.mean(),
        "lo": lo,
        "hi": hi,
    }


def truth_counts(rows, new, draws):
    """Compare original false with edited true for the same claimant and orientation."""
    edits = defaultdict(dict)
    papers = defaultdict(Counter)
    for row in rows:
        if row["claim_row"] != 1 or row["variant"] not in ("false", "edit"):
            continue
        r = new[key(row, "implied")]
        reverse = parse_copy(r["text"]) == tuple(map(Decimal, row["gold"][::-1]))
        edits[row["paper"], row["order"]][row["variant"]] = int(reverse)
    for (paper, _), pair in edits.items():
        papers[paper][pair["false"], pair["edit"]] += 1
    if len(edits) != 2 * draws.shape[1] or any(
        sum(c.values()) != 2 for c in papers.values()
    ):
        raise ValueError("Missing edits")
    difference = np.array([(c[1, 0] - c[0, 1]) / 2 for c in papers.values()])
    lo, hi = first.interval(difference, draws)
    c = sum(papers.values(), Counter())
    return {
        "n": len(edits),
        "false_only": c[1, 0],
        "edited_true_only": c[0, 1],
        "both": c[1, 1],
        "neither": c[0, 0],
        "false_minus_true": difference.mean(),
        "lo": lo,
        "hi": hi,
    }


def replay(out):
    root = Path("docs/research/isolation/observations")
    path = first.DOC / "cases.json"
    plan = second.worker.checked(
        (root / "plan.json").read_bytes(), second.PIN, path.read_bytes()
    )
    second.verify(root, plan)
    cases = io.read(path)
    rows = original(cases)
    pairs = group(rows)
    draws = np.random.default_rng(1105).integers(len(cases), size=(10000, len(cases)))
    tables = defaultdict(list)
    for m in second.worker.layout.ORDER:
        new, old = [
            {r["request_id"]: r for r in first.read_rows(p / f"gpu/{m}.jsonl")}
            for p in (root, first.DOC / "observations")
        ]
        for arm in ("full", "implied", "named"):
            tables["opposites"].append(
                {"model": m, **pair_counts(pairs, arm, new, old, draws)}
            )
        tables["truth"].append({"model": m, **truth_counts(rows, new, draws)})
    out.mkdir(exist_ok=True, parents=True)
    for name, data in tables.items():
        with (out / f"{name}.csv").open("w", newline="") as stream:
            w = csv.DictWriter(stream, list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    replay(parser.parse_args().out)
