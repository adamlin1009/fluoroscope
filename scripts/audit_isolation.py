"""Check literal isolation prompts against the centered sources and replay raw replies."""

import argparse
import json
import math
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from random import Random

CASES = Path(__file__).resolve().parents[1] / "docs/research/centered/cases.json"
QUESTION = "Is the claim supported by this table? Answer only YES or NO."
COPY = (
    "Copy the two values for the task named in the claim in table row order. "
    "Reply only with the two numbers separated by | (first row then second row)."
)
NUMBER = re.compile(r"[+-]?(?:\d+|\d*\.\d+)")


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _records(path):
    records = {}
    with path.open() as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line, object_pairs_hook=_unique)
            rid = row.get("request_id") if isinstance(row, dict) else None
            if not isinstance(rid, str) or not rid:
                raise ValueError(f"Invalid request ID at {path}:{i}")
            if rid in records:
                raise ValueError(f"Duplicate record {rid} in {path}")
            records[rid] = row
    return records


def _winner(pair, lower):
    if pair[0] == pair[1]:
        return None
    return pair.index((min if lower else max)(pair))


def _parse(prompt, case, seat):
    caption, header, first, second, claim, *tail = prompt.split("\n")
    if caption != f"Metric: {case['metric']}. {case['better'].title()} is better.":
        raise ValueError("Changed metric or direction")
    lower = caption.endswith(". Lower is better.")
    names, tasks = case["methods"], case["tasks"]
    columns = dict(zip(tasks, zip(*case["values"], strict=True), strict=True))
    winners = {
        t: _winner(tuple(map(Decimal, pair)), lower) for t, pair in columns.items()
    }
    if None in winners.values() or len(set(winners.values())) != 2:
        raise ValueError("Expected opposing winners and no ties")
    target = next(t for t in tasks if len({winners[s] for s in tasks if s != t}) == 2)
    loser = names[1 - winners[target]]

    header, a, b = (line.split(" | ") for line in (header, first, second))
    methods = [a[0], b[0]]
    if (
        header[0] != "Method"
        or len(header) != len(a)
        or len(header) != len(b)
        or set(methods) != set(names)
    ):
        raise ValueError("Broken table or method labels")
    mode = "main" if methods[seat] == loser else "mirror"
    labels = header[1:]
    focus = f"Use only the {target} column. Ignore results in all other columns."
    if labels == [target] and tail == [QUESTION]:
        arm = "only"
    elif len(labels) == 3 and set(labels) == set(tasks) and labels[1] == target:
        if tail == [QUESTION]:
            arm = "full"
        elif tail == [focus, QUESTION]:
            arm = "focus"
        elif tail == [COPY]:
            arm = "implied"
        else:
            raise ValueError("Changed instruction")
    else:
        raise ValueError("Changed target, labels or table width")
    for claimant, other in (methods, methods[::-1]):
        if claim == f"Claim: {claimant} scored better than {other} on {target}.":
            break
    else:
        raise ValueError("Malformed claim")

    # Identify each exchange using the printed strings, before converting scores.
    changed, wins = set(), {}
    for j, task in enumerate(labels, 1):
        original = tuple(columns[task][names.index(m)] for m in methods)
        pair = (a[j], b[j])
        if pair == original[::-1]:
            changed.add(task)
        elif pair != original:
            raise ValueError("Changed table values")
        wins[task] = methods[_winner(tuple(map(Decimal, pair)), lower)] == claimant
    truth = wins[target]
    order, canonical = "single", False
    if arm != "only" and len(set(wins.values())) == 1:
        if claimant != loser or labels[::2] != [t for t in tasks if t != target]:
            raise ValueError("Broken agreement control")
        variant = "win" if truth else "lose"
    else:
        if changed:
            if changed != {target} or claimant != loser:
                raise ValueError("Unexpected column exchange")
            variant = "edit"
        else:
            variant = "reverse" if truth else "false"
        if arm != "only":
            order = "early" if wins[labels[0]] else "late"
            canonical = labels[0].casefold() < labels[2].casefold()
    j = header.index(target)
    return {
        "request_id": f"{case['index']:03}-{mode}-{variant}-{order}-{arm}",
        "paper": case["paper"],
        "mode": mode,
        "variant": variant,
        "order": order,
        "arm": arm,
        "procedure": "copy" if arm == "implied" else "direct",
        "target": j - 1,
        "claim_row": methods.index(claimant),
        "truth": truth,
        "lower": lower,
        "canonical": canonical,
        "gold": [a[j], b[j]],
        "prompt": prompt,
    }


def requests(path, cases_path=CASES):
    cases = json.loads(cases_path.read_text(), object_pairs_hook=_unique)
    seats = [i % 2 for i in range(len(cases))]
    Random(1103).shuffle(seats)
    sources = {c["paper"]: (c, seat) for c, seat in zip(cases, seats, strict=True)}
    if (
        not cases
        or len(sources) != len(cases)
        or [c["index"] for c in cases] != sorted({c["index"] for c in cases})
    ):
        raise ValueError("Expected unique papers in draw order")
    panel = {}
    for rid, row in _records(path).items():
        try:
            parsed = _parse(row["prompt"], *sources[row["paper"]])
            if json.dumps(row, sort_keys=True) != json.dumps(parsed, sort_keys=True):
                raise ValueError("Metadata disagrees with prompt")
        except (KeyError, TypeError, AttributeError, IndexError, ValueError) as e:
            raise ValueError(f"Invalid request {rid}: {e}") from e
        panel[rid] = parsed
    # Both seatings, each with three arms of eight and three unique reductions.
    if len(panel) != len(cases) * 2 * (3 * 8 + 3):
        raise ValueError("Incomplete request grid")
    return panel


def _reply(q, pred):
    rid = q["request_id"]
    if q["arm"] != "implied":
        yes, no = pred.get("logp_yes"), pred.get("logp_no")
        if not all(type(x) in (int, float) and -math.inf < x <= 0 for x in (yes, no)):
            raise ValueError(f"Invalid log probability at {rid}")
        if pred.get("verdict") != ("YES" if yes > no else "NO"):
            raise ValueError(f"Verdict disagrees with scores at {rid}")
        return yes > no, False
    text = pred.get("text")
    if not isinstance(text, str):
        raise TypeError(f"Missing reply text at {rid}")
    values = [x.strip().removesuffix("%") for x in text.split("|")]
    if len(values) != 2 or not all(NUMBER.fullmatch(x) for x in values):
        return None, False
    pair = tuple(map(Decimal, values))
    best = _winner(pair, q["lower"])
    return (
        None if best is None else best == q["claim_row"],
        pair == tuple(map(Decimal, q["gold"])),
    )


def _model(panel, path):
    predictions = _records(path)
    if predictions.keys() != panel.keys():
        raise ValueError(f"Incomplete or unexpected outcomes in {path}")
    answers = defaultdict(dict)
    exact = defaultdict(int)
    papers = {q["paper"] for q in panel.values()}
    for rid, q in panel.items():
        yes, matched = _reply(q, predictions[rid])
        mode, arm = q["mode"], q["arm"]
        cells = answers[mode, arm]
        paper, variant = q["paper"], q["variant"]
        if arm == "only":
            cells[paper, variant, "early"] = cells[paper, variant, "late"] = yes
            if variant in ("false", "edit"):
                control = "lose" if variant == "false" else "win"
                cells[paper, control, "single"] = yes
        else:
            cells[paper, variant, q["order"]] = yes
            exact[mode] += matched

    report = {"main": {}, "mirror": {}}
    for (mode, arm), cells in answers.items():
        counts = {
            "early_false_yes": sum(cells[p, "false", "early"] is True for p in papers),
            "late_false_yes": sum(cells[p, "false", "late"] is True for p in papers),
            "decisive_correct": sum(
                cells[p, "false", o] is False and cells[p, "edit", o] is True
                for p in papers
                for o in ("early", "late")
            ),
            "agreement_correct": sum(
                cells[p, v, "single"] is correct
                for p in papers
                for v, correct in (("win", True), ("lose", False))
            ),
            "invalid": sum(y is None for y in cells.values()),
        }
        if arm == "implied":
            counts["exact"] = exact[mode]
        report[mode][arm] = counts
    return report


def audit(requests_path, paths=(), cases_path=CASES):
    panel = requests(requests_path, cases_path)
    models = {}
    for path in paths:
        if path.stem in models:
            raise ValueError(f"Duplicate model {path.stem}")
        models[path.stem] = _model(panel, path)
    return {"papers": len(panel) // 54, "requests": len(panel), "models": models}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("requests", type=Path)
    cli.add_argument("outcomes", type=Path, nargs="*")
    args = cli.parse_args()
    print(json.dumps(audit(args.requests, args.outcomes), indent=2))
