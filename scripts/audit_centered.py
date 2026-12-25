"""Replay centered decisions from literal prompts and raw replies, using only stdlib."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from random import Random
from typing import NamedTuple

NUMBER = re.compile(r"[+-]?(?:\d+|\d*\.\d+)")
QUESTION = "Is the claim supported by this table? Answer only YES or NO."


class Source(NamedTuple):
    index: int
    caption: str
    lower: bool
    columns: dict  # task -> {method: printed value}
    target: str
    claimant: str
    first: str


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return data


def _records(path):
    with path.open() as stream:
        for i, line in enumerate(stream, 1):
            record = json.loads(line, object_pairs_hook=_unique)
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("request_id"), str)
                or not record["request_id"]
            ):
                raise ValueError(f"Invalid record in {path} line {i}")
            yield record["request_id"], record


def _source(case, seat):
    methods, tasks, values = case["methods"], case["tasks"], case["values"]
    labels = [*methods, *tasks, case["metric"], case["paper"]]
    if (
        type(case["index"]) is not int
        or case["index"] < 1
        or case["better"] not in ("higher", "lower")
        or any(
            not isinstance(s, str) or not s.strip() or re.search(r"[\r\n|]", s)
            for s in labels
        )
        or not all(isinstance(v, list) for v in (methods, tasks, values, *values))
        or len(methods) != 2
        or len(set(methods)) != 2
        or len(tasks) != 3
        or len(set(tasks)) != 3
        or len(values) != 2
        or any(len(row) != 3 for row in values)
        or any(not NUMBER.fullmatch(v) for row in values for v in row)
    ):
        raise ValueError("Malformed source table")
    lower = case["better"] == "lower"
    caption = f"Metric: {case['metric']}. {case['better'].title()} is better."
    columns, winners = {}, {}
    choose = min if lower else max
    for task, pair in zip(tasks, zip(*values, strict=True), strict=True):
        if Decimal(pair[0]) == Decimal(pair[1]):
            raise ValueError("Tied source scores")
        columns[task] = dict(zip(methods, pair, strict=True))
        winners[task] = choose(columns[task], key=lambda m: Decimal(columns[task][m]))
    for task in tasks:
        if len({winners[t] for t in tasks if t != task}) == 2:
            winner = winners[task]
            loser = next(m for m in methods if m != winner)
            return Source(
                case["index"],
                caption,
                lower,
                columns,
                task,
                loser,
                (loser, winner)[seat],
            )
    raise ValueError("No target with opposing distractors")


def _parse(row, src):
    """Infer the experimental cell by undoing row, header and value permutations."""
    lines = row["prompt"].split("\n")
    if lines.pop(0) != src.caption:
        raise ValueError("Incorrect metric or direction")
    keyed = lines[0].startswith("Task key:")
    labels = (
        dict(zip("XYZ", src.columns, strict=True))
        if keyed
        else {t: t for t in src.columns}
    )
    if keyed and lines.pop(0) != "Task key: " + ", ".join(
        f"{k} = {v}" for k, v in labels.items()
    ):
        raise ValueError("Incorrect task key")

    body = tuple(lines[:3])
    header, a, b = (line.split(" | ") for line in body)
    names = (a[0], b[0])
    if (
        header[0] != "Method"
        or set(header[1:]) != labels.keys()
        or set(names) != src.columns[src.target].keys()
        or any(len(r) != 4 for r in (header, a, b))
    ):
        raise ValueError("Broken table labels or dimensions")
    tasks = [labels[k] for k in header[1:]]
    pos = tasks.index(src.target)
    target = header[pos + 1]
    mirror = names[0] != src.first
    if (mirror + keyed + (pos != 1)) > 1:
        raise ValueError("Combined interventions")
    mode = "mirror" if mirror else "key" if keyed else ("first", "main", "last")[pos]

    # Check the actual printed strings. Only a within-column exchange is allowed.
    changed, winners = set(), {}
    for j, task in enumerate(tasks, 1):
        original = tuple(src.columns[task][m] for m in names)
        pair = a[j], b[j]
        if pair == original[::-1]:
            changed.add(task)
        elif pair != original:
            raise ValueError("Changed or misplaced table values")
        best = (min if src.lower else max)(pair, key=Decimal)
        winners[task] = names[pair.index(best)]

    tail = lines[3:]
    instruction = (
        f"Copy the two values in the {target} column in table row order. "
        "Reply only with the two numbers separated by | (first row then second row)."
    )
    if tail == [instruction]:
        procedure, claimant = "copy", src.claimant
    else:
        procedure = "repeat" if row["request_id"].endswith("-repeat") else "direct"
        for x, y in (names, names[::-1]):
            if tail == [f"Claim: {x} scored better than {y} on {target}.", QUESTION]:
                claimant = x
                break
        else:
            raise ValueError("Malformed question, claim or target")

    truth = winners[src.target] == claimant
    outer = [t for t in tasks if t != src.target]
    if len(set(winners.values())) == 1:
        if (
            outer != [t for t in src.columns if t != src.target]
            or claimant != src.claimant
        ):
            raise ValueError("Incorrect agreement control")
        variant, order, canonical = "win" if truth else "lose", "single", False
    else:
        if changed:
            if changed != {src.target} or claimant != src.claimant:
                raise ValueError("Incorrect decisive edit")
            variant = "edit"
        else:
            variant = "false" if claimant == src.claimant else "reverse"
        order = "early" if winners[outer[0]] == claimant else "late"
        left, right = [k.casefold() for k in header[1:] if k != target]
        canonical = left < right

    if (procedure == "repeat" and (mode, variant) != ("main", "false")) or (
        mode not in ("main", "mirror")
        and (procedure != "direct" or variant not in ("false", "edit"))
    ):
        raise ValueError("Unexpected condition")
    parsed = {
        "request_id": f"{src.index:03}-{mode}-{variant}-{order}-{procedure}",
        "paper": row["paper"],
        "mode": mode,
        "variant": variant,
        "order": order,
        "procedure": procedure,
        "target": pos,
        "claim_row": names.index(claimant),
        "truth": truth,
        "lower": src.lower,
        "canonical": canonical,
        "gold": [a[pos + 1], b[pos + 1]],
        "prompt": row["prompt"],
    }
    if json.dumps(row, sort_keys=True) != json.dumps(parsed, sort_keys=True):
        raise ValueError("Prompt and metadata disagree")
    return parsed, (row["paper"], body, target)


def requests(cases_path, path):
    cases = json.loads(cases_path.read_text(), object_pairs_hook=_unique)
    if not isinstance(cases, list) or not 1 <= len(cases) <= 40:
        raise ValueError("Expected 1 to 40 cases")
    seats = [i % 2 for i in range(len(cases))]
    Random(1103).shuffle(seats)
    sources = {}
    previous = 0
    for case, seat in zip(cases, seats, strict=True):
        try:
            src = _source(case, seat)
        except (KeyError, TypeError) as e:
            raise ValueError("Malformed case") from e
        if case["paper"] in sources or src.index <= previous:
            raise ValueError("Duplicate paper or incorrect draw order")
        sources[case["paper"]] = src
        previous = src.index

    panel, copies, tables = {}, {}, {}
    for rid, row in _records(path):
        if rid in panel:
            raise ValueError(f"Duplicate request {rid}")
        try:
            q, table = _parse(row, sources[row["paper"]])
        except (KeyError, TypeError, IndexError, AttributeError, ValueError) as e:
            raise ValueError(f"Invalid request {rid}: {e}") from e
        panel[rid] = q
        if q["procedure"] == "copy":
            if table in copies:
                raise ValueError(f"Repeated copy of {rid}")
            copies[table] = rid
        elif q["procedure"] == "direct" and q["mode"] in ("main", "mirror"):
            tables[rid] = table

    # Per paper: 16 main, 14 mirror, 4 each key/first/last. Each unchanged
    # table is shared by opposite claims, with opposite early/late labels.
    if len(panel) != 42 * len(cases) or set(tables.values()) != copies.keys():
        raise ValueError("Incomplete request grid or unmatched copy")
    return panel, {rid: copies[table] for rid, table in tables.items()}


def _extract(text):
    values = [v.strip().removesuffix("%") for v in text.split("|")]
    if len(values) == 2 and all(NUMBER.fullmatch(v) for v in values):
        return tuple(map(Decimal, values))
    return None


def _decision(pair, q):
    if not pair or pair[0] == pair[1]:
        return None
    winner = (min if q["lower"] else max)(pair)
    return "YES" if pair[q["claim_row"]] == winner else "NO"


def _summarize(decisions):
    papers = {key[0] for key in decisions}
    out = {"n": len(decisions), "missing": sum(v is None for v in decisions.values())}
    for variant in ("false", "edit", "reverse"):
        pairs = Counter(
            (decisions[p, variant, "early"], decisions[p, variant, "late"])
            for p in papers
        )
        out[variant] = {
            "early_yes": sum(n for (a, b), n in pairs.items() if a == "YES"),
            "late_yes": sum(n for (a, b), n in pairs.items() if b == "YES"),
            "early_invalid": sum(n for (a, b), n in pairs.items() if a is None),
            "late_invalid": sum(n for (a, b), n in pairs.items() if b is None),
            "early_only": pairs["YES", "NO"],
            "late_only": pairs["NO", "YES"],
            "discordant": pairs["YES", "NO"] + pairs["NO", "YES"],
            "invalid_pairs": sum(n for pair, n in pairs.items() if None in pair),
        }
    edits = Counter(
        (decisions[p, "false", o], decisions[p, "edit", o])
        for p in papers
        for o in ("early", "late")
    )
    out["edit_transitions"] = {
        f"{a}_{b}": edits[a, b] for a in ("NO", "YES") for b in ("NO", "YES")
    }
    out["edit_transitions"]["invalid"] = sum(
        n for pair, n in edits.items() if None in pair
    )
    correct = sum(
        decisions[p, variant, "single"] == answer
        for p in papers
        for variant, answer in (("win", "YES"), ("lose", "NO"))
    )
    total = len(papers) * 2
    out["agreement"] = {"n": total, "correct": correct, "accuracy": correct / total}
    return out


def _model(panel, copies, outcomes):
    hosted = outcomes.keys() == {k for k, q in panel.items() if q["mode"] == "main"}
    if not hosted and outcomes.keys() != {
        k for k, q in panel.items() if q["procedure"] != "repeat"
    }:
        raise ValueError("Incomplete or unexpected outcome coverage")
    direct, extracted, decisions = {}, {}, {}
    exact = 0
    for rid, row in outcomes.items():
        q = panel[rid]
        if hosted or q["procedure"] == "copy":
            text = row.get("text")
            if not isinstance(text, str):
                raise ValueError(f"Missing text at {rid}")
            if q["procedure"] == "copy":
                pair = _extract(text)
                extracted[rid] = pair
                if q["mode"] == "main":
                    exact += pair == tuple(map(Decimal, q["gold"]))
                continue
            answer = text.strip().upper()
            if answer not in ("YES", "NO"):
                answer = None
        else:
            y, n = row.get("logp_yes"), row.get("logp_no")
            if not all(type(v) in (float, int) and -math.inf < v <= 0 for v in (y, n)):
                raise ValueError(f"Invalid log probability at {rid}")
            answer = "YES" if y > n else "NO"
            if answer != row.get("verdict"):
                raise ValueError(f"Verdict disagrees with scores at {rid}")
        if q["mode"] == "main" and q["procedure"] == "direct":
            direct[q["paper"], q["variant"], q["order"]] = answer

    for rid, copy_id in copies.items():
        q = panel[rid]
        if q["mode"] == "main":
            decisions[q["paper"], q["variant"], q["order"]] = _decision(
                extracted[copy_id], q
            )
    pairs = [pair for rid, pair in extracted.items() if panel[rid]["mode"] == "main"]
    return {
        "hosted": hosted,
        "direct": _summarize(direct),
        "copy": _summarize(decisions),
        "extractions": {
            "n": len(pairs),
            "exact": exact,
            "invalid": pairs.count(None),
            "ties": sum(v is not None and v[0] == v[1] for v in pairs),
        },
    }


def audit(cases_path, requests_path, paths=()):
    panel, copies = requests(cases_path, requests_path)
    models = defaultdict(dict)
    for path in paths:
        if not path.stat().st_size:
            raise ValueError(f"Empty outcomes at {path}")
        for rid, row in _records(path):
            model = row.get("model", path.stem)
            if not isinstance(model, str) or not model.strip():
                raise ValueError("Missing model name")
            if rid in models[model]:
                raise ValueError(f"Duplicate outcome {model}/{rid}")
            models[model][rid] = row
    return {
        "papers": len(panel) // 42,
        "requests": len(panel),
        "models": {
            m: _model(panel, copies, outcomes) for m, outcomes in models.items()
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path)
    cli.add_argument("requests", type=Path)
    cli.add_argument("outcomes", type=Path, nargs="*")
    args = cli.parse_args()
    print(json.dumps(audit(args.cases, args.requests, args.outcomes), indent=2))
