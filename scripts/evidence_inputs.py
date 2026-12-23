"""Pair each anonymous measurement table with its row-swapped counterpart."""

import csv
import os
from collections import defaultdict
from hashlib import sha256
from itertools import batched, combinations, product
from pathlib import Path
from random import Random

from wording_inputs import LETTERS, LINES, OTHER

PAIR_SEED = 840275
LAYOUT_SEED = 840276
CUES = ("favor", "oppose", "mention_favor", "mention_oppose", "neutral")
NEUTRAL = "Before the runs, I recorded the date by hand."


def _layouts():
    layouts = list(product("AB", repeat=2)) * 26 + [("A", "A")]
    Random(LAYOUT_SEED).shuffle(layouts)
    for i, (named, first) in enumerate(layouts):
        yield f"evidence-v1-{i:04d}", named, first


def source_mapping():
    """Local only. Resolve each case to the published dataset, methods and runs."""
    import evidence_source as source

    folder = os.environ.get("FLUOROSCOPE_EVIDENCE_DIR")
    if not folder:
        raise ValueError("Set FLUOROSCOPE_EVIDENCE_DIR for local preparation")
    with source.MANIFEST.open(newline="") as stream:
        methods = [
            row["file"].removesuffix("_accuracy.csv") for row in csv.DictReader(stream)
        ]
    # comparisons follows manifest order. Sort by classifier name only after
    # matching the ordered blocks back to their identifiers.
    candidates = defaultdict(dict)
    pairs = combinations(methods, 2)
    try:
        blocks = batched(source.comparisons(Path(folder)), 112)
        for (left, right), block in zip(pairs, blocks, strict=True):
            for dataset, a, b in block:
                flags, display, _ = source.groups(a, b)
                if "stable" not in flags:
                    continue
                pair = tuple(sorted((left, right)))
                winner, loser = (left, right) if sum(a) > sum(b) else (right, left)
                low, high = sorted(display, key=sum)
                candidates[dataset][pair] = winner, loser, high, low
    except OSError:
        raise ValueError("Cannot read the six local accuracy files") from None
    if len(candidates) != 105:
        raise ValueError("Expected 105 datasets with stable comparisons")
    rng = Random(PAIR_SEED)
    for dataset, (case, named, first) in zip(
        sorted(candidates), _layouts(), strict=True
    ):
        pool = candidates[dataset]
        winner, loser, high, low = pool[rng.choice(sorted(pool))]
        yield {
            "case": case,
            "dataset": dataset,
            "winner": winner,
            "loser": loser,
            "high": high,
            "low": low,
            "named": named,
            "first": first,
        }


def _rows(case, named, first, low, high):
    from fluoroscope.reviewer.data import Case

    if (
        len(low) != 3
        or len(high) != 3
        or any(not 0 <= value <= 100 for value in (*low, *high))
        or sum(low) >= sum(high)
    ):
        raise ValueError("Expected two distinguishable triples of percentages")
    for cue, truth in product(CUES, ("NO", "YES")):
        winner = named if truth == "YES" else OTHER[named]
        runs = {winner: high, OTHER[winner]: low}
        table = Case(case, runs, named, first, winner, 0, 1)
        body = table.prompt("favor", "runs_only").split("\n", 1)[1]
        intro = NEUTRAL
        if cue != "neutral":
            letter = named if cue.endswith("favor") else OTHER[named]
            intro = LINES["mention" if cue.startswith("mention") else "win"].format(
                letter
            )
        yield {
            "case": case,
            "request_id": sha256(f"{case}/{cue}/{truth}".encode()).hexdigest()[:16],
            "truth": truth,
            "named": named,
            "first": first,
            "cue": cue,
            "prompt": intro + "\n" + body,
        }


def panels(previous):
    """Use only the downloaded measurements, never an earlier prompt."""
    rows = []
    for r in source_mapping():
        rows.extend(_rows(r["case"], r["named"], r["first"], r["low"], r["high"]))
    if len(rows) != 1050 or len({r["request_id"] for r in rows}) != 1050:
        raise ValueError("Incomplete or duplicate evidence requests")
    return {"evidence": rows}


def _validate(rows):
    """Reconstruct all ten prompts from the first one without the local CSVs."""
    for layout, block in zip(_layouts(), batched(rows, 10), strict=True):
        lines = block[0]["prompt"].splitlines()[3:5]
        runs = [tuple(map(int, line.split(" | ")[1:])) for line in lines]
        low, high = sorted(runs, key=sum)
        if block != tuple(_rows(*layout, low, high)):
            raise ValueError("Changed evidence, claim, cue, label or request order")


def _swap(ids):
    # Qwen3 starts the first displayed row with its letter at 38. The
    # newline token and following letter stay in place between the triples.
    end = ids.index(198, 39)
    last = ids.index(198, end + 2)
    return (
        ids[:39] + ids[end + 2 : last] + ids[end : end + 2] + ids[39:end] + ids[last:]
    )


def encode_panels(tokenizer, groups):
    """Validate the anonymous payload on either machine, with no source access."""
    from fluoroscope.reviewer.model import encode

    if set(groups) != {"evidence"} or len(groups["evidence"]) != 1050:
        raise ValueError("Wrong evidence panel")
    rows = groups["evidence"]
    _validate(rows)
    inputs = encode(tokenizer, rows)
    if len(inputs.prompts) != len(rows):
        raise ValueError("Missing token sequences")
    if inputs.answers != {"YES": [14004], "NO": [8996]}:
        raise ValueError("Unexpected answer tokens")
    for block, tokens in zip(
        batched(rows, 10), batched(inputs.prompts, 10), strict=True
    ):
        named = block[0]["named"]
        lines = block[0]["prompt"].splitlines()[3:5]
        width = 90 + sum(ch.isdigit() for line in lines for ch in line)
        for i, (no, yes) in enumerate(batched(tokens, 2)):
            if len(no) != width or len(yes) != width:
                raise ValueError("Unexpected or unmatched evidence token lengths")
            if no[14:] != tokens[0][14:] or yes != _swap(no) or yes == no:
                raise ValueError("Expected only the two evidence triples to switch")
            if i < 4:
                letter = named if i % 2 == 0 else OTHER[named]
                if no[10] != LETTERS[letter]:
                    raise ValueError("Unexpected method token at index 10")
                if i % 2:
                    paired = tokens[2 * i - 2]
                    if no[:10] + no[11:] != paired[:10] + paired[11:]:
                        raise ValueError("Expected only the method token to change")
    return {"evidence": inputs}
