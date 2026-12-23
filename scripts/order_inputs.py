"""Permute paired run values while keeping headers, claims and cues fixed."""

from collections import Counter
from hashlib import sha256
from itertools import batched, permutations

import wording_inputs as wording
from check_run_positions import evidence

ORDERS = tuple(map("".join, permutations("123")))
# Each two-digit accuracy occupies two Qwen tokens, starting at these offsets.
STARTS = ((41, 45, 49), (55, 59, 63))


def _permuted(prompt, order):
    lines = prompt.split("\n")
    for i in (3, 4):
        cells = lines[i].split(" | ")
        lines[i] = " | ".join([cells[0], *(cells[int(j)] for j in order)])
    return "\n".join(lines)


def panels(parent_rows):
    """Retain the complete set of strict one-dissenter crossover tables."""
    original = wording.panels(parent_rows)["original"]
    counts = Counter()
    rows = []
    for quartet in batched(original, 4):
        case = quartet[0]
        values, source = evidence(case["prompt"], case["named"], case["truth"])
        if not source:
            continue
        counts[case["truth"]] += 1
        for order in ORDERS:
            for row in quartet:
                parent = row["request_id"]
                key = sha256(f"order/{parent}/{order}".encode()).hexdigest()[:16]
                rows.append(
                    {
                        **row,
                        "prompt": _permuted(row["prompt"], order),
                        "parent_id": parent,
                        "request_id": key,
                        "order": order,
                        "position": order.index(str(source)) + 1,
                        "size": -values[f"run{source}"],
                    }
                )
    if counts != {"NO": 54, "YES": 49} or len({r["request_id"] for r in rows}) != 2472:
        raise ValueError("Unexpected order panel coverage")
    return {"orders": rows}


def encode_panels(tokenizer, groups):
    """Match every token to the identity order except the six permuted numbers."""
    from fluoroscope.reviewer.model import encode

    if set(groups) != {"orders"} or len(groups["orders"]) != 2472:
        raise ValueError("Incomplete order panel")
    rows = groups["orders"]
    inputs = encode(tokenizer, rows)
    if inputs.answers != {"YES": [14004], "NO": [8996]}:
        raise ValueError("Unexpected answer tokens")
    for block in batched(zip(rows, inputs.prompts, strict=True), 24):
        for i, (row, ids) in enumerate(block):
            source, ref = block[i % 4]
            order = ORDERS[i // 4]
            if (
                row["order"] != order
                or row["parent_id"] != source["parent_id"]
                or row["prompt"] != _permuted(source["prompt"], order)
                or row["position"] != order.index(str(source["position"])) + 1
                or row["size"] != source["size"]
            ):
                raise ValueError("Incorrectly paired permutation")
            letter = row["named"]
            if row["direction"] == "other":
                letter = wording.OTHER[letter]
            if len(ids) != 102 or ids[10] != wording.LETTERS[letter]:
                raise ValueError("Unexpected prompt width or method position")
            expected = ref.copy()
            for line, starts in zip(
                source["prompt"].splitlines()[3:5], STARTS, strict=True
            ):
                cells = line.split(" | ")
                for start, j in zip(starts, order, strict=True):
                    expected[start : start + 2] = [15 + int(d) for d in cells[int(j)]]
            if ids != expected:
                raise ValueError("Changed tokens outside paired run permutation")
    return {"orders": inputs}
