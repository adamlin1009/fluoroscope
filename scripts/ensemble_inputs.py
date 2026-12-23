"""Complete the six-order panel with the tables excluded from order-v1."""

from collections import Counter
from hashlib import sha256
from itertools import batched

import order_inputs as order
import wording_inputs as wording
from check_run_positions import evidence


def _variant(row, permutation):
    parent = row.get("parent_id", row["request_id"])
    return {
        **row,
        "prompt": order._permuted(row["prompt"], permutation),
        "parent_id": parent,
        "request_id": sha256(f"order/{parent}/{permutation}".encode()).hexdigest()[:16],
        "order": permutation,
        "position": 0,
        "size": 0,
    }


def panels(parent_rows):
    """Keep all six permutations, including repeats of identical observations."""
    original = wording.panels(parent_rows)["original"]
    counts = Counter()
    rows = []
    for quartet in batched(original, 4):
        case = quartet[0]
        _, source = evidence(case["prompt"], case["named"], case["truth"])
        if source:
            continue
        counts[case["truth"]] += 1
        rows.extend(_variant(row, k) for k in order.ORDERS for row in quartet)
    if counts != {"NO": 46, "YES": 51} or len({r["request_id"] for r in rows}) != 2328:
        raise ValueError("Unexpected complementary order coverage")
    return {"orders": rows}


def encode_panels(tokenizer, groups):
    """Verify ordered metadata and every prompt token against the original order."""
    from fluoroscope.reviewer.model import encode

    if set(groups) != {"orders"} or len(groups["orders"]) != 2328:
        raise ValueError("Incomplete complementary order panel")
    rows = groups["orders"]
    inputs = encode(tokenizer, rows)
    if inputs.answers != {"YES": [14004], "NO": [8996]}:
        raise ValueError("Unexpected answer tokens")
    for block in batched(zip(rows, inputs.prompts, strict=True), 24):
        for i, (row, ids) in enumerate(block):
            original, reference = block[i % 4]
            permutation = order.ORDERS[i // 4]
            if row != _variant(original, permutation):
                raise ValueError("Incorrectly paired permutation")
            letter = row["named"]
            if row["direction"] == "other":
                letter = wording.OTHER[letter]
            if len(ids) != 102 or ids[10] != wording.LETTERS[letter]:
                raise ValueError("Unexpected prompt width or method position")
            expected = reference.copy()
            for line, starts in zip(
                original["prompt"].splitlines()[3:5], order.STARTS, strict=True
            ):
                cells = line.split(" | ")
                for start, j in zip(starts, permutation, strict=True):
                    expected[start : start + 2] = [15 + int(d) for d in cells[int(j)]]
            if ids != expected:
                raise ValueError("Changed tokens outside paired run permutation")
    return {"orders": inputs}
