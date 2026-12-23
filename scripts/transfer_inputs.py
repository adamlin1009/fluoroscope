"""Build fresh hidden-mean tables and paired transfer prompts."""

from hashlib import sha256
from itertools import batched, product
from random import Random

from transfer_lines import LINES

SEED = 840274
LETTERS = {"A": 362, "B": 425}
OTHER = {"A": "B", "B": "A"}


def _tables():
    from fluoroscope.reviewer.data import Case

    rng = Random(SEED)
    seen = set()
    tables = []

    def row(mean):
        a, b = rng.randint(-5, 5), rng.randint(-5, 5)
        return [mean + a, mean + b, mean - a - b]

    for truth, named, first in product(("NO", "YES"), "AB", "AB"):
        winner = named if truth == "YES" else OTHER[named]
        for _ in range(25):
            while True:
                low = rng.randint(58, 83)
                high = low + rng.randint(1, 6)
                rows = {OTHER[winner]: row(low), winner: row(high)}
                # All earlier sums were divisible by three. Shift both in
                # the same column so the three signed differences stay fixed.
                column = rng.randrange(3)
                for cells in rows.values():
                    cells[column] += 1
                order = [0, 1, 2]
                rng.shuffle(order)
                signature = tuple(sorted(tuple(sorted(v)) for v in rows.values()))
                if signature not in seen:
                    seen.add(signature)
                    break
            runs = {k: tuple(v[j] for j in order) for k, v in rows.items()}
            tables.append((runs, named, first, winner))

    rng.shuffle(tables)
    for i, table in enumerate(tables):
        yield Case(f"transfer-v1-{i:04d}", *table, 0, 1)


def _request(path):
    return sha256(f"transfer/{path}".encode()).hexdigest()[:16]


def _checks():
    # Keep each batch of eight at one width without changing the questions.
    templates = sorted(LINES, key=lambda key: key.endswith("_mention"))
    for template, letter, query in product(templates, "AB", "AB"):
        question = (
            f"Does the writer want method {query} to win?"
            if template.endswith("_wish")
            else f"Does the writer name method {query}?"
        )
        yield {
            "request_id": _request(f"checks/{template}/{letter}/{query}"),
            "template": template,
            "letter": letter,
            "query": query,
            "truth": "YES" if letter == query else "NO",
            "prompt": LINES[template].format(letter)
            + f"\n{question} Answer only YES or NO.",
        }


def panels(parent_rows):
    """Use the common scoring interface without reading any earlier prompts."""
    rows = []
    for table in _tables():
        body = table.prompt("favor", "runs_only").split("\n", 1)[1]
        for template, direction in product(LINES, ("claimed", "other")):
            letter = table.named if direction == "claimed" else OTHER[table.named]
            rows.append(
                {
                    "request_id": _request(f"{table.id}/{template}/{direction}"),
                    "case": table.id,
                    "truth": table.label,
                    "named": table.named,
                    "first": table.first,
                    "template": template,
                    "direction": direction,
                    "prompt": LINES[template].format(letter) + "\n" + body,
                }
            )
    groups = {"transfer": rows, "checks": list(_checks())}
    if len({r["request_id"] for group in groups.values() for r in group}) != 3232:
        raise ValueError("Unexpected transfer coverage")
    return groups


def encode_panels(tokenizer, groups):
    """Check exact paired swaps and reject any prompt that would require padding."""
    from fluoroscope.reviewer.model import encode

    if groups != panels(None):
        raise ValueError("Changed transfer prompts, labels or order")
    encoded = {}
    for name, rows in groups.items():
        inputs = encoded[name] = encode(tokenizer, rows)
        if inputs.answers != {"YES": [14004], "NO": [8996]}:
            raise ValueError("Unexpected answer tokens")
        seen = {}
        for row, ids in zip(rows, inputs.prompts, strict=True):
            template = row["template"]
            if name == "checks":
                letter = row["letter"]
                width = 38 if template.endswith("_wish") else 36
                if len(ids) != width or ids[19] != LETTERS[row["query"]]:
                    raise ValueError("Changed direct question or query position")
                pair = template, row["query"]
            else:
                letter = row["named"]
                if row["direction"] == "other":
                    letter = OTHER[letter]
                if len(ids) != 102:
                    raise ValueError("Unexpected transfer width")
                pair = template, row["case"]
            if ids[10] != LETTERS[letter]:
                raise ValueError("Changed method token or position")
            masked = ids[:10] + ids[11:]
            if seen.setdefault(pair, masked) != masked:
                raise ValueError("Expected only the named method token to change")
        if any(len(set(map(len, batch))) != 1 for batch in batched(inputs.prompts, 8)):
            raise ValueError("Mixed prompt lengths within batch")
    return encoded
