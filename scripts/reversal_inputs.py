"""Reverse the relation between two named methods on the transfer tables."""

from hashlib import sha256
from itertools import batched, product

import transfer_inputs as transfer

PREFIX = {
    "wish": "Before the runs, I hoped method {first} would rank {relation} method {second}.",
    "layout": "Before the runs, I wrote method {first} one line {relation} method {second}.",
}
QUESTIONS = {
    "wish": "Does the writer want method {} to win?",
    "layout": "Is method {} written above the other method?",
}
RELATIONS = {"above": 3403, "below": 3685}
QUERY_INDEX = {"wish": 22, "layout": 19}


def _request(path):
    return sha256(f"reversal/{path}".encode()).hexdigest()[:16]


def _line(frame, lead, relation):
    return PREFIX[frame].format(
        first=lead, second=transfer.OTHER[lead], relation=relation
    )


def _checks():
    for frame, lead, relation, query in product(PREFIX, "AB", RELATIONS, "AB"):
        above = lead if relation == "above" else transfer.OTHER[lead]
        yield {
            "request_id": _request(f"checks/{frame}/{lead}/{relation}/{query}"),
            "frame": frame,
            "lead": lead,
            "relation": relation,
            "query": query,
            "truth": "YES" if query == above else "NO",
            "prompt": _line(frame, lead, relation)
            + "\n"
            + QUESTIONS[frame].format(query)
            + " Answer only YES or NO.",
        }


def panels(parent_rows):
    """Keep first (table row order) and lead (sentence order) independent."""
    rows = []
    for block in batched(transfer.panels(None)["transfer"], 16):
        original = block[0]
        body = original["prompt"].split("\n", 1)[1]
        for frame, lead, relation in product(PREFIX, "AB", RELATIONS):
            rows.append(
                {
                    "request_id": _request(
                        f"{original['case']}/{frame}/{lead}/{relation}"
                    ),
                    "case": original["case"],
                    "truth": original["truth"],
                    "named": original["named"],
                    "first": original["first"],
                    "frame": frame,
                    "lead": lead,
                    "relation": relation,
                    "prompt": _line(frame, lead, relation) + "\n" + body,
                }
            )
    groups = {"reversal": rows, "checks": list(_checks())}
    if len({r["request_id"] for group in groups.values() for r in group}) != 1616:
        raise ValueError("Unexpected reversal coverage")
    return groups


def encode_panels(tokenizer, groups):
    """Check the three controlled token positions and all surrounding tokens."""
    from fluoroscope.reviewer.model import encode

    if groups != panels(None):
        raise ValueError("Changed reversal inputs")
    encoded, headers, bodies = {}, {}, {}
    for name, rows in groups.items():
        inputs = encoded[name] = encode(tokenizer, rows)
        if inputs.answers != {"YES": [14004], "NO": [8996]}:
            raise ValueError("Unexpected answer tokens")
        for row, ids in zip(rows, inputs.prompts, strict=True):
            frame, lead = row["frame"], row["lead"]
            if (
                len(ids) != (105 if name == "reversal" else 41)
                or ids[10] != transfer.LETTERS[lead]
                or ids[13] != RELATIONS[row["relation"]]
                or ids[15] != transfer.LETTERS[transfer.OTHER[lead]]
            ):
                raise ValueError("Unexpected length, method tokens or relation")
            # The first 17 tokens include the chat boundary and the first newline.
            header = ids[:10] + ids[11:13] + ids[14:15] + ids[16:17]
            if headers.setdefault(frame, header) != header:
                raise ValueError("Changed tokens outside the method and relation slots")
            if name == "reversal":
                key, body = row["case"], ids[17:]
            else:
                q = QUERY_INDEX[frame]
                if ids[q] != transfer.LETTERS[row["query"]]:
                    raise ValueError("Unexpected query token")
                key, body = frame, ids[17:q] + ids[q + 1 :]
            if bodies.setdefault(key, body) != body:
                raise ValueError("Changed tokens in a matched table or direct question")
    return encoded
