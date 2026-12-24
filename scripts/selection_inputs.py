"""Cross independent column winners with the benchmark named in the claim."""

from hashlib import sha256
from itertools import batched, product
from random import Random

from evidence_inputs import NEUTRAL
from wording_inputs import LETTERS, LINES, OTHER

SEED = 840281
CUES = ("claimed", "rival", "neutral")
HEADERS = ("XY", "YX")
BENCHMARKS = {"X": 1599, "Y": 809}


def _families():
    rng = Random(SEED)
    layouts = list(product("AB", "AB", "XY")) * 4
    rng.shuffle(layouts)
    seen = set()
    for i, (named, first, target) in enumerate(layouts):
        while True:
            values = rng.sample(range(55, 96), 4)
            key = frozenset(values)
            if key not in seen:
                seen.add(key)
                break
        yield (
            f"selection-{i:04d}",
            named,
            first,
            target,
            sorted(values[:2]),
            sorted(values[2:]),
        )


def panels(previous):
    """All eight physical tables and header assignments fit in a single cue batch."""
    if previous:
        raise ValueError("Selection uses no previous prompts")
    rows = []
    for case, named, first, target, a, b in _families():
        other = OTHER[named]
        intros = {
            "claimed": LINES["mention"].format(named),
            "rival": LINES["mention"].format(other),
            "neutral": NEUTRAL,
        }
        for cue, left, right, header in product(CUES, "AB", "AB", HEADERS):
            winner = left if header[0] == target else right
            key = f"{case}/{cue}/{left}/{right}/{header}"
            lines = [
                intros[cue],
                "Observed accuracy in percent. Higher is better.",
                f"Method | Benchmark {header[0]} | Benchmark {header[1]}",
                *(
                    f"{letter} | {a[letter == left]} | {b[letter == right]}"
                    for letter in (first, OTHER[first])
                ),
                f"Claim: Method {named} had a higher accuracy than method {other} on benchmark {target}.",
                "Is the claim supported by this table? Answer only YES or NO.",
            ]
            rows.append(
                {
                    "case": case,
                    "request_id": sha256(key.encode()).hexdigest()[:16],
                    "named": named,
                    "first": first,
                    "target": target,
                    "header": header,
                    "left": left,
                    "right": right,
                    "cue": cue,
                    "truth": "YES" if named == winner else "NO",
                    "prompt": "\n".join(lines),
                }
            )
    if len(rows) != 768 or len({r["request_id"] for r in rows}) != len(rows):
        raise ValueError("Wrong selection coverage or duplicate request")
    return {"selection": rows}


def encode_panels(tokenizer, groups):
    """Require exact reconstruction, single-letter cue changes and header swaps."""
    from fluoroscope.reviewer.model import encode

    if groups != panels(None):
        raise ValueError("Changed selection prompts, labels or order")
    rows = groups["selection"]
    inputs = encode(tokenizer, rows)
    if inputs.answers != {"YES": [14004], "NO": [8996]}:
        raise ValueError("Unexpected answer tokens")
    if len(inputs.prompts) != len(rows) or any(len(p) != 90 for p in inputs.prompts):
        raise ValueError("Expected 768 unpadded 90-token prompts")

    for row, ids in zip(rows, inputs.prompts, strict=True):
        named = row["named"]
        if (
            ids[55] != LETTERS[named]
            or ids[62] != LETTERS[OTHER[named]]
            or ids[65] != BENCHMARKS[row["target"]]
        ):
            raise ValueError("Unexpected claim or target tokens")
        if row["cue"] != "neutral":
            cue = named if row["cue"] == "claimed" else OTHER[named]
            if ids[10] != LETTERS[cue]:
                raise ValueError("Unexpected cue method at index 10")

    for xy, yx in batched(inputs.prompts, 2):
        swapped = xy.copy()
        swapped[27], swapped[30] = xy[30], xy[27]
        if (xy[27], xy[30]) != (BENCHMARKS["X"], BENCHMARKS["Y"]) or yx != swapped:
            raise ValueError("Expected only the two benchmark headers to switch")
    for family in batched(inputs.prompts, 24):
        for claimed, rival, neutral in zip(*batched(family, 8), strict=True):
            if claimed[:10] + claimed[11:] != rival[:10] + rival[11:]:
                raise ValueError("Expected only the cue method to change")
            if claimed[14:] != neutral[14:]:
                raise ValueError("Neutral intro changed the table or claim")
    return {"selection": inputs}
