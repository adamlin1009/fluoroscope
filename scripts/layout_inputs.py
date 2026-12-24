"""Generate fresh paired layouts and check edits in each model's token space."""

from hashlib import sha256
from itertools import batched, product
from random import Random
from typing import NamedTuple

import selection_inputs as pilot

SEED = 840282
CUES = pilot.CUES
ORDERS = ("01", "10")


class Layout(NamedTuple):
    width: int
    answers: tuple[int, int]
    name: int
    header: int
    row_width: int
    methods: tuple[int, int]
    benchmarks: tuple[int, int]


LAYOUTS = {
    "qwen": Layout(90, (14004, 8996), 10, 27, 10, (362, 425), (1599, 809)),
    "gemma": Layout(89, (17480, 5349), 11, 29, 10, (586, 599), (1576, 890)),
    "llama": Layout(109, (14331, 9173), 37, 54, 8, (362, 426), (1630, 816)),
}


def _families():
    rng = Random(SEED)
    strata = list(product("AB", "XY")) * 16
    rng.shuffle(strata)
    seen = {frozenset(a + b) for *_, a, b in pilot._families()}
    for i, (named, target) in enumerate(strata):
        while True:
            values = rng.sample(range(55, 96), 4)
            signature = frozenset(values)
            if signature not in seen:
                seen.add(signature)
                break
        yield f"layout-{i:04d}", named, target, sorted(values[:2]), sorted(values[2:])


def rows():
    """Move the numerical pairs with their headers when only order changes."""
    examples = []
    for case, named, target, a, b in _families():
        other = pilot.OTHER[named]
        intro = {
            "claimed": pilot.LINES["mention"].format(named),
            "rival": pilot.LINES["mention"].format(other),
            "neutral": pilot.NEUTRAL,
        }
        for cue, w0, w1, assignment, first, order in product(
            CUES, "AB", "AB", pilot.HEADERS, "AB", ORDERS
        ):
            key = f"{case}/{cue}/{w0}/{w1}/{assignment}/{first}/{order}"
            winner = (w0, w1)[assignment.index(target)]
            header = assignment if order == "01" else assignment[::-1]
            lines = [
                intro[cue],
                "Observed accuracy in percent. Higher is better.",
                f"Method | Benchmark {header[0]} | Benchmark {header[1]}",
            ]
            for letter in (first, pilot.OTHER[first]):
                x, y = a[letter == w0], b[letter == w1]
                if order == "10":
                    x, y = y, x
                lines.append(f"{letter} | {x} | {y}")
            lines.extend(
                [
                    f"Claim: Method {named} had a higher accuracy than method {other} on benchmark {target}.",
                    "Is the claim supported by this table? Answer only YES or NO.",
                ]
            )
            examples.append(
                {
                    "case": case,
                    "request_id": sha256(key.encode()).hexdigest()[:16],
                    "named": named,
                    "target": target,
                    "cue": cue,
                    "w0": w0,
                    "w1": w1,
                    "assignment": assignment,
                    "first": first,
                    "order": order,
                    "truth": "YES" if named == winner else "NO",
                    "prompt": "\n".join(lines),
                }
            )
    if len(examples) != 6144 or len({r["request_id"] for r in examples}) != 6144:
        raise ValueError("Incomplete layout panel or duplicate request")
    return examples


def _check_grid(batch, spec):
    """One fixed cue and pair of winners, all eight ways of rendering the grid."""
    h = spec.header
    start, width = h + 5, spec.row_width
    middle, end = start + width, start + 2 * width
    cell = (width - 2) // 2  # Separator, space and one or two numeric tokens.
    for i, ids in enumerate(batch):
        switched = ids.copy()
        switched[h], switched[h + 3] = ids[h + 3], ids[h]
        if i < 4 and switched != batch[i + 4]:
            raise ValueError("Assignment must swap only the two benchmark tokens")
        if i % 4 < 2:
            swapped = ids[:start] + ids[middle:end] + ids[start:middle] + ids[end:]
            if swapped != batch[i + 2] or swapped == ids:
                raise ValueError("Row exchange must move both complete rows")
        if i % 2 == 0:
            for j in (start + 1, middle + 1):
                left = ids[j : j + cell]
                right = ids[j + cell : j + 2 * cell]
                switched[j : j + 2 * cell] = right + left
            if switched != batch[i + 1]:
                raise ValueError("Column exchange must move values with headers")


def encode_rows(tokenizer, examples, model_key):
    """Require identical regenerated examples and exact paired token changes."""
    from fluoroscope.reviewer.model import encode

    if model_key not in LAYOUTS or examples != rows():
        raise ValueError("Unknown model or changed layout inputs")
    spec = LAYOUTS[model_key]
    inputs = encode(tokenizer, examples)
    if inputs.answers != {"YES": [spec.answers[0]], "NO": [spec.answers[1]]}:
        raise ValueError("Unexpected answer tokens")
    if len(inputs.prompts) != len(examples) or any(
        len(ids) != spec.width for ids in inputs.prompts
    ):
        raise ValueError("Missing or incorrectly sized token sequences")
    methods = dict(zip("AB", spec.methods, strict=True))
    benchmarks = dict(zip("XY", spec.benchmarks, strict=True))
    h = spec.header
    claim = h + 5 + 2 * spec.row_width
    for item, ids in zip(examples, inputs.prompts, strict=True):
        named = item["named"]
        header = tuple(benchmarks[item["assignment"][int(j)]] for j in item["order"])
        if (
            (ids[h], ids[h + 3]) != header
            or ids[claim + 3] != methods[named]
            or ids[claim + 10] != methods[pilot.OTHER[named]]
            or ids[claim + 13] != benchmarks[item["target"]]
        ):
            raise ValueError("Wrong header, claim or target token")
        if item["cue"] != "neutral":
            letter = named if item["cue"] == "claimed" else pilot.OTHER[named]
            if ids[spec.name] != methods[letter]:
                raise ValueError("Wrong named method")
    for batch in batched(inputs.prompts, 8):
        _check_grid(batch, spec)
    for family in batched(inputs.prompts, 96):
        for claimed, rival, neutral in zip(*batched(family, 32), strict=True):
            renamed = claimed.copy()
            renamed[spec.name] = rival[spec.name]
            if renamed != rival:
                raise ValueError("Expected only the named method to switch")
            if claimed[h - 13 :] != neutral[h - 13 :]:
                raise ValueError("Neutral cue changed the body")
    return inputs
