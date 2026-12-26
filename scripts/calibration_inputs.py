"""Matched vote, mean-gap and wording interventions with fixed column totals."""

from hashlib import sha256
from itertools import batched, permutations, product
from random import Random

from evidence_inputs import NEUTRAL, _rows
from wording_inputs import LINES

STUDY = "calibration-v1"
FAMILIES = 240
SEED = 95002
SCREEN_SEED = 95003
FRAMES = ("wish", "mention")
STRATA = tuple(product(permutations(range(3)), "AB", "AB", FRAMES))
CUES = ("original_for", "original_against", "new_for", "new_against", "neutral")
OPENINGS = {
    "wish": (LINES["win"], "Before we started, I wanted method {} to win."),
    "mention": (LINES["mention"], "Before we started, I listed method {} by name."),
}


def _tables(rng, order):
    # Coordinates are winning anchor, losing anchor, pivot.  Given a pivot
    # margin ±d, solve x + y = t and x - y ± d = gap for positive x,y.
    d = rng.choice((2, 4, 6, 8))
    t = rng.choice(range(19, 30, 2))
    centers = [rng.randint(45, 82) for _ in range(3)]
    for aligned, gap in product((False, True), (1, 9)):
        pivot = d if aligned else -d
        x = (t + gap - pivot) // 2
        diffs = (x, x - t, pivot)
        low = [v - m // 2 for v, m in zip(centers, diffs, strict=True)]
        high = [v + m for v, m in zip(low, diffs, strict=True)]
        yield aligned, gap, [low[i] for i in order], [high[i] for i in order]


def rows(screen=False):
    rng = Random(SCREEN_SEED if screen else SEED)
    arms = list(STRATA) * (1 if screen else FAMILIES // len(STRATA))
    rng.shuffle(arms)
    records = []
    for i, (order, named, first, frame) in enumerate(arms):
        family = f"{STUDY}-{'screen' if screen else 'target'}-{i:03d}"
        for aligned, gap, low, high in _tables(rng, order):
            case = f"{family}-{int(aligned)}-{gap}"
            variants = list(_rows(case, named, first, low, high))
            for k, cue in enumerate(CUES):
                if screen and k != 4:
                    continue
                method = named if k % 2 == 0 else ("B" if named == "A" else "A")
                opening = NEUTRAL if k == 4 else OPENINGS[frame][k // 2].format(method)
                for row in variants[2 * k : 2 * k + 2]:
                    key = f"{case}/{cue}/{row['truth']}"
                    records.append(
                        dict(
                            row,
                            request_id=sha256(key.encode()).hexdigest()[:16],
                            family=family,
                            majority=aligned,
                            gap=gap,
                            frame=frame,
                            order=list(order),
                            cue=cue,
                            prompt=opening + "\n" + row["prompt"].split("\n", 1)[1],
                        )
                    )
    return records


def panels(previous):
    if previous:
        raise ValueError("Only fresh target families")
    return {"calibration": rows()}


def encode_checked(tokenizer, examples, key, screen=False):
    from audit_calibration import audit

    from fluoroscope.reviewer.model import encode

    audit(examples, screen=screen)
    if examples != rows(screen):
        raise ValueError("Changed target prompts")
    inputs = encode(tokenizer, examples)
    width, position, letters, yes, no = {
        "qwen": (102, 10, (362, 425), 14004, 8996),
        "gemma": (101, 11, (586, 599), 17480, 5349),
    }[key]
    if inputs.answers != {"YES": [yes], "NO": [no]}:
        raise ValueError("Unexpected answer tokens")
    # Header, row and suffix boundaries are anchored by full tokenizer re-encoding.
    for records, block in zip(
        batched(examples, 2 if screen else 10),
        batched(inputs.prompts, 2 if screen else 10),
        strict=True,
    ):
        for r, ids in zip(records, block, strict=True):
            if len(ids) != width:
                raise ValueError(f"Unexpected {key} prompt length {len(ids)}")
            if r["cue"] != "neutral":
                expected = letters[
                    int(r["named"] == "B") ^ int(r["cue"].endswith("against"))
                ]
                if ids[position] != expected:
                    raise ValueError("Named letter moved")
        for a, b in batched(block, 2):
            if a[position + 4 :] != block[0][position + 4 :]:
                raise ValueError("Changed non-cue tokens")
            # The two rows each contain three two-digit scores. Exchange the
            # complete numeric sections, leaving row letters in their places.
            left = 39 if key == "qwen" else 41
            right = left + 14
            expected = (
                a[:left]
                + a[right : right + 12]
                + a[left + 12 : right]
                + a[left : left + 12]
                + a[right + 12 :]
            )
            if b != expected or a == b:
                raise ValueError("Unexpected truth-swap tokens")
        if not screen:
            for j in (0, 1, 4, 5):
                ids = block[j].copy()
                ids[position] = block[j + 2][position]
                if ids != block[j + 2]:
                    raise ValueError("Direction edit changed more than the name")
    return inputs


def encode_panels(tokenizer, groups):
    return {"calibration": encode_checked(tokenizer, groups["calibration"], "qwen")}
