"""Change the strength of a victory while fixing all three individual winners."""

from itertools import batched, product
from random import Random

from evidence_inputs import _rows, _swap

SEED = 94131


def rows():
    rng = Random(SEED)
    records = []
    strata = list(product([False, True], range(3), "AB", "AB")) * 6
    rng.shuffle(strata)
    for i, (majority, odd, named, first) in enumerate(strata):
        family = f"placement-v1-{i:03d}"
        sign = 1 if majority else -1
        margins = [sign * rng.randint(5, 8) for _ in range(2)]
        margins.insert(odd, 1 - sum(margins))
        losing = [rng.randint(51, 73) for _ in range(3)]
        winning = [x + m for x, m in zip(losing, margins, strict=True)]
        for gap in (1, 9):
            delta = (gap - 1) // 2
            low, high = losing.copy(), winning.copy()
            low[odd] -= delta
            high[odd] += delta
            for r in _rows(f"{family}-{gap}", named, first, low, high):
                records.append(
                    dict(r, family=family, majority=majority, odd=odd, gap=gap)
                )
    return records


def panels(previous):
    if previous:
        raise ValueError("Fresh cases only")
    return {"placement": rows()}


def encode_panels(tokenizer, groups):
    from audit_placement import audit

    from fluoroscope.reviewer.model import encode

    if groups != panels([]):
        raise ValueError("Changed placement prompts")
    prompts = groups["placement"]
    audit(prompts)
    data = encode(tokenizer, prompts)
    if data.answers != {"YES": [14004], "NO": [8996]}:
        raise ValueError("Unexpected answers")
    for block in batched(data.prompts, 10):
        for no, yes in batched(block, 2):
            if len(no) != 102 or no[14:] != block[0][14:] or yes != _swap(no):
                raise ValueError("Prompts differ outside the planned edit")
    return {"placement": data}
