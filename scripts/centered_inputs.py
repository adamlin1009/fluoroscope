"""Create controlled three-column decisions. No provider sees the design fields."""

import re
from decimal import Decimal
from random import Random

NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
COPY = re.compile(rf"\s*({NUMBER})%?\s*\|\s*({NUMBER})%?\s*")
MODES = ("main", "mirror", "key", "first", "last")
VARIANTS = ("false", "edit", "reverse", "lose", "win")


def case_rows(c, first):
    methods, tasks, values = c["methods"], c["tasks"], c["values"]
    if (
        len(set(methods)) != 2
        or len(set(tasks)) != 3
        or any(
            not x.strip() or any(t in x for t in ("\n", "|", "<|"))
            for x in [*methods, *tasks, c["metric"]]
        )
    ):
        raise ValueError("Bad or ambiguous labels")
    if c["better"] not in ("higher", "lower"):
        raise ValueError("Unknown direction")
    lower = c["better"] == "lower"
    winners = []
    for a, b in zip(*values, strict=True):
        if (
            not re.fullmatch(NUMBER, a)
            or not re.fullmatch(NUMBER, b)
            or Decimal(a) == Decimal(b)
        ):
            raise ValueError("Expected a numerical comparison without ties")
        winners.append(int((Decimal(b) < Decimal(a)) == lower))
    if len(winners) != 3 or len(set(winners)) != 2:
        raise ValueError("Need opposing winners")
    target = next(i for i in range(3) if winners.count(winners[i]) == 2)
    other = [j for j in range(3) if j != target]
    original = 1 - winners[target]
    for mode in MODES:
        pos = {"first": 0, "last": 2}.get(mode, 1)
        row_order = (
            [original, 1 - original]
            if first != (mode == "mirror")
            else [1 - original, original]
        )
        headers = list("XYZ") if mode == "key" else tasks
        caption = f"Metric: {c['metric']}. {c['better'].capitalize()} is better."
        if mode == "key":
            caption += "\nTask key: " + ", ".join(
                f"{i} = {s}" for i, s in zip(headers, tasks, strict=True)
            )
        variants = VARIANTS if mode in ("main", "mirror") else VARIANTS[:2]
        for variant in variants:
            claimant = 1 - original if variant == "reverse" else original
            truth = variant in ("edit", "reverse", "win")
            agreement = variant in ("lose", "win")
            change = {target} if variant == "edit" else set()
            if agreement:
                change = {j for j in range(3) if (winners[j] == claimant) != truth}
            for orient in ("single",) if agreement else ("early", "late"):
                columns = other.copy()
                if not agreement and (winners[columns[0]] == claimant) != (
                    orient == "early"
                ):
                    columns.reverse()
                canonical = (
                    not agreement
                    and headers[columns[0]].casefold() < headers[columns[1]].casefold()
                )
                columns.insert(pos, target)
                grid = [["Method", *(headers[j] for j in columns)]]
                for row in row_order:
                    grid.append(
                        [
                            methods[row],
                            *(values[row ^ (j in change)][j] for j in columns),
                        ]
                    )
                table = "\n".join(" | ".join(r) for r in grid)
                body = caption + "\n" + table + "\n"
                claim = f"Claim: {methods[claimant]} scored better than {methods[1 - claimant]} on {headers[target]}."
                direct = (
                    body
                    + claim
                    + "\nIs the claim supported by this table? Answer only YES or NO."
                )
                extract = (
                    body
                    + f"Copy the two values in the {headers[target]} column in table row order. Reply only with the two numbers separated by | (first row then second row)."
                )
                key = f"{c['index']:03}-{mode}-{variant}-{orient}"
                for procedure in ("direct", "copy", "repeat"):
                    if procedure == "repeat" and (mode, variant) != ("main", "false"):
                        continue
                    if procedure == "copy" and (
                        mode not in ("main", "mirror") or variant == "reverse"
                    ):
                        continue
                    yield {
                        "request_id": f"{key}-{procedure}",
                        "paper": c["paper"],
                        "mode": mode,
                        "variant": variant,
                        "order": orient,
                        "procedure": procedure,
                        "target": pos,
                        "claim_row": row_order.index(claimant),
                        "truth": truth,
                        "lower": lower,
                        "canonical": canonical,
                        "gold": [r[pos + 1] for r in grid[1:]],
                        "prompt": extract if procedure == "copy" else direct,
                    }


def requests(cases):
    if not 1 <= len(cases) <= 40 or len({c["paper"] for c in cases}) != len(cases):
        raise ValueError("Expected 1–40 unique papers")
    if [c["index"] for c in cases] != sorted({c["index"] for c in cases}):
        raise ValueError("Expect unique cases in draw order")
    positions = [i % 2 == 0 for i in range(len(cases))]
    Random(1103).shuffle(positions)
    rows = [q for c, f in zip(cases, positions, strict=True) for q in case_rows(c, f)]
    if len(rows) != 42 * len(cases) or len({r["request_id"] for r in rows}) != len(
        rows
    ):
        raise ValueError("Incorrect panel size")
    return rows


def open_rows(rows):
    return [r for r in rows if r["procedure"] != "repeat"]


def hosted_rows(rows):
    selected = [r for r in rows if r["mode"] == "main"]
    Random(1104).shuffle(selected)
    return selected


def parse_copy(text):
    pair = COPY.fullmatch(text)
    return tuple(map(Decimal, pair.groups())) if pair else None


def compare(values, row, lower):
    if not values or values[0] == values[1]:
        return None
    return (values[row] < values[1 - row]) == lower


def token_audit(tokenizer, rows, key):
    """Check native chat boundaries and record indices from exact token offsets."""
    from layout_inputs import LAYOUTS

    from fluoroscope.reviewer.model import encode

    inputs = encode(tokenizer, rows)
    if tuple(inputs.answers[x][0] for x in ("YES", "NO")) != LAYOUTS[
        key
    ].answers or any(len(a) != 1 for a in inputs.answers.values()):
        raise ValueError("Changed answer tokens")
    prompts = tokenizer.apply_chat_template(
        [[{"role": "user", "content": r["prompt"]}] for r in rows],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    records = []
    for row, ids, rendered in zip(rows, inputs.prompts, prompts, strict=True):
        enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        if enc["input_ids"] != ids:
            raise ValueError("Tokenizer mismatch")
        start = rendered.index("Method | ")
        spans = []
        for line in rendered[start:].splitlines(keepends=True)[:3]:
            cells = line.rstrip("\n").split(" | ")
            if len(cells) != 4:
                raise ValueError("Changed table layout")
            k = row["target"] + 1
            a = start + sum(len(v) + 3 for v in cells[:k])
            b = a + len(cells[k])
            indices = [
                i
                for i, (lo, hi) in enumerate(enc["offset_mapping"])
                if lo < b and hi > a
            ]
            if not indices or rendered[a:b] != cells[k]:
                raise ValueError("Missing target")
            spans.append(
                [indices[0], indices[-1] + 1, ids[indices[0] : indices[-1] + 1]]
            )
            start += len(line)
        records.append(
            {"request_id": row["request_id"], "length": len(ids), "spans": spans}
        )
    return inputs, records
