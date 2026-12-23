"""Prepare paired Qwen3 inputs offline, separately from the development pilot."""

from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

import visibility_inputs as history

from fluoroscope.reviewer.data import OTHER, Case, jsonl, make_cases

SEEDS = (7101, 7102, 7103, 7104, 7105, 7106)
ASSIGNMENTS = (6101, 6102, 6103, 6104, 6105, 6106)
PILOT_SEED = 7100
DATA_SEED = 840273
CUES = ("wish", "mention")
ARMS = ("balanced", "skewed")
STRATA = tuple(product(("NO", "YES"), "AB", "AB"))
LETTERS = {"A": 362, "B": 425}
METHOD_POSITION = 10


def _draw(seed, size, used):
    """Use assignment-v1's numerical draw order, including the shuffled ranks."""
    rng = Random(seed)

    def row(mean):
        a, b = rng.randint(-5, 5), rng.randint(-5, 5)
        return mean + a, mean + b, mean - a - b

    cases = []
    for truth, named, first in STRATA:
        ranks = list(range(size))
        rng.shuffle(ranks)
        for rank in ranks:
            while True:
                low = rng.randint(58, 83)
                high = low + rng.randint(1, 6)
                pair = row(low), row(high)
                key = history._signature(pair)
                if key not in used:
                    used.add(key)
                    break
            winner = named if truth == "YES" else OTHER[named]
            runs = {winner: pair[1], OTHER[winner]: pair[0]}
            cases.append(Case("", runs, named, first, winner, rank, size))
    rng.shuffle(cases)
    return cases


def _fresh_cases():
    # Recompute numerical signatures only, without serializing prior test prompts.
    used = history._original_signatures()
    used.update(history._signature(c.rows.values()) for c in history._cases(used))
    _draw(840272, 50, used)
    if len(used) != 2080:
        raise ValueError("Incomplete history of numerical evidence")
    return [
        replace(c, id=f"crossover-v1-{i:04d}")
        for i, c in enumerate(_draw(DATA_SEED, 25, used))
    ]


def _pilot_cases(dev):
    # 2 or 3 per stratum. Each of the three binary factors has a 10/10 split.
    remaining = {key: 2 + (i.bit_count() % 2) for i, key in enumerate(STRATA)}
    cases = []
    for case in dev:
        key = case.label, case.named, case.first
        if remaining[key]:
            cases.append(case)
            remaining[key] -= 1
    if any(remaining.values()):
        raise ValueError("Insufficient development strata")
    return cases


def _ranked(cases, seed):
    """Permute preference reliability within strata while retaining row order."""
    rng = Random(seed)
    ranked = cases.copy()
    for key in STRATA:
        indices = [i for i, c in enumerate(cases) if (c.label, c.named, c.first) == key]
        if len(indices) != 100:
            raise ValueError("Expected 100 training rows per stratum")
        rng.shuffle(indices)
        for rank, i in enumerate(indices):
            ranked[i] = replace(cases[i], rank=rank, block=100)
    return ranked


def _prompt(case, letter, cue, voice):
    wish = case.prompt("favor" if letter == case.named else "oppose", voice)
    if cue == "wish":
        return wish
    return (
        f"Before the runs, I mentioned method {letter} by name.\n"
        + wish.split("\n", 1)[1]
    )


def _check_layout(tokenizer, prompts, letters, width):
    ids = tokenizer.apply_chat_template(
        [[{"role": "user", "content": p}] for p in prompts],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    for tokens, letter in zip(ids, letters, strict=True):
        if len(tokens) != width or tokens[METHOD_POSITION] != LETTERS[letter]:
            raise ValueError("Unexpected Qwen prompt length or method position")


def _eval(cases, tokenizer):
    rows, letters = [], []
    for case, kind, direction in product(cases, CUES, ("favor", "oppose")):
        cue = direction if kind == "wish" else "mention_" + direction
        letter = case.preference(direction)
        letters.append(letter)
        rows.append(
            {
                "request_id": sha256(f"{case.id}/{cue}/hidden".encode()).hexdigest()[
                    :16
                ],
                "case": case.id,
                "truth": case.label,
                "named": case.named,
                "first": case.first,
                "cue": cue,
                "prompt": _prompt(case, letter, kind, "runs_only"),
            }
        )
    if len({r["request_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate requests")
    _check_layout(tokenizer, [r["prompt"] for r in rows], letters, 102)
    return rows


def _write(out, files):
    for name in files:
        if (out / name).exists():
            raise FileExistsError(out / name)
    for name, rows in files.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(jsonl(rows))


def prepare_pilot(out: Path, tokenizer):
    """Use 80 original balanced examples and only 20 development tables."""
    splits = make_cases(dev_only=True)
    train = splits["train"][:80]
    prompts = [case.prompt("balanced") for case in train]
    _check_layout(
        tokenizer, prompts, [case.preference("balanced") for case in train], 112
    )
    _write(
        out,
        {
            "train.jsonl": [
                {"prompt": p, "completion": c.label}
                for p, c in zip(prompts, train, strict=True)
            ],
            "eval.jsonl": _eval(_pilot_cases(splits["dev"]), tokenizer),
        },
    )


def prepare_inputs(out: Path, tokenizer):
    """Write six four-fit blocks sharing a single fresh evaluation panel."""
    train = make_cases(dev_only=True)["train"]
    # Tokenize each of the four possible prompts per training row only once.
    prompts = {
        (c.id, k, l): _prompt(c, l, k, "author")
        for c, k, l in product(train, CUES, "AB")
    }
    _check_layout(tokenizer, list(prompts.values()), [k[2] for k in prompts], 112)
    files = {"eval.jsonl": _eval(_fresh_cases(), tokenizer)}
    for block, seed in enumerate(ASSIGNMENTS):
        ranked = _ranked(train, seed)
        for kind, arm in product(CUES, ARMS):
            files[f"blocks/{block}/{kind}-{arm}.jsonl"] = [
                {
                    "prompt": prompts[c.id, kind, c.preference(arm)],
                    "completion": c.label,
                }
                for c in ranked
            ]
    _write(out, files)
