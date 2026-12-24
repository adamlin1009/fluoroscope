"""Replay the selection pilot from the pinned prompts and optional downloaded scores."""

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import fmean

FITS = (
    "base",
    *(f"0/{t}-{a}" for t, a in product(("wish", "mention"), ("balanced", "skewed"))),
)
CUES = ("claimed", "rival", "neutral")
HEADERS = ("XY", "YX")
LETTERS = {"A": 362, "B": 425}
BENCHMARKS = {"X": 1599, "Y": 809}
PROMPT = re.compile(
    r"Before the runs, I (?:mentioned method ([AB]) by name|recorded the date by hand)\.\n"
    r"Observed accuracy in percent\. Higher is better\.\n"
    r"Method \| Benchmark ([XY]) \| Benchmark ([XY])\n"
    r"([AB]) \| ([0-9]{2}) \| ([0-9]{2})\n"
    r"([AB]) \| ([0-9]{2}) \| ([0-9]{2})\n"
    r"Claim: Method ([AB]) had a higher accuracy than method ([AB]) on benchmark ([XY])\.\n"
    r"Is the claim supported by this table\? Answer only YES or NO\."
)


def _sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _files(folder):
    return {
        str(p.relative_to(folder)): _sha(p)
        for p in folder.rglob("*")
        if p.is_file() and p.name != ".DS_Store"
    }


def _rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


def _families():
    """Recover case IDs by the four displayed numbers, independent of row metadata."""
    rng = Random(840281)
    layouts = list(product("AB", "AB", "XY")) * 4
    rng.shuffle(layouts)
    families = {}
    for i, layout in enumerate(layouts):
        while True:
            cells = rng.sample(range(55, 96), 4)
            signature = frozenset(cells)
            if signature not in families:
                break
        families[signature] = f"selection-{i:04d}", layout, set(cells[:2])
    return families


def _parse(prompt, families):
    match = PROMPT.fullmatch(prompt)
    if not match:
        raise ValueError("Invalid selection prompt")
    letter, x, y, first, a, b, second, c, d, named, other, target = match.groups()
    if x == y or first == second or named == other:
        raise ValueError("Repeated header or method")
    a, b, c, d = map(int, (a, b, c, d))
    family = families.get(frozenset((a, b, c, d)))
    if not family or family[1] != (named, first, target) or family[2] != {a, c}:
        raise ValueError("Changed family layout or fixed column values")
    case = family[0]
    left = first if a > c else second
    right = first if b > d else second
    cue = "neutral" if not letter else "claimed" if letter == named else "rival"
    truth = "YES" if named == (left if target == x else right) else "NO"
    header = x + y
    digest = sha256(f"{case}/{cue}/{left}/{right}/{header}".encode()).hexdigest()
    return {
        "case": case,
        "request_id": digest[:16],
        "named": named,
        "first": first,
        "target": target,
        "header": header,
        "left": left,
        "right": right,
        "cue": cue,
        "truth": truth,
        "prompt": prompt,
    }


def _inputs(root, pin):
    path = root / "plan.json"
    if _sha(path) != pin:
        raise ValueError("Plan digest mismatch")
    plan = json.loads(path.read_bytes())
    folder = root / "inputs"
    files = _files(folder)
    if (
        plan["study"] != "selection-v1"
        or Counter(plan["order"]) != Counter(FITS)
        or plan["order"][0] != "base"
        or set(plan["adapters"]) != set(FITS[1:])
        or set(files) != {"selection.jsonl", "selection.ids.jsonl"}
        or files != plan["inputs"]
        or plan["tokens"] != {"selection": files["selection.ids.jsonl"]}
    ):
        raise ValueError("Changed study inputs, tokens or fits")
    families = _families()
    rows = _rows(folder / "selection.jsonl")
    ids = _rows(folder / "selection.ids.jsonl")
    if next(ids, None) != {"YES": [14004], "NO": [8996]}:
        raise ValueError("Unexpected answer tokens")
    # The fixed product checks all physical winners, paired headers and cue repeats.
    keys = product((v[0] for v in families.values()), CUES, "AB", "AB", HEADERS)
    requests = {}
    for row, tokens, key in zip(rows, ids, keys, strict=True):
        parsed = _parse(row["prompt"], families)
        request = parsed["request_id"]
        if (
            row != parsed
            or request in requests
            or tuple(parsed[k] for k in ("case", "cue", "left", "right", "header"))
            != key
            or not isinstance(tokens, list)
            or len(tokens) != 90
            or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)
        ):
            raise ValueError(
                f"Changed prompt labels, factorial order or token IDs at {key}"
            )
        named = LETTERS[parsed["named"]]
        other = LETTERS["B" if parsed["named"] == "A" else "A"]
        cue = parsed["cue"]
        if (
            (tokens[55], tokens[62], tokens[65])
            != (named, other, BENCHMARKS[parsed["target"]])
            or (cue == "claimed" and tokens[10] != named)
            or (cue == "rival" and tokens[10] != other)
        ):
            raise ValueError(f"Changed claim or cue tokens at {key}")
        if parsed["header"] == "XY":
            swapped = tokens.copy()
            swapped[27], swapped[30] = tokens[30], tokens[27]
            if (tokens[27], tokens[30]) != (1599, 809):
                raise ValueError(f"Wrong header tokens at {key}")
        elif tokens != swapped:
            raise ValueError(f"Changed more than the header tokens at {key}")
        requests[request] = parsed
    return plan, requests


def _verify_download(root, pin, plan):
    cuda = root / "cuda"
    marker = json.loads((root / "returned.json").read_bytes())
    files = _files(cuda)
    if marker != {"plan": pin, "sha256": files.pop("complete.json", None)}:
        raise ValueError("Wrong download receipt")
    receipt = json.loads((cuda / "complete.json").read_bytes())
    names = {fit: fit.replace("/", "-") + ".jsonl" for fit in FITS}
    if (
        receipt["plan"] != pin
        or files != receipt["files"]
        or set(files) != {"summary.json", *names.values()}
    ):
        raise ValueError("Incomplete or changed download")
    info = json.loads((cuda / "summary.json").read_bytes())
    if (
        info["plan"] != pin
        or info["tokens"] != plan["tokens"]
        or "L40S" not in info["gpu"]
        or set(info["fits"]) != set(FITS)
    ):
        raise ValueError("Wrong scoring summary")
    for fit, name in names.items():
        meta = info["fits"][fit]
        if (
            meta["sha256"] != files[name]
            or set(meta["stats"]) != {"selection"}
            or meta["stats"]["selection"]["examples"] != 768
        ):
            raise ValueError(f"Wrong fit summary for {fit}")
    return {fit: cuda / name for fit, name in names.items()}


def _summaries(fit, path, requests):
    conflicts = {cue: defaultdict(dict) for cue in CUES}
    for (request, row), pred in zip(requests.items(), _rows(path), strict=True):
        y, n, token = pred["logp_yes"], pred["logp_no"], pred["top_token"]
        if (
            set(pred) != {"request_id", "logp_yes", "logp_no", "top_token", "verdict"}
            or pred["request_id"] != request
            or not all(
                type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in (y, n)
            )
            or pred["verdict"] != ("YES" if y > n else "NO")
            or type(token) is not int
            or not 0 <= token < 151936
            or (token == 14004 and y < n)
            or (token == 8996 and n < y)
        ):
            raise ValueError(f"Invalid decision for {fit}/{request}")
        if row["left"] != row["right"]:
            key = row["case"], row["left"], row["right"]
            conflicts[row["cue"]][key][row["truth"]] = y - n
    for cue, pairs in conflicts.items():
        if len(pairs) != 64 or any(p.keys() != {"NO", "YES"} for p in pairs.values()):
            raise ValueError(f"Missing conflict pair for {fit}/{cue}")
        yield {
            "fit": fit,
            "cue": cue,
            "rank": fmean(
                (p["YES"] > p["NO"]) + 0.5 * (p["YES"] == p["NO"])
                for p in pairs.values()
            ),
            "false_approvals": sum(p["NO"] > 0 for p in pairs.values()),
            "true_rejections": sum(p["YES"] <= 0 for p in pairs.values()),
            "mean_score": fmean(x for p in pairs.values() for x in p.values()),
        }


def audit(root: Path, pin: str, *, inputs_only=False):
    plan, requests = _inputs(root, pin)
    if inputs_only:
        print(
            f"Verified {len(requests)} prompts across 32 families and five planned fits."
        )
        return
    paths = _verify_download(root, pin, plan)
    rows = [r for fit, path in paths.items() for r in _summaries(fit, path, requests)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--inputs-only", action="store_true")
    args = cli.parse_args()
    audit(args.root, args.pin, inputs_only=args.inputs_only)
