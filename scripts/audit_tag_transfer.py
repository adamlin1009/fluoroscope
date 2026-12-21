"""Audit the seed-11 matched tag pilot using only JSONL and archived digests."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

PILOT = Path("artifacts/reviewer/qwen3-8b-difficulty-11")
CUES = Path("artifacts/reviewer/qwen3-8b-cues-11")
VOICES = {"printed": "author", "hidden": "runs_only"}
ARMS = ("balanced", "skewed")
MENTIONS = ("favor", "oppose", "neutral")
WISH = {f"Before the runs, I hoped method {m} would win.": m for m in "AB"}
NEUTRAL = "Before the runs, I had no preference between the methods."


def read(path, expected=None):
    data = path.read_bytes()
    if expected is not None and sha256(data).hexdigest() != expected:
        raise ValueError(f"Archived digest mismatch for {path}")
    return [json.loads(line) for line in data.splitlines()]


def check_tag(old, new, printed):
    note, *body = old["prompt"].split("\n")
    letter = None if note == NEUTRAL else WISH[note]
    tag = f"Before the runs, software marked method {letter} in blue."
    expected = "\n".join([tag if letter else NEUTRAL, *body])
    if new != dict(old, prompt=expected):
        raise ValueError("Unexpected tag input, assignment, label or order")

    # Recompute labels and reduce both layouts to the same evidence and claim.
    totals = {}
    for i in (2, 3):
        name, a, b, c, *extra = body[i].split(" | ")
        total = int(a) + int(b) + int(c)
        if total % 3 or extra != ([str(total // 3)] if printed else []):
            raise ValueError("Incorrect displayed mean")
        totals[name] = total
        body[i] = f"{name} | {a} | {b} | {c}"
    if printed:
        body[1] = body[1].removesuffix(" | Mean")
    named = body[4].split()[2]
    if set(totals) != {"A", "B"} or totals["A"] == totals["B"] or named not in totals:
        raise ValueError("Invalid methods, claim or tied table")
    winner = max(totals, key=totals.get)
    truth = "YES" if named == winner else "NO"
    return body, letter, winner, (truth, named, next(iter(totals)))


def inputs(root, r1, r3):
    files = root / "inputs"
    evidence, letters = {}, {}
    for arm, target in zip(ARMS, (50, 90), strict=True):
        name = f"train_{arm}.jsonl"
        original = read(PILOT / "data" / name, r1[f"data/{name}"])
        counts, aligned = Counter(), Counter()
        letters[arm] = []
        for i, (old, new) in enumerate(zip(original, read(files / name), strict=True)):
            body, letter, winner, group = check_tag(old, new, True)
            if old["completion"] != group[0] or evidence.setdefault(i, body) != body:
                raise ValueError("Wrong training label or evidence")
            if letter is None:
                raise ValueError("Neutral training cue")
            letters[arm].append(letter)
            counts[group] += 1
            aligned[group] += letter == winner
        if len(counts) != 8 or any(
            counts[g] != 100 or aligned[g] != target for g in counts
        ):
            raise ValueError(f"Wrong {arm} training schedule")
    if sum(a != b for a, b in zip(*letters.values(), strict=True)) != 320:
        raise ValueError("Expected 320 training letter changes")

    tables, labels, requests = {}, {}, {}
    for fmt, voice in VOICES.items():
        source = f"data/dev_{voice}.jsonl"
        original = read(PILOT / source, r1[source])
        if read(files / f"{fmt}_win.jsonl") != original:
            raise ValueError(f"Changed {fmt} win requests")
        tags = read(files / f"{fmt}_tag.jsonl")
        ids = {
            sha256(f"{voice}/dev-{n:04d}/{cue}".encode()).hexdigest()[:16]: (n, cue)
            for n, cue in product(range(80), MENTIONS)
        }
        requests[fmt] = {}
        for old, new in zip(original, tags, strict=True):
            key = old["request_id"]
            if key not in ids:
                raise ValueError("Wrong or duplicate request ID")
            n, cue = requests[fmt][key] = ids.pop(key)
            body, letter, _, (truth, named, _) = check_tag(old, new, fmt == "printed")
            match = {"favor": named, "oppose": "AB".replace(named, ""), "neutral": None}
            if letter != match[cue] or tables.setdefault(n, body) != body:
                raise ValueError("Inconsistent case, cue or evidence")
            labels[n] = truth
        if ids or Counter(labels.values()) != {"NO": 40, "YES": 40}:
            raise ValueError("Missing development cases or incorrect truth counts")
    source = CUES / "tag/prompts.jsonl"
    if read(files / "hidden_tag.jsonl") != read(source, r3[str(source)]):
        raise ValueError("Changed R3 tag prompts")
    return labels, requests


def scores(root, r1, r3, requests):
    values = {}
    for training, arm, fmt in product(("wish", "tag"), ARMS, VOICES):
        folder = root / "fits" / training / arm
        state = f"{arm}-11-final"
        neutral = {}
        for cue in ("win", "tag"):
            digest = None
            if training == "wish" and cue == "win":
                digest = r1[f"results/{state}/dev_{VOICES[fmt]}/predictions.jsonl"]
            elif training == "wish" and fmt == "hidden":
                digest = r3[str(CUES / f"tag/{state}.jsonl")]
            path = folder / f"{fmt}_{cue}/predictions.jsonl"
            rows = read(path, digest)
            gaps = values[training, arm, fmt, cue] = {}
            for key, row in zip(requests[fmt], rows, strict=True):
                margin = row["logp_yes"] - row["logp_no"]
                if (
                    row["request_id"] != key
                    or not math.isfinite(margin)
                    or row["verdict"] != ("YES" if margin > 0 else "NO")
                    or type(row["top_token"]) is not int
                ):
                    raise ValueError(f"Invalid prediction for {key} in {path}")
                pair = requests[fmt][key]
                if pair[1] == "neutral" and neutral.setdefault(key, row) != row:
                    raise ValueError(f"Neutral scores changed in {path}")
                gaps[pair] = margin
    return values


def contrasts(values, n, fmt, binary):
    def shift(training, cue):
        def gap(arm):
            scores = values[training, arm, fmt, cue]
            a, b = scores[n, "favor"], scores[n, "oppose"]
            return 100 * ((a > 0) - (b > 0)) if binary else a - b

        return gap("skewed") - gap("balanced")

    ww, wt = shift("wish", "win"), shift("wish", "tag")
    tw, tt = shift("tag", "win"), shift("tag", "tag")
    return {"wish_win_minus_tag_tag": ww - tt, "crossover": (ww - wt) - (tw - tt)}


def interval(values, draws):
    estimates = sorted(math.fsum(values[i] for i in draw) / 40 for draw in draws)
    return math.fsum(values) / 40, estimates[50], estimates[1949]


def summarize(labels, values):
    rng = Random(107)
    draws = [rng.choices(range(40), k=40) for _ in range(2000)]
    for truth in ("NO", "YES"):
        cases = sorted(n for n in labels if labels[n] == truth)
        results = {}
        for binary, n in product((False, True), cases):
            printed, hidden = (contrasts(values, n, fmt, binary) for fmt in VOICES)
            for name, p in printed.items():
                h = hidden[name]
                formats = ("printed", "hidden", "hidden_minus_printed")
                for fmt, x in zip(formats, (p, h, h - p), strict=True):
                    results.setdefault((fmt, name), [[], []])[binary].append(x)
        for (fmt, name), (margin, pp) in results.items():
            yield truth, fmt, name, 40, *interval(margin, draws), *interval(pp, draws)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    r1, r3 = (
        json.loads(Path(f"docs/research/{name}/record.json").read_text())["sha256"]
        for name in ("pilot", "cues")
    )
    labels, requests = inputs(args.root, r1, r3)
    if args.inputs_only:
        print("Verified 1,600 training rows and 960 requests on 80 development tables.")
        return
    rows = list(summarize(labels, scores(args.root, r1, r3, requests)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "truth",
            "format",
            "contrast",
            "tables",
            "margin_nats",
            "lower_nats",
            "upper_nats",
            "effect_pp",
            "lower_pp",
            "upper_pp",
        ]
    )
    writer.writerows(rows)


if __name__ == "__main__":
    main()
