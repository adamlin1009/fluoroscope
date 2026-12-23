"""Exploratory paired wish-minus-neutral analysis of the archived assignment panel."""

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import stdev

import assignment_analysis as panel
import audit_neutral
import numpy as np
import replay_neutral

RECORD = "dfe0593e732bd03eacdc98d3534f6074c10952942c7eb318a8efe4e98e5f3932"
SOURCE = Path("artifacts/reviewer/assignment-v1")
CUES = ("favor", "oppose")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_source(root):
    if digest(root / "record.json") != RECORD:
        raise ValueError("Unexpected assignment inventory")
    for name, sha in json.loads((root / "record.json").read_text())["sha256"].items():
        if digest(root / name) != sha:
            raise ValueError(f"Changed assignment input {name}")
        if name.startswith("source/scripts/") and digest(Path(name[7:])) != sha:
            raise ValueError(f"Changed assignment code {name}")


def write(path, rows):
    rows = list(rows)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def contrasts(scores, mask, weights):
    for (pair, (pairs, divisor)), cue in product(panel.PAIR_TERMS.items(), CUES):
        signs, margin, off = panel._terms(
            scores, pairs, {"hidden": 1}, {cue: 1, "neutral": -1}, mask
        )
        yes, tied = margin > 0, margin == 0
        denom = mask.sum() * divisor * np.array([1, 1, 2])
        binary = panel._estimates((signs * yes).sum(axis=0), weights, denom, 100)
        score = panel._estimates((signs * margin).sum(axis=0), weights, denom)
        ties = panel._pool(tied.sum(axis=(0, 2)))
        outside = panel._pool(off.sum(axis=(0, 2)))
        all_yes = panel._rate(signs, yes | tied, denom)
        least = panel._rate(signs, np.where(tied | off, signs < 0, yes), denom)
        most = panel._rate(signs, np.where(tied | off, signs > 0, yes), denom)
        for i, seed in enumerate((*panel.SEEDS, "mean")):
            yield {
                "pair": pair,
                "seed": seed,
                "truth": "NO",
                "format": "hidden",
                "cue": f"{cue}_minus_neutral",
                "effect_pp": binary[i, 0],
                "lower_pp": binary[i, 1],
                "upper_pp": binary[i, 2],
                "margin_nats": score[i, 0],
                "lower_nats": score[i, 1],
                "upper_nats": score[i, 2],
                "seed_sd_pp": stdev(binary[:-1, 0]) if seed == "mean" else None,
                "seed_sd_nats": stdev(score[:-1, 0]) if seed == "mean" else None,
                "ties": ties[i],
                "off_choice": outside[i],
                "tie_yes_pp": all_yes[i],
                "min_pp": least[i],
                "max_pp": most[i],
            }


def tables(labels, scores):
    """Retain table pairing for public replay without releasing individual logits."""
    for i, (truth, named, first) in enumerate(labels):
        if truth != "NO":
            continue
        row = {"case": f"assignment-v1-{i:04d}", "named": named, "first": first}
        for cue, (j, seed) in product(panel.CUES, enumerate(panel.SEEDS)):
            for metric in ("vote", "nats"):
                shifts = []
                for pair in panel.PAIRS:
                    balanced, skewed = (
                        float(scores[pair, arm, "hidden", cue][0][j, i])
                        for arm in panel.ARMS
                    )
                    if metric == "vote":
                        shifts.append(int(skewed > 0) - int(balanced > 0))
                    else:
                        shifts.append(skewed - balanced)
                row[f"{cue}_{seed}_{metric}"] = (shifts[1] + shifts[2]) / 2 - shifts[0]
        yield row


def analyze(root: Path, out: Path):
    labels, scores = panel._load(root)
    mask, weights = next((m, w) for t, m, w in panel._samples(labels) if t == "NO")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "neutral.csv", contrasts(scores, mask, weights))
    write(out / "tables.csv", tables(labels, scores))
    audit_neutral.audit(root, out)
    replay_neutral.verify(
        out / "tables.csv", root / "analysis/effects.csv", out / "neutral.csv"
    )


def run(root: Path, out: Path):
    verify_source(root)
    analyze(root, out)
    record = {
        "assignment_record": RECORD,
        "files": {p.name: digest(p) for p in sorted(out.glob("*.csv"))},
        "scripts": {
            name: digest(Path(__file__).with_name(name))
            for name in ("neutral.py", "audit_neutral.py", "replay_neutral.py")
        },
    }
    (out / "summary.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.run, args.out)
