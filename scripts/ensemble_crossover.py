"""Check whether the training-sentence interaction survives averaging over orders."""

import argparse
import csv
from itertools import product
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import crossover_analysis as cross
import ensemble_analysis as ensemble
import numpy as np
import wording
from ensemble_report import complete_panel
from replay_crossover import replay
from wording_report import _csv

ORIGINAL = Path("docs/research/crossover/results/tables.csv")


def panel(labels, margins, average):
    """Map the checked [fit, case, cue, order] axes back to the original estimand."""
    if ensemble.CUES != (
        ("win", "claimed"),
        ("win", "other"),
        ("mention", "claimed"),
        ("mention", "other"),
    ) or cross.CUES != ("favor", "oppose", "mention_favor", "mention_oppose"):
        raise ValueError("Unexpected cue order")
    cases = {c: labels[c][:3] for c in ensemble.CASES}
    scores = {}
    for train, arm, cue in product(cross.TRAIN, cross.ARMS, cross.CUES):
        fits = [ensemble.FITS.index(f"{b}/{train}-{arm}") for b in cross.BLOCKS]
        values = margins[fits, :, cross.CUES.index(cue), :]
        if average:
            m = np.array([[fsum(x) / 6 for x in row] for row in values])
        else:
            m = values[:, :, ensemble.ORDERS.index("123")]
        # The aggregate has no top token. Drop that field from the export.
        scores[train, arm, cue] = m, np.zeros_like(m, dtype=bool)
    return cases, scores


def check_identity(labels, margins, path):
    cases, scores = panel(labels, margins, False)
    with path.open(newline="") as file:
        rows = csv.DictReader(file)
        original = cross._tables(scores, cases)
        for row, ref in zip(original, rows, strict=True):
            if {k: str(v) for k, v in row.items()} != ref:
                raise ValueError(f"Original crossover changed at {row['case']}")


def export(rows, out, reference=ORIGINAL):
    if out.exists():
        raise FileExistsError(out)
    labels, margins = ensemble._panel(rows)
    check_identity(labels, margins, reference)
    cases, scores = panel(labels, margins, True)
    effects = []
    for truth, mask, draws in cross._samples(cases):
        for row in cross._effects(scores, truth, mask, draws):
            if row["cue"] == "wish_minus_mention":
                del row["off_choice"]
                effects.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "paired"
        stage.mkdir()
        _csv(stage / "tables.csv", list(cross._tables(scores, cases)))
        _csv(stage / "effects.csv", effects)
        replay(stage / "tables.csv", stage / "effects.csv", averaged=True)
        stage.rename(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pin", required=True)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    root = wording.io.ROOT / "ensemble-v1"
    _, plan, _, groups = wording.checked(root, args.pin)
    data, _, _ = wording.verified(root, plan, args.pin, groups)
    export(complete_panel(data, args.pin), args.out)
    print("Verified the original 2,400 paired rows and replayed 42 averaged effects.")
