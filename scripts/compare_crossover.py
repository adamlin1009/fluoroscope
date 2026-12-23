"""Paired change in the training-sentence interaction after averaging scores."""

import argparse
import csv
from itertools import product
from pathlib import Path

import replay_crossover as cross


def paired(original, averaged):
    labels, old = cross._panel(original)
    other, new = cross._panel(averaged)
    if other != labels or new.keys() != old.keys():
        raise ValueError("Crossover tables and strata must match exactly")
    return labels, {
        k: {unit: after[unit] - old[k][unit] for unit in ("pp", "nats")}
        for k, after in new.items()
    }


def compare(original, averaged):
    labels, delta = paired(original, averaged)
    draws = cross._draws()
    for truth, train in product(cross.TRUTHS, (*cross.TRAIN, cross.DIFF)):
        cases = sorted(
            (c for c in labels if labels[c][0] == truth), key=lambda c: (labels[c], c)
        )
        rows = cross._estimates(cases, delta, draws[truth], train)
        yield {"truth": truth, "train_cue": train, **rows["mean"]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "averaged", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    rows = list(compare(args.original, args.averaged))
    with args.out.open("x", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
