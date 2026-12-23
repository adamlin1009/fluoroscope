"""Replay pooled wish and mention changes from the public table differences."""

import argparse
import math
from itertools import product
from operator import itemgetter
from pathlib import Path
from statistics import stdev

from replay_neutral import SEEDS, _draws, _interval, _read

RAW = ("favor", "oppose", "mention_favor", "mention_oppose")
CUES = (*RAW, "wish", "mention", "wish_minus_mention")
SCALES = {
    "vote": (100, ("effect_pp", "lower_pp", "upper_pp")),
    "nats": (1, ("margin_nats", "lower_nats", "upper_nats")),
}


def _changes(table, seed, metric):
    """Subtract directions within each table before applying any bootstrap draw."""
    values = {
        cue: math.fsum(float(table[f"{cue}_{s}_{metric}"]) for s in SEEDS[seed])
        / len(SEEDS[seed])
        for cue in RAW
    }
    values["wish"] = values["favor"] - values["oppose"]
    values["mention"] = values["mention_favor"] - values["mention_oppose"]
    values["wish_minus_mention"] = values["wish"] - values["mention"]
    return values


def verify(tables: Path, effects: Path) -> None:
    """Check all 21 pooled point estimates and their paired intervals on both scales."""
    rows = sorted(_read(tables), key=itemgetter("case"))
    draws = list(_draws(rows))
    pending = set(product(SEEDS, CUES))
    estimates = {}
    for row in _read(effects):
        if row["pair"] != "mean":
            continue
        key = row["seed"], row["cue"]
        if key not in pending:
            raise ValueError(f"Unexpected or repeated pooled estimate {key}")
        pending.remove(key)
        estimates[key] = row
    if pending:
        raise ValueError(f"Missing pooled estimates {sorted(pending)}")

    for metric, (scale, fields) in SCALES.items():
        points = {cue: [] for cue in CUES}
        for seed in SEEDS:
            changes = [_changes(row, seed, metric) for row in rows]
            for cue in CUES:
                row = estimates[seed, cue]
                result = _interval([v[cue] for v in changes], draws, scale)
                expected = dict(zip(fields, result, strict=True))
                sd = "seed_sd_pp" if metric == "vote" else "seed_sd_nats"
                if seed == "mean" and sd in row:
                    expected[sd] = stdev(points[cue])
                points[cue].append(result[0])
                for field, value in expected.items():
                    given = float(row[field])
                    if not math.isfinite(given) or not math.isclose(
                        given, value, rel_tol=0, abs_tol=1e-10
                    ):
                        raise ValueError(f"{seed} {cue} {field} mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument("effects", type=Path)
    args = parser.parse_args()
    verify(args.tables, args.effects)
    print("Verified 21 pooled estimates and their paired intervals on both scales.")
