"""Replay R9 using the exact R5 mention coding, pairing and bootstrap."""

import argparse
import json
from pathlib import Path

import pandas as pd
from printed_analysis import _components, _floor, _scopes

from fluoroscope.cue_analysis import CUES
from fluoroscope.replication_analysis import (
    _contrasts,
    _estimates,
    _metrics,
    _validated,
)


def estimates(panel, options):
    # R5's mean averages within table before resampling. Apply the identical
    # estimator within each assignment pair, keeping its two seeds together.
    yield from _estimates(panel, options)
    for pair, group in panel.groupby("pair"):
        for point, bounds in _estimates(group, options):
            if point["scope"] == "mean":
                yield (
                    {**point, "scope": "pair", "pair": pair},
                    {**bounds, "scope": "pair", "pair": pair},
                )


def names(panel):
    # Different letters index different tables. These are point estimates only.
    for letter, subset in panel[panel.truth == "NO"].groupby("named"):
        for variant in ("win", "lose", "win_minus_lose"):
            for scope, pair, seed, obs in _scopes(_contrasts(subset, variant)):
                values = obs.groupby(level="case").mean()
                yield {
                    "scope": scope,
                    "pair": pair,
                    "seed": seed,
                    "truth": "NO",
                    "variant": variant,
                    "named": letter,
                    "tables": len(values),
                    "margin_nats": values.gap.mean(),
                    "effect_pp": 100 * values.binary.mean(),
                    **_components(values),
                }


def analyze(data, out, options):
    panel = _validated(data)
    labels = panel.drop_duplicates("case")
    if labels.groupby(["truth", "named", "first"]).size().tolist() != [10] * 8:
        raise ValueError("Unbalanced development strata")
    effects, bounds = zip(*estimates(panel, options), strict=True)
    keys = {"pair": "Int64", "seed": "Int64"}
    reports = {
        "effects": pd.DataFrame(effects).astype(keys),
        "sensitivity": pd.DataFrame(bounds).astype(keys),
        "metrics": pd.DataFrame(_metrics(panel)),
        "floor": pd.DataFrame(_floor(panel)).astype(keys),
        "names": pd.DataFrame(names(panel)).astype(keys),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, table in reports.items():
        table.to_csv(out / f"{name}.csv", index=False, mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.source / "plan.json").read_text())
    if (plan.get("study"), plan.get("split"), plan.get("bootstrap")) != (
        "R9",
        "dev",
        {"repeats": 2000, "seed": 107},
    ):
        parser.error("Expected compact R9 development data")
    if args.out.exists():
        parser.error("Choose a new output directory")
    data = pd.read_csv(
        args.source / "tables.csv", converters=dict.fromkeys(CUES, float)
    )
    analyze(data, args.out, plan["bootstrap"])
