"""Private fixed-prediction interval check, independent of probe and feature modules."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .verify import HERE, MODELS, STRATA, TASKS, digest, require, table, verify


def recount(path, folder=HERE / "results"):
    import json

    verify(folder)
    receipt = json.loads((folder / "receipts.json").read_bytes())
    require(digest(path) == receipt["validation"], "Wrong validation bank")
    absolute = table(folder, "brier", "corpus", "stratum", "model")
    gains = table(folder, "gain", "corpus", "stratum", "contrast")
    with np.load(path, allow_pickle=False) as archive:
        a = {key: archive[key] for key in archive.files}
    train = a["train"]
    groups = a["groups"]
    for fitted, group in zip(train, groups, strict=True):
        code = hashlib.sha256(("review-value/whitebox/730109/" + str(group)).encode()).digest()
        require(fitted == (int.from_bytes(code, "big") * 5 < (3 << 256)), "Training split mismatch")
    call_order = ("text", "confidence", "final", "midpoint", "prompt", "geometry", "joint")
    y = a["error"][~train]
    preds = a["heldout"]
    require(
        preds.shape == (len(y), len(call_order))
        and np.all((preds >= 0) & (preds <= 1))
        and np.all(np.isin(y, [0, 1])),
        "Invalid prediction panel",
    )
    y = y.astype(float)
    group = groups[~train]
    tasks = a["corpus"][~train]
    samples = {}
    generator = np.random.Generator(np.random.PCG64(730109))
    # The main program aggregates cases into component totals. Here instead
    # expand each sampled multiplicity back onto every component member, then
    # evaluate stratum-specific weighted individual losses.
    for task in TASKS:
        mask = tasks == task
        units = sorted(set(group[mask]))
        keys = {u: i for i, u in enumerate(units)}
        column = [keys[u] for u in group[mask]]
        n = len(units)
        counts = generator.multinomial(n, [1 / n] * n, size=10000)
        weights = np.vstack((np.ones(mask.sum()), counts[:, column]))
        for stratum in STRATA:
            valid = a[stratum][~train][mask]
            denom = weights[:, valid].sum(axis=1)
            for name in MODELS:
                error = preds[mask, call_order.index(name)] - y[mask]
                sums = weights @ (np.square(error) * valid)
                samples[task, stratum, name] = np.divide(
                    sums, denom, out=np.full_like(sums, np.nan), where=denom > 0
                )
    for stratum in STRATA:
        for name in MODELS:
            samples["mean", stratum, name] = (
                samples["tabfact", stratum, name] + samples["boolq", stratum, name]
            ) * 0.5
    worst = 0
    checked = 0

    def check(reference, values):
        nonlocal worst, checked
        valid = np.isfinite(values[1:])
        require(int(reference["defined"]) == int(valid.sum()), "Defined draw count mismatch")
        endpoints = np.percentile(values[1:], [2.5, 97.5]) if valid.all() else [np.nan, np.nan]
        for key, value in zip(("mean", "low", "high"), (values[0], *endpoints), strict=True):
            if np.isnan(value):
                require(not reference[key], "Missing endpoint filled")
            else:
                error = abs(float(reference[key]) - float(value))
                require(error < 1e-12, "Private interval check failed")
                worst = max(worst, error)
            checked += 1

    for idx, row in absolute.items():
        check(row, samples[idx])
    for (task, stratum, key), row in gains.items():
        new, old = key.split("_vs_")
        check(row, samples[task, stratum, old] - samples[task, stratum, new])
    return dict(checked=checked, maximum_difference=worst)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("validation", type=Path)
    print(recount(cli.parse_args().validation))
