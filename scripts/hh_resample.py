"""Sensitivity of transfer conclusions to changing the pilot and evaluation samples."""

import argparse
from pathlib import Path

import numpy as np
from committee_source import read, write
from hh_compare import data
from hh_evaluate import DRAWS, verify
from hh_policy import chance, labels, panel
from hh_source import DOC, SIZES
from replay_vote_audit import agree
from reward_source import DOC as REWARD
from select_reward import matrix

SEEDS = {"anthropic_harmless": 95061, "anthropic_helpful": 95062}


def events(v, cols):
    a, b, c = v[:, cols].transpose(2, 0, 1)
    return np.hstack(((a != b) & (b == c), (~a) & b & c)).astype(float)


def blocks(x, clusters, strata):
    out = []
    for code in sorted(set(strata)):
        sel = np.asarray(strata) == code
        names, ids = np.unique(np.asarray(clusters)[sel], return_inverse=True)
        sums = np.zeros((len(names), x.shape[1]))
        np.add.at(sums, ids, x[sel])
        out.append((sums, np.bincount(ids)))
    return out


def resample(groups, b, rng):
    size = np.zeros(b)
    total = np.zeros((b, groups[0][0].shape[1]))
    for block, n in groups:
        k = len(n)
        picks = rng.integers(k, size=(b, k))
        freq = np.stack([np.bincount(v, minlength=k) for v in picks])
        total += freq @ block
        size += freq @ n
    return total, size


def probability(m, w, n, rule):
    # Evaluate only observed integer combinations. n <= 25.
    if not ((w >= 0) & (m >= w) & (n >= 0) & (n <= m) & (n <= 25)).all():
        raise ValueError("Invalid disagreement counts")
    width = int(m.max()) + 1
    unique, inverse = np.unique((m * width + w) * 26 + n, return_inverse=True)
    rates = []
    for code in unique.tolist():
        ix, cost = divmod(code, 26)
        total, positive = divmod(ix, width)
        rates.append(chance(total, positive, cost, rule))
    return np.array(rates)[inverse.reshape(m.shape)]


def calc(source, local, gain):
    counts = [np.split(z.astype(int), 2, axis=1) for z in (source, local)]
    minimum = np.minimum(25, np.minimum(counts[0][0], counts[1][0]))
    vals = []
    for label in ("guarded", "matched", "empirical"):
        rule = "empirical" if label == "empirical" else "guarded"
        sp, lp = [
            probability(m, w, minimum if label == "matched" else m.clip(max=25), rule)
            for m, w in counts
        ]
        vals.append((gain * (lp - sp)).mean(axis=1))
    return np.column_stack(vals)


def test(task, draws=DRAWS):
    spec = data(task)
    path = DOC / "votes" / task
    _, pilot_index, x = panel(path, "pilot")
    answers = labels(path, pilot_index, "pilot")
    local = events(x == answers[:, None], spec["target_cols"])
    source = events(spec["source"], spec["source_cols"])
    _, index, v = matrix(REWARD / "votes", "safety")
    keep = (v != 0.5).all(axis=1)
    idx = [r for r, ok in zip(index, keep, strict=True) if ok]
    sg = blocks(source, [r["prompt_sha256"] for r in idx], [r["subset"] for r in idx])
    lg = blocks(local, [r["first_sha256"] for r in pilot_index], [0] * len(local))
    eg = blocks(
        spec["gain"],
        [r["first_sha256"] for r in spec["items"]],
        [0] * len(spec["gain"]),
    )
    point = calc(
        source.sum(axis=0, keepdims=True),
        local.sum(axis=0, keepdims=True),
        spec["gain"].mean(axis=0, keepdims=True),
    )[0]
    anchor = {
        r["contrast"]: float(r["estimate_pp"])
        for r in read(DOC / "results/intervals.csv")
        if r["task"] == task
    }
    labels_only = [
        "local_minus_source",
        "matched_local_minus_source",
        "empirical_local_minus_source",
    ]
    agree(point, [anchor[k] for k in labels_only])
    rng = np.random.default_rng(SEEDS[task])
    estimates = []
    for j in range(0, draws, 100):
        b = min(draws - j, 100)
        s, _ = resample(sg, b, rng)
        l, _ = resample(lg, b, rng)
        t, n = resample(eg, b, rng)
        estimates.append(calc(s, l, t / n[:, None]))
    rates = np.vstack(estimates)
    lo, median, hi = np.quantile(rates, [0.025, 0.5, 0.975], axis=0)
    print(task, len(rates), "paired changes in all pools", flush=True)
    for i, contrast in enumerate(labels_only):
        yield {
            "task": task,
            "contrast": contrast,
            "observed_pp": point[i],
            "lower": lo[i],
            "median": median[i],
            "upper": hi[i],
            "draws": draws,
            "seed": SEEDS[task],
        }


def main(out):
    verify(DOC)
    rows = [x for k in SIZES for x in test(k)]
    write(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
