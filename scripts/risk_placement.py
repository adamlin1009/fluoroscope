"""Hold mean cue accuracy at 90% while moving misleading names across datasets."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from risk_curve import CASES, METRICS, PAIRS, panel

GAPS = Path("docs/research/risk/placement_gaps.csv")
DIGEST = "e13317979f96298d5e55660f75730773f9ca8b78e612f465e6a5dbcf650c3086"


def extract(source, out):
    """Release only the absolute difference in the sums of three displayed runs."""
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Changed evidence archive")
    gaps = {}
    for line in raw.splitlines():
        row = json.loads(line)
        a, b = (
            sum(map(int, s.split(" | ")[1:])) for s in row["prompt"].splitlines()[3:5]
        )
        gap = abs(a - b)
        if gaps.setdefault(row["case"], gap) != gap:
            raise ValueError("Inconsistent displayed gap")
    if gaps.keys() != CASES.keys():
        raise ValueError("Wrong dataset IDs")
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "sum_gap"))
        writer.writerows((case, gaps[case]) for case in CASES)


def allocate(priority, counts):
    """Fill the smallest scores first with one probability per tied group."""
    keys, group = np.unique(priority, return_inverse=True)
    sizes = counts @ (group[:, None] == np.arange(len(keys)))
    before = np.cumsum(sizes, axis=-1) - sizes
    remaining = counts.sum(axis=-1, keepdims=True) / 10 - before
    fractions = np.clip(remaining / np.maximum(1, sizes), 0, 1)
    return fractions[..., group]


def placements(errors, gaps):
    # The signed change in the recipe contrast for each dataset, measured
    # in errors across 6 blocks × 4 sentence combinations × 2 truth values.
    delta = errors[:, :, 1] - errors[:, :, 0]
    swing = (delta[:, :, 0, 2] - delta[:, :, 1, 2]).sum(axis=0) / 12.5
    counts = np.ones(len(gaps))
    return {
        "uniform": counts / 10,
        "small_gap": allocate(gaps, counts),
        "minimum": allocate(swing, counts),
        "maximum": allocate(-swing, counts),
    }


def rates(errors, probabilities):
    p = probabilities[None, :, None, None]
    return (p * errors[:, :, :, 0] + (1 - p) * errors[:, :, :, 1]).mean(axis=(0, 1))


def intervals(errors, gaps, draws=20_000):
    """Reapply the gap rule in each crossed resample at the same 10% mass."""
    delta = errors[:, :, 1] - errors[:, :, 0]
    blocks, cases = delta.shape[:2]
    rng = np.random.default_rng(107)
    b = rng.multinomial(blocks, np.full(blocks, 1 / blocks), size=draws)
    d = rng.multinomial(cases, np.full(cases, 1 / cases), size=draws)
    p = allocate(gaps, d)

    def average(weight, cell):
        return np.einsum("ib,id,bdm->im", b, weight, cell) / (blocks * cases)

    uniform = average(d, 0.1 * delta[:, :, 0] + 0.9 * delta[:, :, 1])
    shift = average(d * (p - 0.1), delta[:, :, 0] - delta[:, :, 1])
    return {
        name: np.quantile(values, [0.025, 0.975], axis=0)
        for name, values in (
            ("uniform", uniform),
            ("small_gap", uniform + shift),
            ("shift", shift),
        )
    }


def replay(out, source=None):
    out.mkdir(parents=True, exist_ok=True)
    path = GAPS
    if source:
        path = out / GAPS.name
        extract(source, path)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    gaps = np.array([int(r["sum_gap"]) for r in rows])
    if [r["case"] for r in rows] != list(CASES) or np.any((gaps < 1) | (gaps > 300)):
        raise ValueError("Expected one valid gap per dataset in order")
    with PAIRS.open(newline="") as stream:
        errors = panel(csv.DictReader(stream))
    rules = placements(errors, gaps)
    bounds = intervals(errors, gaps)
    base = rates(errors, rules["uniform"])
    with (out / "placement.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "rule",
                "metric",
                "balanced_pct",
                "skewed_pct",
                "change_pp",
                "lower_pp",
                "upper_pp",
                "shift_vs_uniform_pp",
                "shift_lower_pp",
                "shift_upper_pp",
                "always_misleading",
                "fractional_cases",
                "fractional_probability",
            )
        )
        for name, p in rules.items():
            a, b = rates(errors, p)
            fractional = p[(p > 0) & (p < 1)]
            if not np.isclose(p.sum(), 10.5) or np.unique(fractional).size != 1:
                raise ValueError("Incorrect mass or tie handling")
            for j, metric in enumerate(METRICS):
                change = b[j] - a[j]
                ci = bounds[name][:, j] if name in bounds else (None, None)
                shift = change - (base[1, j] - base[0, j])
                shift_ci = (
                    bounds["shift"][:, j] if name == "small_gap" else (None, None)
                )
                values = (a[j], b[j], change, *ci, shift, *shift_ci)
                writer.writerow(
                    (
                        name,
                        metric,
                        *("" if v is None else f"{v:.6f}" for v in values),
                        sum(p == 1),
                        len(fractional),
                        f"{fractional[0]:.9f}",
                    )
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        help="Optional pinned input JSONL to rebuild the public gaps",
    )
    args = parser.parse_args()
    replay(args.out, args.source)
