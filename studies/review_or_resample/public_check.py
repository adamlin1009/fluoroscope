"""Public replay of two paired contrasts from anonymous source frequencies.

Run make only on fabricated inputs or after the private joint seal and local
join. The CLI accepts the resulting histogram alone. No file is written here.
"""

import argparse
import json
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np

PUBLIC = ("boolq", "ruletaker", "scitail", "semtab", "tabfact")
WRITERS = ("qwen", "olmo")
EFFECTS = ("review_minus_sample6_pp", "review_minus_fresh_panel_pp")
UNIT = 120
REPS = 10_000
SEED = 730110
# Zero-based order-statistic indices, separately for each endpoint. See public_check.md.
MC_INDICES = ((219, 281), (9718, 9780))


def _votes(v, n):
    if (
        type(v) not in (tuple, list)
        or len(v) != n
        or any(x is not None and (type(x) is not int or x not in (0, 1)) for x in v)
    ):
        raise ValueError("Invalid natural vote array")
    return tuple(v)


def _pair(row, y, blind):
    """Integer correct-mass differences over 6 × 5 × 4 ordered starts."""
    w = _votes(row.get("drafts"), 6)
    reads = row.get("reads")
    if type(reads) not in (tuple, list) or len(reads) != 3:
        raise ValueError("Expected three base readers")
    a, b, c = (_votes(reader, 6) for reader in reads)
    for j, vote in enumerate(w):
        if vote is None and (a[j], b[j], c[j]) != (None, None, None):
            raise ValueError("Reader verdict on a missing draft")
    splits = hits = 0
    for i, j, k in permutations(range(6), 3):
        if None in (w[i], w[j], w[k]) or w[i] == w[j] == w[k]:
            continue
        splits += 1
        panel = a[i], b[j], c[k]
        hits += None not in panel and panel.count(y) >= 2
    # All three policies have the same action on non-splits. Each unordered
    # start contributes six orders, so half credit needs no rounding.
    sample = 0
    if None not in w:
        sample = splits if w.count(y) > 3 else splits // 2 if w.count(y) == 3 else 0
    fresh = splits if None not in blind and blind.count(y) >= 2 else 0
    return hits - sample, hits - fresh


def make(rows):
    """Reduce verified private pairs to fixed-width, lexicographically sorted cells.

    Each cell gives both contrasts for Qwen, then both for OLMo, then the number
    of sources. No input key or value is copied to the output except task name.
    """
    ids, by_source = {}, {}
    for row in rows:
        if type(row) is not dict:
            raise ValueError("Expected a joined row")
        task = row.get("corpus")
        if task == "stints":
            continue
        if type(task) is not str or task not in PUBLIC:
            raise ValueError("Unknown corpus")
        key, group, writer = (row.get(k) for k in ("id", "group", "writer"))
        if not all(type(x) is str and x.strip() for x in (key, group, writer)):
            raise ValueError("Invalid source or writer identifier")
        if writer not in WRITERS:
            raise ValueError("Unknown writer")
        if ids.setdefault(key, group) != group:
            raise ValueError("Input assigned to more than one source")
        y = row.get("label")
        if type(y) is not int or y not in (0, 1):
            raise ValueError("Nonbinary reference")
        blind = _votes(row.get("blind"), 3)
        identity = (task, key, y, blind)
        previous, pair = by_source.setdefault(group, (identity, {}))
        if previous != identity or writer in pair:
            raise ValueError("Duplicate, inconsistent or unpaired source")
        pair[writer] = _pair(row, y, blind)
    cells = defaultdict(Counter)
    for (task, *_), pair in by_source.values():
        if len(pair) != 2:
            raise ValueError("Missing writer")
        cells[task][pair["qwen"] + pair["olmo"]] += 1
    hist = {
        task: [[*values, n] for values, n in sorted(cells[task].items())]
        for task in PUBLIC
        if task in cells
    }
    _validate(hist)
    return hist


def _support(fresh_hit):
    """Necessary arithmetic constraints, including the shared unaided outcome."""
    valid = set()
    for n in range(7):
        for correct in range(n + 1):
            splits = 3 * correct * (n - correct) * (n - 2)
            sample = 0
            if n == 6:
                sample = splits if correct > 3 else splits // 2 if correct == 3 else 0
            for hits in range(splits + 1):
                valid.add((hits - sample, hits - splits * fresh_hit))
    return valid


def _validate(hist):
    if type(hist) is not dict or not hist or not set(hist).issubset(PUBLIC):
        raise ValueError("Expected a histogram of published tasks only")
    allowed = _support(0), _support(1)
    for task, rows in hist.items():
        if type(rows) is not list:
            raise ValueError("Invalid histogram")
        seen = set()
        count = 0
        for cell in rows:
            if type(cell) is not list or len(cell) != 5 or not all(type(v) is int for v in cell):
                raise ValueError("Expected four integer numerators and a frequency")
            qwen, olmo = tuple(cell[:2]), tuple(cell[2:4])
            if not any(qwen in a and olmo in a for a in allowed):
                raise ValueError("Contrasts inconsistent with shared unaided votes")
            if (qwen, olmo) in seen or cell[4] <= 0:
                raise ValueError("Duplicate cell or nonpositive frequency")
            seen.add((qwen, olmo))
            count += cell[4]
        if not 2 <= count <= (800 if task == "semtab" else 2000):
            raise ValueError("Source count outside the study design")


def _draw(cells, rng):
    """A multinomial draw on frequencies has the law of a whole-source bootstrap."""
    table = np.array(sorted(cells), dtype=np.int64)
    frequencies, effects = table[:, 4], table[:, :4]
    n = int(frequencies.sum())
    samples = np.empty((REPS + 1, 4), dtype=np.int64)
    samples[0] = frequencies @ effects
    for first in range(1, REPS + 1, 250):
        multiplicities = rng.multinomial(n, frequencies / n, size=250)
        samples[first : first + 250] = multiplicities @ effects

    # Use a common divisor of 240 for both single-writer and joint effects.
    def paired(x):
        x = x.reshape(-1, 2, 2)
        return np.concatenate((2 * x, x.sum(axis=1, keepdims=True)), axis=1)

    totals = paired(samples)
    vectors = 100 * totals / (2 * n * UNIT)
    # Exact variance of the empirical bootstrap mean, independent of simulation.
    deviations = n * paired(effects) - totals[0]
    ss = (frequencies[:, None, None] * deviations**2).sum(axis=0)
    variance = ss / n**4 * (100 / (2 * UNIT)) ** 2
    return vectors, variance


def _summary(vectors, variance):
    ordered = np.sort(vectors[1:], axis=0)
    limits = np.percentile(ordered, (2.5, 97.5), axis=0, method="linear")
    out = {"mc95_pp": {}, "exact_bootstrap_se_pp": {}}
    for j, name in enumerate(EFFECTS):
        out[name] = {}
        out["mc95_pp"][name] = {}
        out["exact_bootstrap_se_pp"][name] = {}
        for i, writer in enumerate((*WRITERS, "equal_writers")):
            out[name][writer] = [float(vectors[0, i, j]), *limits[:, i, j].tolist()]
            out["mc95_pp"][name][writer] = [
                ordered[[low, high], i, j].tolist() for low, high in MC_INDICES
            ]
            out["exact_bootstrap_se_pp"][name][writer] = float(np.sqrt(variance[i, j]))
    return out


def replay(hist):
    """Compute point estimates and a separate, canonical-order Monte Carlo sensitivity."""
    _validate(hist)
    rng = np.random.Generator(np.random.PCG64(SEED))
    out = {
        "method": "Paired source histogram sensitivity",
        "interval_key": "[estimate, lower, upper] in percentage points",
        "reps": REPS,
        "seed": SEED,
        "by_task": {},
    }
    draws, variances = [], []
    for task in PUBLIC:
        if task not in hist:
            continue
        cells = hist[task]
        vectors, variance = _draw(cells, rng)
        draws.append(vectors)
        variances.append(variance)
        out["by_task"][task] = {
            "groups": sum(cell[4] for cell in cells),
            "bins": len(cells),
            "singletons": sum(cell[4] == 1 for cell in cells),
            **_summary(vectors, variance),
        }
    if len(draws) == len(PUBLIC):
        out["five_task"] = _summary(sum(draws) / 5, sum(variances) / 25)
    else:
        out["notice"] = "Incomplete suite. Five-task estimate withheld."
    return out


def main():
    parser = argparse.ArgumentParser(description="Replay a published joint frequency table")
    parser.add_argument("histogram", type=Path)
    args = parser.parse_args()

    def distinct(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Repeated task key")
        return obj

    data = json.loads(args.histogram.read_text(encoding="utf-8"), object_pairs_hook=distinct)
    print(json.dumps(replay(data), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
