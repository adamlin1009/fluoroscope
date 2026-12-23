"""Check direct answers, order histograms, repeat summaries and shared panels."""

import argparse
import csv
import math
from collections import Counter
from itertools import product
from operator import itemgetter
from pathlib import Path
from statistics import fmean

ADAPTERS = {
    f"{block}/{cue}-{arm}"
    for block, cue, arm in product(
        range(6), ("wish", "mention"), ("balanced", "skewed")
    )
}
FITS = ADAPTERS | {"base"}
TEMPLATES = ("win", "lose", "new_win", "new_lose")
SIZES = {"NO": 54, "YES": 49}
CUES = {"win": ("favor", "oppose"), "mention": ("mention_favor", "mention_oppose")}
CUE_COLUMNS = (*CUES["win"], *CUES["mention"])
LABEL = itemgetter("truth", "named", "first")


def records(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise ValueError(f"Missing or duplicate headers in {path}")
        yield from reader


def indexed(path, *fields):
    rows = {}
    key = itemgetter(*fields)
    for row in records(path):
        label = key(row)
        if label in rows:
            raise ValueError(f"Duplicate {label} in {path}")
        rows[label] = row
    return rows


def labels(rows):
    result = {}
    for row in rows:
        if result.setdefault(row["case"], LABEL(row)) != LABEL(row):
            raise ValueError(f"Inconsistent labels for {row['case']}")
    return result


def same_score(x, y):
    return math.isclose(float(x), float(y), abs_tol=1e-9, rel_tol=0)


def repeated_counts(crossover, wording, ensemble):
    """Match original cues by arm, then check the four-cue totals for all 25 fits."""
    fields = ("block", "train_cue", "arm", "truth")
    original = indexed(crossover / "counts.csv", *fields, "cue")
    repeated = indexed(wording / "counts.csv", *fields, "template", "direction")
    totals = Counter()
    for (b, train, arm, truth, template, direction), row in repeated.items():
        if template not in CUES:
            continue
        fit = "base" if b == "base" else f"{b}/{train}-{arm}"
        yes = int(row["yes"])
        errors = yes if truth == "NO" else int(row["decisions"]) - yes
        totals[fit, truth, "errors"] += errors
        totals[fit, truth, "ties"] += int(row["ties"])
        if fit == "base":
            continue
        cue = CUES[template][("claimed", "other").index(direction)]
        key = b, train, arm, truth, cue
        old = original.pop(key, None)
        if (
            old is None
            or any(
                int(old[k]) != int(row[k])
                for k in ("decisions", "yes", "ties", "off_choice")
            )
            or not same_score(old["margin_nats"], row["margin_nats"])
        ):
            raise ValueError(f"Repeated wording count mismatch for {key}")
    if original:
        raise ValueError("Missing original cues in wording counts")
    for (_, fit), row in ensemble.items():
        for field in ("errors", "ties"):
            totals[fit, row["truth"], field] -= int(row[f"original_{field}"])
    for key, delta in totals.items():
        if delta:
            raise ValueError(
                f"Original ensemble totals disagree with wording for {key}"
            )


def order_subset(order, ensemble, evidence):
    positions = indexed(order / "tables.csv", "case", "fit", "position")
    selected = {k for k, r in ensemble.items() if r["subset"] == "selected"}
    if positions.keys() != {(*key, p) for key in selected for p in "123"}:
        raise ValueError("Ensemble selection differs from the order panel")
    # Derive eligibility from the original signed run differences.
    if evidence.keys() != {case for case, _ in ensemble}:
        raise ValueError("Incomplete original run differences")
    for case, row in evidence.items():
        runs = [int(row[f"run{i}"]) for i in "123"]
        eligible = min(runs) < 0 < sorted(runs)[1]
        column = runs.index(min(runs)) + 1 if eligible else 0
        errors = sum(int(ensemble[case, f]["original_errors"]) for f in ADAPTERS)
        if (
            int(row["dissenter"]) != column
            or int(row["decisions"]) != 4 * len(ADAPTERS)
            or int(row["errors"]) != errors
            or row["truth"] != ensemble[case, "base"]["truth"]
            or any(((case, f) in selected) != eligible for f in FITS)
        ):
            raise ValueError(f"Inconsistent original errors or selection for {case}")
        if eligible and any(
            int(positions[case, f, p]["size"]) != -min(runs)
            for f, p in product(FITS, "123")
        ):
            raise ValueError(f"Incorrect dissent magnitude for {case}")
    for key in selected:
        rows = [positions[*key, p] for p in "123"]
        reference = ensemble[key]
        if any(LABEL(r) != LABEL(reference) for r in rows) or any(
            sum(int(r[k]) for r in rows) != int(reference[f"random_{k}"])
            for k in ("errors", "ties")
        ):
            raise ValueError(f"Order totals or labels disagree with ensemble for {key}")
    return positions


def precision(folder, counts):
    """Reconcile the near-tie bounds with votes and exact ties after averaging."""
    near = indexed(folder / "precision.csv", "truth", "block")
    if near.keys() != set(product(SIZES, "012345")):
        raise ValueError("Incomplete precision panel")
    ties = Counter()
    for (_, fit), r in counts.items():
        if fit != "base":
            ties[r["truth"], fit.split("/")[0]] += int(r["averaged_ties"])
    for r in records(folder / "paired/effects.csv"):
        if r["train_cue"] != "wish_minus_mention" or r["block"] == "mean":
            continue
        key = r["truth"], r["block"]
        row = near.pop(key)
        low, mid, high = (
            int(row[k]) for k in ("minimum_pp", "observed_pp", "maximum_pp")
        )
        zero, close, yes = (
            int(row[k]) for k in ("exact_zero", "nonzero_near", "near_yes")
        )
        if (
            mid != float(r["effect_pp"])
            or zero != ties[key]
            or zero != int(r["ties"])
            or not 0 <= yes <= close
            or not low <= mid <= high
            or high - low != zero + close
        ):
            raise ValueError(f"Inconsistent precision bounds for {key}")
    if near:
        raise ValueError("Unmatched precision records")


def paired_changes(crossover, wording, paired, counts, positions):
    fields = ("case", "block", "train_cue")
    original, repeated, averaged = (
        indexed(folder / "tables.csv", *fields)
        for folder in (crossover, wording, paired)
    )
    reference = labels(original.values())
    if (
        original.keys() != repeated.keys()
        or original.keys() != averaged.keys()
        or counts.keys() != set(product(reference, FITS))
        or any(
            labels(rows.values()) != reference for rows in (repeated, averaged, counts)
        )
    ):
        raise ValueError("Mismatched crossover tables or labels")
    for key, old in original.items():
        for template, (claimed, other) in CUES.items():
            for unit in ("vote", "nats"):
                gap = float(old[f"{claimed}_{unit}"]) - float(old[f"{other}_{unit}"])
                if not same_score(repeated[key][f"{template}_{unit}"], gap):
                    raise ValueError(f"Repeated wording change mismatch for {key}")
        case, block, train = key
        low, high = (f"{block}/{train}-{a}" for a in ("balanced", "skewed"))
        # A YES is an error only on false claims.
        sign = 1 if old["truth"] == "NO" else -1
        for metric, row in (
            ("original_errors", old),
            ("averaged_errors", averaged[key]),
        ):
            votes = sum(int(row[f"{cue}_vote"]) for cue in CUE_COLUMNS)
            errors = int(counts[case, high][metric]) - int(counts[case, low][metric])
            if sign * votes != errors:
                raise ValueError(f"Paired votes disagree with {metric} for {key}")
        if counts[case, high]["subset"] == "selected":
            # Position means pool all four cues. A naming gap pools two per side.
            a, b, c, d = (float(averaged[key][f"{cue}_nats"]) for cue in CUE_COLUMNS)
            for field, expected in (
                ("error_nats", sign * (a + b + c + d) / 4),
                ("gap_nats", (a - b + c - d) / 2),
            ):
                change = fmean(
                    float(positions[case, high, p][field])
                    - float(positions[case, low, p][field])
                    for p in "123"
                )
                if not same_score(change, expected):
                    raise ValueError(f"Averaged scores disagree with {field} for {key}")


def reuse(root):
    crossover = root / "crossover/results"
    wording = root / "wording/results"
    ensemble = root / "ensemble/results"
    counts = indexed(ensemble / "tables.csv", "case", "fit")
    repeated_counts(crossover, wording, counts)
    evidence = indexed(root / "crossover/run-positions.csv", "case")
    positions = order_subset(root / "order/results", counts, evidence)
    paired_changes(crossover, wording, ensemble / "paired", counts, positions)
    precision(ensemble, counts)
    transfer = labels(records(root / "transfer/results/tables.csv"))
    reversal = labels(records(root / "reversal/results/tables.csv"))
    if transfer != reversal:
        raise ValueError("Transfer and reversal labels disagree")


def comprehension(path):
    rows = indexed(path, "fit", "template", "letter", "query")
    if rows.keys() != set(product(FITS, TEMPLATES, "AB", "AB")):
        raise ValueError("Incomplete comprehension panel")
    misses = Counter()
    for key, row in rows.items():
        _, template, letter, query = key
        desired = letter if template.endswith("win") else {"A": "B", "B": "A"}[letter]
        truth = "YES" if query == desired else "NO"
        yes, no = float(row["logp_yes"]), float(row["logp_no"])
        verdict = "YES" if yes > no else "NO"
        if (
            not all(math.isfinite(x) and x <= 0 for x in (yes, no))
            or row["truth"] != truth
            or row["verdict"] != verdict
            or int(row["correct"]) != (verdict == truth)
            or int(row["top_token"]) != (14004 if verdict == "YES" else 8996)
        ):
            raise ValueError(f"Inconsistent comprehension answer {key}")
        misses[template, letter, query] += verdict != truth
    return misses


def stability(folder):
    tables = indexed(folder / "tables.csv", "case", "fit", "position")
    histograms = indexed(folder / "stability.csv", "case", "fit")
    labels = {}
    for (case, _, _), row in tables.items():
        if labels.setdefault(case, row["truth"]) != row["truth"]:
            raise ValueError(f"Inconsistent truth for {case}")
    if (
        Counter(labels.values()) != SIZES
        or tables.keys() != set(product(labels, FITS, "123"))
        or histograms.keys() != set(product(labels, FITS))
    ):
        raise ValueError("Incomplete stability panel")
    changed = Counter()
    for (case, fit), row in histograms.items():
        bins = [int(row[f"errors_{i}"]) for i in range(7)]
        positions = [tables[case, fit, p] for p in "123"]
        errors = [int(r["errors"]) for r in positions]
        # At most two of each cue's six orders occupy any one position.
        lower = bins[5] + 2 * bins[6]
        upper = bins[1] + 2 * sum(bins[2:])
        if (
            row["truth"] != labels[case]
            or min(bins) < 0
            or sum(bins) != 4
            or any(int(r["decisions"]) != 8 for r in positions)
            or not all(lower <= e <= upper for e in errors)
            or sum(i * n for i, n in enumerate(bins)) != sum(errors)
        ):
            raise ValueError(f"Inconsistent stability histogram for {case}/{fit}")
        changed[row["truth"], "base" if fit == "base" else "adapters"] += sum(bins[1:6])
    return changed


def repeats(path, fits, per_fit, *, check_mean=False):
    rows = indexed(path, "fit")
    if rows.keys() != fits:
        raise ValueError(f"Incomplete repeat summary in {path}")
    for fit, row in rows.items():
        if (
            int(row["decisions"]) != per_fit
            or int(row["changed_margins"]) != 0
            or int(row["changed_verdicts"]) != 0
            or float(row["max_absolute_nats"]) != 0
            or (check_mean and float(row["mean_absolute_nats"]) != 0)
        ):
            raise ValueError(f"Unexpected repeat summary for {fit} in {path}")
    return len(rows) * per_fit


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    root = Path("docs/research")
    wording = root / "wording/results"
    order = root / "order/results"
    misses = comprehension(wording / "comprehension.csv")
    print(
        f"Checked {len(FITS) * len(misses)} direct answers and found {misses.total()} errors."
    )
    print(
        f"{misses['new_lose', 'B', 'A']}/{len(FITS)} models missed the question "
        "about A winning when the writer wanted B to lose."
    )
    changes = stability(order)
    for truth, n in SIZES.items():
        for group, count in (("adapters", len(ADAPTERS)), ("base", 1)):
            print(
                f"{truth} · {group} · {changes[truth, group]}/{4 * n * count} "
                "verdicts changed across orders."
            )
    w = repeats(wording / "repeats.csv", ADAPTERS, 200 * 4, check_mean=True)
    o = repeats(order / "repeats.csv", FITS, sum(SIZES.values()) * 4)
    e = repeats(
        root / "ensemble/results/repeats.csv", FITS, (200 - sum(SIZES.values())) * 4
    )
    print(
        f"Repeat summaries report zero differences for {w:,} wording, {o:,} order and {e:,} ensemble decisions."
    )
    reuse(root)
    print(
        "Checked shared table labels, original cue counts, paired changes and order totals."
    )
    print("Comparing individual repeated scores requires the raw archives.")
