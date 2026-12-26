"""Joint refit sensitivity for the tie and label-budget checks. No extra inference."""

import argparse
from pathlib import Path

import judge_ties as jt
import numpy as np
import tie_evaluate as ev
from committee_source import read, write
from mono_joint import evaluation, sample_positions

PARAMS = {"rb2": (97801, 32), "shp": (97802, 128)}
COUNT = 500
BUDGETS = (25, "all")
DIFF = "all_minus_25"


def audit(code, sign, rng, draws):
    """Sample disagreements by position. Repeated pilot prompts are separate copies."""
    if code.shape != sign.shape or code.ndim != 2 or draws < 1:
        raise ValueError("Invalid resampling inputs")
    t, n = code.shape
    sizes = (code > 0).sum(axis=1)
    if sizes.min() < 25:
        raise ValueError("Fewer than 25 pilot disagreements in a refit")
    slots = sample_positions(sizes, rng, k=25, reps=draws)
    rows, cols = np.nonzero(code > 0)
    frame = np.empty((t, n), dtype=int)
    frame[rows, np.arange(len(cols)) - (sizes.cumsum() - sizes)[rows]] = cols
    which = np.arange(t)[:, None, None]
    pos = frame[which, slots]
    ix = code[which, pos] - 1
    if ix.min() < 0 or ix.max() > 14:
        raise ArithmeticError("Not a disagreement")
    cells = ix + 15 * np.arange(t * draws).reshape(t, draws, 1)

    def counts(w=None):
        return (
            np.bincount(cells.ravel(), weights=w, minlength=t * draws * 15)
            .reshape(t, draws, 15)
            .astype(int)
        )

    return counts(), counts(sign[which, pos].ravel())


def refit(code, sign, mean, rng, uniform, draws):
    n = code.shape[1]
    full = jt.totals(code, sign)
    sizes = full[:, 0].sum(axis=1)
    m, d = audit(code, sign, rng, draws)
    price, twice = jt.costs(full[:, 0], n)
    result = {}
    for budget, a, b in [(25, m, d), ("all", full[:, :1], full[:, 1:])]:
        pol = jt.fit(a, b, price, full, n, uniform)
        result[str(budget)] = ev.aggregate(
            ev.reduce_draws(pol, mean, twice, budget, sizes)
        )
    return result, ev.exact(mean, full, n), int(sizes.min())


def contrasts(raw, limits):
    out = {}
    for budget, subgroups in raw.items():
        for group, row in subgroups.items():
            scores = {k: v for k, v in row.items() if k != "teams"}
            if group in ev.STRATA[3:6]:
                for k in row:
                    if k.endswith(("_vs_single", "_extra_calls")):
                        scores[k + "_contribution"] = (
                            row[k] * row["fraction"] if row["support"] else 0.0
                        )
            if budget == "25" and group == "all":
                for name, limit in limits.items():
                    scores[name + "_ceiling"] = limit
                    for k in ["weighted", "single", "cheap"]:
                        scores[k + "_vs_" + name] = row[k] - limit
            out[budget, group] = scores
    # A change in a stratum may reflect different membership after fitting.
    for group in raw["all"]:
        old, new = out["25", group], out["all", group]
        out[DIFF, group] = {k: v - old[k] for k, v in new.items()}
    return out


def estimates(point, src):
    result = {str(b): {} for b in BUDGETS}
    for row in read(point / "summary.csv"):
        if row["source"] == src and row["budget"] in result:
            result[row["budget"]][row["group"]] = {
                k: float(v) if v else np.nan for k, v in list(row.items())[3:]
            }
    limits = {
        r["features"]: float(r["ceiling"])
        for r in read(point / "limits.csv")
        if r["source"] == src
    }
    if tuple(limits) != ev.BOUNDS:
        raise ValueError("Missing limit")
    return contrasts(result, limits)


def run(src, point, out):
    seed, draws = PARAMS[src]
    rng = np.random.default_rng(seed)
    expected = estimates(point, src)
    train, groups, outcome = ev.load_evidence(src)
    means = evaluation([{"group": g} for g in groups], outcome, COUNT, rng)
    del outcome
    n = train.code.shape[1]
    pilots = rng.integers(n, size=(COUNT, n))
    rows = []
    results = {key: np.empty((COUNT, len(v))) for key, v in expected.items()}
    minimum = n
    for i, ix in enumerate(pilots):
        raw, limits, lowest = refit(
            train.code[:, ix], train.sign[:, ix], means[i], rng, train.uniform, draws
        )
        minimum = min(lowest, minimum)
        v = contrasts(raw, limits)
        if v.keys() != expected.keys():
            raise ValueError("Missing group")
        for key, base in expected.items():
            if v[key].keys() != base.keys():
                raise ValueError("Inconsistent metrics")
            results[key][i] = [v[key][k] for k in base]
            budget, group = key
            if budget != DIFF:
                row = {
                    "source": src,
                    "rep": i,
                    "min_eligible": lowest,
                    "budget": budget,
                    "group": group,
                }
                # Only original, additive components. Every contrast is a function of these.
                row.update(
                    {
                        k: v[key][k]
                        for k in ["support", "effective", "fraction", *ev.MEASURES[1:]]
                    }
                )
                row.update(
                    {k: limits[k] if key == ("25", "all") else "" for k in ev.BOUNDS}
                )
                rows.append(ev.tidy(row))
        if (i + 1) % 50 == 0:
            print(src, "joint resamples", i + 1, "min eligible", minimum, flush=True)
    ranges = []
    for (budget, group), table in expected.items():
        values = results[budget, group]
        for j, (k, point_value) in enumerate(table.items()):
            data = values[np.isfinite(values[:, j]), j]
            low, median, high = (
                np.percentile(data, [2.5, 50, 97.5]) if len(data) else [np.nan] * 3
            )
            ranges.append(
                ev.tidy(
                    {
                        "source": src,
                        "budget": budget,
                        "group": group,
                        "metric": k,
                        "point": point_value,
                        "low": low,
                        "median": median,
                        "high": high,
                        "valid": len(data),
                        "resamples": COUNT,
                        "audit_draws_at_25": draws,
                        "min_eligible": minimum,
                        "seed": seed,
                    }
                )
            )
    out.mkdir(parents=True)
    write(out / "draws.csv", rows)
    write(out / "joint.csv", ranges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=jt.SOURCES)
    parser.add_argument("point", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    run(a.source, a.point, a.out)
