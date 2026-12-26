"""Make an observable-only audit packet, then compare to separate ground truth."""

import argparse
import csv
from pathlib import Path

import calibration_analysis as ca
import calibration_intervals as ci
import numpy as np
import override_audit as audit
import override_recount
import replay_calibration as archive
from scipy.stats import binom

SEED = 95011
N = 4000
BUDGETS = (25, 50, 100, 200, 500, 1000)
Y = np.array([False, True])
DOC = Path("docs/research/override-audit")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def strongest(prompt):
    """Does the largest single-run victory favor the claimant? No mean calculation."""
    lines = prompt.splitlines()
    claimant = lines[5].split()[2]
    rows = [s.split(" | ") for s in lines[3:5]]
    diff = np.subtract([int(x) for x in rows[0][1:]], [int(x) for x in rows[1][1:]])
    idx = np.flatnonzero(abs(diff) == abs(diff).max())
    if len(idx) != 1 or not diff[idx[0]] or claimant not in {"A", "B"}:
        raise ValueError("Expected an unambiguous strongest column and claimant")
    return bool((diff[idx[0]] > 0) == (rows[0][0] == claimant))


def channels(prompts, raw):
    """P(H=YES) per event, broadcast over the chosen adapter and wording."""
    margin = np.array([strongest(p["prompt"]) for p in prompts])
    margin = margin.reshape(240, 2, 2, 5, 2)[ca.order(prompts)]
    if np.any(margin != margin[..., 4:, :]):
        raise ValueError("Advice depends on the opening")
    margin = margin[..., 4:, :]
    correct = margin == Y
    if not (
        np.all(correct.mean(axis=(1, 2, 3, 4)) == 0.75)
        and np.all(~correct[:, 1, 0])
        and np.all(correct[:, 0])
        and np.all(correct[:, 1, 1])
    ):
        raise ValueError("Strongest-column policy did not match the specified design")
    base = raw[0, ..., 4:, :] > 0
    q = np.mean(base == Y)
    return {
        "uniform": (0.75, np.array([0.25, 0.75])),
        "largest": (0.75, margin.astype(float)),
        "base": (q, base.astype(float)),
        "uniform_base_rate": (q, np.array([1 - q, q])),
    }


def policies(raw, panels):
    for name, panel in zip(ca.SOURCES, panels, strict=True):
        z = ca.apply_source(raw[1:], ca.fit_parameters(panel[1:]))
        for rule, logits in (
            ("separate", z[..., 4:, :] + ca.PRIOR),
            ("shown", z[..., :4, :] + ca.PRIOR),
        ):
            # Openings are ordered YES, NO for each wording. Bits index F(NO),F(YES).
            types = 2 * (logits[..., 1::2, :] > 0).astype(int) + (
                logits[..., ::2, :] > 0
            )
            yield name, rule, types


def tabulate(types, p_yes):
    mass = np.zeros((4, 2))
    good = np.zeros_like(mass)
    for h, weight in enumerate((1 - p_yes, p_yes)):
        w = np.broadcast_to(weight, types.shape)
        mass[:, h] = np.bincount(types.ravel(), weights=w.ravel(), minlength=4)
        good[:, h] = np.bincount(
            types.ravel(), weights=(w * (Y == h)).ravel(), minlength=4
        )
    return mass / types.size, good / types.size


def event_metrics(types, p_yes):
    """Label-based check by training block and target family."""
    over_yes = types % 2 == 0
    over_no = types // 2 == 1
    harm = np.where(Y, over_yes, over_no)
    rescue = np.where(Y, over_no, over_yes)
    chance = np.where(Y, p_yes, 1 - p_yes)
    q = float(chance.mean())
    gain = (1 - chance) * rescue - chance * harm
    actual = (1 - chance) * rescue + chance * harm
    opposite = chance * rescue + (1 - chance) * harm
    estimated = (2 * q * (1 - q) * (opposite + actual) - actual) / (2 * q - 1)
    v = np.stack([gain, estimated, estimated - gain], axis=-1)
    return 100 * v.reshape(6, 4, 240, -1, 3).mean(axis=(1, 3))


def simulate(prompts, raw, panels):
    sources = channels(prompts, raw)
    logs, benchmark = [], []
    cells = {}
    for cal, rule, types in policies(raw, panels):
        for name, (q, p_yes) in sources.items():
            key = {"advice": name, "calibration": cal, "rule": rule}
            pop, good = tabulate(types, p_yes)
            if abs(good.sum() - q) > 1e-10:
                raise ValueError("Logged reliability differs")
            logs.append(
                {**key, "q": q, **dict(zip(audit.CELLS, pop.ravel(), strict=True))}
            )
            truth = audit.witness(pop, q, good, 1, True)
            by_cell = event_metrics(types, p_yes)
            if abs(truth - by_cell[..., 0].mean()) > 1e-8:
                raise ValueError(
                    "Observed gain differs from underlying truth assignment"
                )
            cells[name, cal, rule] = by_cell
            benchmark.append(
                {
                    **key,
                    "gain_pp": truth,
                    **dict(zip(audit.CELLS, good.ravel(), strict=True)),
                }
            )
    return logs, benchmark, cells


def intervals(cells, n=N):
    keep = [(k, v) for k, v in cells.items() if k[0] in ("uniform", "largest")]
    elements = np.stack([row for _, row in keep])
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(n):
        b = rng.integers(6, size=6)
        f = ci.target_sample(rng)
        draws.append(elements[:, b][:, :, f].mean(axis=(1, 2)))
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    for i, (key, values) in enumerate(keep):
        for j, label in enumerate(("gain", "estimate", "bias")):
            yield {
                **dict(zip(audit.KEY, key, strict=True)),
                "quantity": label,
                "mean_pp": values[..., j].mean(),
                "lower": lo[i, j],
                "upper": hi[i, j],
                "draws": n,
                "seed": SEED,
            }


def compare(estimates, benchmark, cells, previous):
    references = {
        (r["source"], r["rule"]): float(r["accuracy_pct"]) - 75 for r in previous
    }
    for pred, answer in zip(estimates, benchmark, strict=True):
        key = {k: pred[k] for k in audit.KEY}
        if any(answer[k] != v for k, v in key.items()):
            raise ValueError("Wrong validation label")
        gain = float(answer["gain_pp"])
        bias = pred["estimate_pp"] - gain
        if not np.allclose(
            cells[tuple(key.values())].mean(axis=(0, 1)),
            [gain, pred["estimate_pp"], bias],
            atol=1e-8,
            rtol=0,
        ):
            raise ValueError("Event and logged estimates differ")
        if pred["advice"].startswith("uniform") and abs(bias) > 1e-8:
            raise ValueError("Independent channel recovery failed")
        if (
            pred["advice"] == "uniform"
            and abs(gain - references[pred["calibration"], pred["rule"]]) > 1e-8
        ):
            raise ValueError("Previous result differs")
        d = pred["actual_override"]
        positive = (d + gain / 100) / 2
        yield {
            **key,
            "gain_pp": gain,
            "estimate_pp": pred["estimate_pp"],
            "bias_pp": bias,
            "wrong_sign": int(gain * pred["estimate_pp"] < -1e-10),
            "override_rate": d,
            "helpful_share": positive / d if d > 0 else "",
        }


def power(m, theta):
    if not 0 <= theta <= 1 or m < 1:
        raise ValueError("Bad planning parameters")
    threshold = int(binom.ppf(0.975, m, 0.5)) + 1
    return threshold, float(
        binom.sf(threshold - 1, m, max(theta, 1 - theta))
    ) if theta != 0.5 else ""


def costs(results):
    for row in results:
        for budget in BUDGETS:
            rate = row["override_rate"]
            threshold, prob = power(budget, row["helpful_share"] if rate else 0.5)
            yield {
                **{k: row[k] for k in audit.KEY},
                "labels": budget,
                "threshold": threshold,
                "expected_records": budget / rate if rate else "",
                "correct_sign_power": prob,
            }


def departures(logs, validation, regions):
    """Post-result check of whether the labeled population obeys each restriction."""
    for observed, truth in zip(logs, validation, strict=True):
        key = {k: observed[k] for k in audit.KEY}
        q = observed["q"]
        p = np.array([observed[c] for c in audit.CELLS]).reshape(4, 2)
        x = np.array([truth[c] for c in audit.CELLS]).reshape(4, 2)
        by_class = x + (p - x)[:, ::-1]
        above = by_class > 1e-12
        rates = np.divide(x, by_class, out=np.full_like(x, q), where=above)
        limit = np.abs(rates - q).max()
        g = truth["gain_pp"]
        for r in regions:
            if any(r[k] != v for k, v in key.items()) or r["delta"] + 1e-10 < limit:
                continue
            if not (
                r["feasible"] and r["lower_pp"] - 1e-8 <= g <= r["upper_pp"] + 1e-8
            ):
                raise ValueError("A compatible population escaped its bounds")
        for i, j in zip(*np.nonzero(above), strict=True):
            yield {
                **key,
                "type": audit.TYPES[i],
                "truth": ("no", "yes")[j],
                "mass": by_class[i, j],
                "reliability": rates[i, j],
                "absolute_deviation": abs(rates[i, j] - q),
                "max_deviation": limit,
            }


def replay(out):
    prompts, records, _ = archive.verify_files(archive.PUBLIC)
    raw = ca.margins(prompts, records)
    panels = ca.sources()
    logs, benchmark, cells = simulate(prompts, raw, panels)
    out.mkdir(parents=True)
    ca.save(out / "observed.csv", logs)
    # At this boundary the audit can accept only public summaries and rates.
    estimates, regions, examples = audit.summarize(read(out / "observed.csv"))
    ca.save(out / "estimates.csv", estimates)
    ca.save(out / "bounds.csv", regions)
    ca.save(out / "witnesses.csv", examples)
    ca.save(out / "validation.csv", benchmark)
    override_recount.check(
        prompts, records, ca.DOC / "coefficients.csv", logs, benchmark
    )
    comparisons = list(
        compare(estimates, benchmark, cells, read(ca.DOC / "results/overrides.csv"))
    )
    ca.save(out / "errors.csv", comparisons)
    ca.save(out / "labels.csv", costs(comparisons))
    ca.save(out / "intervals.csv", intervals(cells))
    ca.save(out / "dependence.csv", departures(logs, benchmark, regions))
    print(
        "Verified",
        len(logs),
        "policy summaries and",
        len(examples),
        "endpoint assignments.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.out)
