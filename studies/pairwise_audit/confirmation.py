"""Prospective planning illustrations. Zero model calls or new sources."""

import csv
import json
from math import ceil, log, sqrt
from statistics import NormalDist

import numpy as np
from scipy.stats import nbinom

from studies.review_value.predictor.archive import (
    checked,
    components,
    DATA,
    ROSTER,
    LINKS,
    PUBLIC,
    SUMMARY,
)
from .design import A, B, C, TOTAL, counts, tables, require

SEED = 731307
MC = 10000
Z = NormalDist().inv_cdf
MARGIN = 0.001


def sizing(variance, distance=0.001, central=False):
    """Normal design at 80% power. Central interval containment spends two tails."""
    return ceil((Z(0.975) + Z(0.9 if central else 0.8)) ** 2 * variance / distance**2)


def old_inputs():
    """Independence checks and work rates from a disjoint *scored release*, never the pilot."""
    m = json.loads(checked(PUBLIC / "results/summary.json", SUMMARY))
    edges = json.loads(checked(ROSTER / "source_links.json", LINKS))
    groups = set()
    triggers = set()
    for task in ("tabfact", "boolq"):
        raw = checked(DATA / f"draft_eval/private/joined/{task}.jsonl", m["access"]["signed"][task])
        for line in raw.splitlines():
            r = json.loads(line)
            groups.add(r["group"])
            if None not in r["drafts"] and len(set(r["drafts"])) == 2:
                triggers.add(r["group"])
    require(
        len(groups) == 2900
        and len(triggers) == len(set(components(triggers, edges).values())) == 200,
        "Planning inputs must be independent source components",
    )
    return len(groups), len(set(components(groups, edges).values())), len(triggers)


def historical_rates(n, ns):
    """One 3-draft screen and two 9-response banks. Historical amortization only."""
    checks = json.loads((PUBLIC / "predictions/checks.json").read_bytes())["charges"]
    usage = json.loads((PUBLIC / "results/usage.json").read_bytes())
    meter = usage["provider_by_phase"]["evaluation"]
    total_s = sum(d["measured_worker_s"] for d in checks.values())
    elapsed = {k: d["measured_worker_s"] / d["total"]["requests"] for k, d in checks.items()}
    # The adaptive policy dispatched one three-reader panel per triggered split.
    # Six such panels in expectation = 2 full grids. Three requests per writer.
    with (PUBLIC / "report/tables/policies.csv").open() as f:
        rows = list(csv.DictReader(f))
    rates = {}
    for phase in ("writer", "dual_bank"):

        def aggregate(col, phase=phase):
            return sum(
                int(r["n"])
                * float(r[col])
                * (
                    int(r["policy"] == "writer")
                    if phase == "writer"
                    else 6 * (int(r["policy"] == "adaptive") - int(r["policy"] == "writer"))
                )
                for r in rows
            ) / (n if phase == "writer" else ns)

        unit = {k: aggregate(k) for k in ("nominal", "calls", "input", "output")}
        require(abs(unit["nominal"] - (3 if phase == "writer" else 18)) < 1e-9, "Wrong scale")
        sec = (
            3 * elapsed["qwen"]
            if phase == "writer"
            else 6 * sum(v for k, v in elapsed.items() if k != "qwen")
        )
        rates[phase] = dict(
            **unit, historical_worker_seconds=sec, historical_usd=sec * meter / total_s
        )
    return rates


def resources(rates, signals, n, ns):
    q = ns / n
    out = []
    for name, need in signals.items():
        mean = need / q
        cap = need + int(nbinom.ppf(0.95, need, q))
        combined = {
            k: mean * rates["writer"][k] + need * rates["dual_bank"][k] for k in rates["writer"]
        }
        out.append(
            dict(
                design=name,
                independent_splits=need,
                expected_screens=mean,
                screens_for_95pct_supply=cap,
                **combined,
                historical_3x_usd=3 * combined["historical_usd"],
                adjudication_hours=need * 2.2 * 6 / 60,
            )
        )
    return out


def discrete(z, p):
    support, index = np.unique(z, return_inverse=True)
    weight = np.bincount(index.ravel(), weights=p.ravel(), minlength=len(support))
    ok = weight > 0
    return support[ok].astype(float), weight[ok] / weight[ok].sum()


def signed_law(old, mean):
    """Retain the old absolute frequencies. Tilt only a synthetic sign probability."""
    n = sum(h["split_operational"] for h in old)
    p1 = sum(h["split_abs_1_in_18"] for h in old) / n
    p2 = sum(h["split_abs_2_in_18"] for h in old) / n
    plus = (1 + mean / ((p1 + 2 * p2) / 18)) / 2
    require(0 <= plus <= 1, "Synthetic sign not feasible")
    return np.arange(-2, 3) / 18, np.array(
        [(1 - plus) * p2, (1 - plus) * p1, 1 - p1 - p2, plus * p1, plus * p2]
    )


def repeated_law(fail=0.0, rms=0.0, same_draw=False):
    """Exact distribution of the cross-bank product in synthetic worlds.

    The null has independent fair responses across slots and banks. A known
    prevalence of stable copying tables creates an alternative with RMS = rms.
    For the invalid reuse check score a bank against itself.
    """
    g = tables()
    weights = np.array([(1 - fail) / 2, (1 - fail) / 2, fail])[g].prod((1, 2))
    values = counts()[:, A, C] - counts()[:, B, C]
    v, p = discrete(values, weights)
    if same_draw:
        a, b = discrete(v**2, p)
    else:
        a, b = discrete(np.outer(v, v), np.outer(p, p))
    frac = (rms / (2 / 9)) ** 2
    require(0 <= frac <= 1, "Synthetic RMS out of range")
    return discrete(np.r_[a, 12**2] / TOTAL**2, np.r_[b * (1 - frac), frac])


def simulation(x, p, n, rng, signed):
    """Studentized normal approximation in synthetic cohorts with one start per source."""
    h = rng.multinomial(n, p, size=MC)
    means = h @ x / n
    se = np.sqrt(np.maximum(h @ (x**2) - n * means**2, 0.0) / n / (n - 1))
    lo, hi = means - Z(0.975) * se, means + Z(0.975) * se
    return dict(
        expected=p @ x,
        sd=sqrt(p @ (x**2) - (p @ x) ** 2),
        simulated_mean=means.mean(),
        positive_lower=np.mean(lo > 0),
        negative_upper=np.mean(hi < 0),
        materially_positive=np.mean(lo > MARGIN) if signed else None,
        materially_negative=np.mean(hi < -MARGIN) if signed else None,
        inside_margin=np.mean((lo > -MARGIN) & (hi < MARGIN)) if signed else None,
    )


def plan(old):
    n, groups, ns = old_inputs()
    x, p = signed_law(old, 0.0)
    second = p @ (x**2)
    require(
        abs(
            second
            - sum(t["split_operational"] * t["split_delta_W_second_moment"] for t in old) / ns
        )
        < 1e-12,
        "Mismatch in old signed variance planning proxy",
    )
    # Conditional on the planning stratum mix and independent triggered components.
    guarded = min((1 / 9) ** 2, second + (1 / 9) ** 2 * sqrt(log(20) / (2 * ns)))
    x2, p2 = repeated_law(rms=0.01)
    second2 = p2 @ (x2**2) - (p2 @ x2) ** 2
    signals = {
        "signed_perfect_repeat": sizing(second),
        "signed_zero_correlation": sizing(second / 2),
        "signed_guarded_proxy": sizing(guarded),
        "signed_absolute_bound": sizing(1 / 81),
        "equivalence_at_zero": sizing(second, central=True),
        "cross_product_rms_1pp": sizing(second2, distance=0.01**2),
        "new_disjoint_pilot": 500,
    }
    rng = np.random.default_rng(SEED)
    sims = []
    for name, n1 in signals.items():
        if name not in {
            "signed_perfect_repeat",
            "equivalence_at_zero",
            "cross_product_rms_1pp",
            "new_disjoint_pilot",
        }:
            continue
        for effect in (-0.002, 0.0, 0.001, 0.002):
            z, q = signed_law(old, effect)
            sims.append(
                dict(
                    design=name,
                    splits=n1,
                    channel="signed_tilt",
                    parameter=effect,
                    **simulation(z, q, n1, rng, True),
                )
            )
        for channel, kw in [
            ("fair_null", {}),
            ("failure_null", dict(fail=0.05)),
            ("reuse_invalid", dict(same_draw=True)),
            ("copy_mixture", dict(rms=0.01)),
        ]:
            z, q = repeated_law(**kw)
            sims.append(
                dict(
                    design=name,
                    splits=n1,
                    channel=channel,
                    parameter=next(iter(kw.values()), 0.0),
                    **simulation(z, q, n1, rng, False),
                )
            )
    rates = historical_rates(n, ns)
    meta = dict(
        historical_inputs=n,
        components=groups,
        splits=ns,
        second_moment=second,
        guarded_proxy=guarded,
        planning_seed=SEED,
        replicates=MC,
    )
    return dict(
        power=sims,
        planning_inputs=[meta],
        cost_projection=resources(rates, signals, n, ns),
        historical_units=[dict(stage=k, **v) for k, v in rates.items()],
    )
