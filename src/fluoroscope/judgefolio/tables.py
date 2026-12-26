"""Generate human-readable numerical tables from the same data as the figures."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .settings import PRIMARY


def pct(value, diff=False):
    if pd.isna(value):
        return "—"
    s = f"{100 * value:+.3f}" if diff else f"{100 * value:.3f}"
    return s.replace("-", "−") if s not in ("-0.000", "+0.000") else "0.000"


def name(n):
    return "Full" if n == -1 else str(n)


def grid(headers, rows):
    return [
        "| " + " | ".join(str(x) for x in row) + " |"
        for row in (headers, ["---"] + ["---:"] * (len(headers) - 1), *rows)
    ]


def render(data, out):
    part = json.loads((data / "screen.json").read_text())["part"]
    macro = pd.read_csv(data / "macro.csv").set_index("budget")
    effect = pd.read_csv(data / "sensitivity.csv.gz")
    calls = pd.read_csv(data / "calls.csv")
    inv = pd.read_csv(data / "inventory.csv")
    src = pd.read_csv(data / "source.csv")
    changes = pd.read_csv(data / "changes.csv")
    omitted = pd.read_csv(data / "omissions.csv").set_index("omitted")
    at = src[src.budget == PRIMARY].set_index("source")
    joint = effect[effect.method == "refit"].set_index(["source", "metric"])
    fixed = effect[(effect.method == "fixed") & (effect.source == "ALL")].set_index(
        ["budget", "metric"]
    )

    def interval(row):
        return f"[{pct(row.low, True)}, {pct(row.high, True)}]"

    samples = inv.source.nunique()
    desc = "Training rehearsal" if part == "train" else "External evaluation"
    doc = [
        f"# {desc} in numbers",
        "",
        (
            f"{samples} sources, {len(inv)} tasks, {inv.n.sum():,} labeled items. "
            "Each source has the same weight. The 20 overlapping cluster splits are averaged within a task. "
            "Agreement is a percentage. Differences and ranges are in percentage points. "
            "Brackets show resampling sensitivity, without a coverage guarantee."
        ),
        "",
        "## Learned vote V, posterior single S and hindsight H",
        "",
        *grid(
            ["New labels", "V", "S", "H", "V − H", "H − S", "V − S"],
            [
                [
                    name(k),
                    *[
                        pct(r[a], a in ("v_h", "h_s", "v_s"))
                        for a in ["v", "s", "h", "v_h", "h_s", "v_s"]
                    ],
                ]
                for k, r in macro.iterrows()
            ],
        ),
        "",
        "## All voting and selection rules",
        "",
        *grid(
            [
                "New labels",
                "Equal",
                "Empirical single",
                "S",
                "V",
                "No prior",
                "Ridge",
                "Scaled ridge",
                "H",
            ],
            [
                [
                    name(k),
                    *[
                        pct(r[a])
                        for a in [
                            "equal",
                            "empirical",
                            "s",
                            "v",
                            "no_prior",
                            "ridge",
                            "ridge_scaled",
                            "h",
                        ]
                    ],
                ]
                for k, r in macro.iterrows()
            ],
        ),
        "",
        (
            "Zero means no new target labels. Full uses every available pilot reference. "
            "The empirical single and ridge require target labels. Both ridge penalties equal one at 100."
        ),
        "",
        "## Cluster resampling at 100 labels",
        "",
        *grid(
            [
                "Contrast",
                "Estimate",
                "Joint refits",
                "Joint SD",
                "Joint mean shift",
                "Fixed fits",
            ],
            [
                [
                    title,
                    pct(r.point, True),
                    interval(r),
                    pct(r.sd),
                    pct(r["shift"], True),
                    interval(fixed.loc[PRIMARY, key]),
                ]
                for key, title in [("v_h", "V − H"), ("h_s", "H − S"), ("v_s", "V − S")]
                for r in [joint.loc["ALL", key]]
            ],
        ),
        "",
        (
            "The same cluster multiplicity applies to all appearances of that cluster in every split. "
            "Both calculations reselect H. Only joint draws rebuild the audit. "
            f"The mean benefit to H of reselecting within a joint draw was {pct(joint.loc[('ALL', 'max_increment'), 'shift'])} pp."
        ),
        "",
        "## What the next labels buy",
        "",
        *grid(
            ["Change", "ΔV", "ΔS", "Δ(V − H)", "Δ(V − S)", "Range for Δ(V − S)"],
            [
                [
                    f"{name(i)} to {name(j)}",
                    *[
                        pct(t.loc[key, "point"], True)
                        for key in ("v", "s", "v_h", "v_s")
                    ],
                    interval(t.loc["v_s"]),
                ]
                for (i, j), g in changes.groupby(["start", "end"], sort=False)
                for t in [g.set_index("metric")]
            ],
        ),
        "",
        "Ranges here reuse cluster draws across budgets and keep the fitted rules fixed.",
        "",
        "## Sources at 100 labels",
        "",
        *grid(
            [
                "Source",
                "V − H",
                "Joint range",
                "H − S",
                "V − S",
                "Joint range",
                "Macro V − H without source",
            ],
            [
                [
                    key,
                    pct(r.v_h, True),
                    interval(joint.loc[key, "v_h"]),
                    pct(r.h_s, True),
                    pct(r.v_s, True),
                    interval(joint.loc[key, "v_s"]),
                    pct(omitted.loc[key, "v_h"], True),
                ]
                for key, r in at.iterrows()
            ],
        ),
        "",
        "## Robustness checks at 100 labels",
        "",
        *grid(
            ["View", "V − H", "V − S"],
            [
                [
                    title,
                    pct(macro.loc[PRIMARY, prefix + "v_h"], True),
                    pct(macro.loc[PRIMARY, prefix + "v_s"], True),
                ]
                for title, prefix in [
                    ("Original", ""),
                    ("All 30 votes valid", "complete_"),
                    ("Half credit for an unavailable decision", "fair_"),
                    ("Random pilot order", "random_"),
                ]
            ],
        ),
        "",
        *grid(
            ["Hindsight comparison", "Difference (pp)"],
            [
                [title, pct(macro.loc[PRIMARY, key], True)]
                for key, title in [
                    ("h_reselection", "H minus pooled-split best member"),
                    ("disjoint_gap", "H minus full-pilot winner"),
                    ("v_pooled", "V minus pooled-split best member"),
                    ("v_disjoint", "V minus full-pilot winner"),
                    ("v_rescue", "V gains on cases the H winner misses"),
                    ("v_loss", "V losses on cases the H winner gets right"),
                ]
            ],
        ),
        "",
        "## Resource accounting",
        "",
        *grid(
            [
                "Policy at 100",
                "Screen calls",
                "New labels",
                "Calls per later decision",
                "Agreement",
            ],
            [
                [
                    title,
                    f"{r.screen_calls:,.1f}",
                    f"{r.new_labels_mean:.0f}",
                    int(r.calls_per_decision),
                    pct(r.agreement),
                ]
                for k, title in [
                    ("s", "Posterior single"),
                    ("empirical", "Empirical single"),
                    ("v", "JudgeFolio"),
                    ("no_prior", "No history"),
                    ("ridge", "Either ridge"),
                    ("equal", "Equal majority"),
                ]
                for r in calls[
                    (calls.budget == PRIMARY) & (calls.method == k)
                ].itertuples()
            ],
        ),
        "",
        (
            "These are nominal attempts, including invalid votes. The pilot screen includes the audited votes. "
            "H requires unavailable future references. We show no deployment cost for H. "
            "All input judgments were archived. There was no paid inference."
        ),
        "",
        (
            "The [split ledger](split.csv.gz), [sensitivity draws summarized by source](sensitivity.csv.gz), "
            "[paired changes](changes.csv), [member checks](recount.csv) and [inventory](inventory.csv) give the underlying calculations."
        ),
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(doc) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    render(**vars(parser.parse_args()))
