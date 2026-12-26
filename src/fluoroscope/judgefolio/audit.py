"""Check the aggregation and decision without calling the reporting implementation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .release import STUDY

METRICS = [
    "v",
    "s",
    "h",
    "v_h",
    "h_s",
    "v_s",
    "equal",
    "empirical",
    "no_prior",
    "ridge",
    "ridge_scaled",
    "random_v_h",
    "complete_v_h",
    "fair_v_h",
]


def uniform(values):
    """Normalize inverse multiplicities from the split ledger, without group means."""
    weights = (
        1
        / values.groupby("source").task.transform("nunique")
        / values.groupby("task").task.transform("size")
        / values.source.nunique()
    ).to_numpy()
    compare(weights.sum(), 1.0)
    return weights @ values[METRICS].to_numpy()


def compare(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-11, equal_nan=True)


def verify_tables(part, out):
    x = pd.read_csv(out / "split.csv.gz")
    inv = pd.read_csv(out / "inventory.csv", keep_default_na=False)
    expected = pd.read_csv(STUDY / "seeds.csv", keep_default_na=False)
    expected = expected.loc[expected.part == part]
    pd.testing.assert_frame_equal(
        inv[
            ["task", "source", "family", "split_seed", "tie_seed", "exclusions"]
        ].reset_index(drop=True),
        expected[["task", "source", "family", "split", "tie", "exclusions"]]
        .rename(columns={"split": "split_seed", "tie": "tie_seed"})
        .reset_index(drop=True),
    )
    if (
        len(x) != 100 * len(inv)
        or set(x.budget) != {-1, 0, 25, 50, 100}
        or x.duplicated(["task", "split", "budget"]).any()
    ):
        raise ValueError("Missing or duplicated coverage")
    compare(x.v - x.s, x.v_h + x.h_s)
    compare(x.v_h, x.v_rescue - x.v_loss)
    compare(x.labels, np.where(x.budget == -1, x.pool, x.budget))
    compare(x.screen_calls, np.where(x.budget == 0, 0, 30 * x.pool))
    compare(x[x.budget == 100].ridge, x[x.budget == 100].ridge_scaled)
    compare(x.groupby(["task", "split"]).h.nunique(), 1)
    compare(x.groupby(["task", "split"]).equal.nunique(), 1)
    if (x.h_s < 0).any() or (x.v_h.abs() > 1).any():
        raise ValueError("Impossible gain")
    overall = pd.read_csv(out / "macro.csv").set_index("budget")
    sources = pd.read_csv(out / "source.csv").set_index(["source", "budget"])
    for k, frame in x.groupby("budget"):
        compare(uniform(frame), overall.loc[k, METRICS])
        for src, rows in frame.groupby("source"):
            compare(uniform(rows), sources.loc[(src, k), METRICS].to_numpy(float))
    primary = x[x.budget == 100]
    loo = pd.read_csv(out / "omissions.csv").set_index("omitted")
    for src in primary.source.unique():
        compare(
            uniform(primary[primary.source != src])[3:6],
            loo.loc[src, ["v_h", "h_s", "v_s"]],
        )
    decision = json.loads((out / "screen.json").read_text())
    v = uniform(primary)
    s = pd.read_csv(out / "sensitivity.csv.gz")
    lower = s.loc[
        (s.source == "ALL") & (s.method == "refit") & (s.metric == "v_h"), "low"
    ].item()
    compare(
        [
            decision["v_h"],
            decision["lower"],
            decision["complete_v_h"],
            decision["worst_omission"],
        ],
        [v[3], lower, v[-2], loo.v_h.min()],
    )
    if (
        bool(v[3] > 0.01 and lower > 0 and v[-2] > 0 and loo.v_h.min() > 0)
        != decision["continue_study"]
    ):
        raise ValueError("Incorrect decision")
    joint = pd.read_csv(out / "refit_draws.csv.gz")
    fixed = pd.read_csv(out / "fixed_draws.csv.gz")
    compare([len(joint), len(fixed)], [2000, 25000] if part == "test" else [120, 2500])
    for draws, key in ((joint, "refit"), (fixed, "fixed")):
        compare(draws.v - draws.h, draws.v_h)
        compare(draws.v_s, draws.v_h + draws.h_s)
        for k, block in draws.groupby("budget"):
            stats = s[
                (s.source == "ALL") & (s.method == key) & (s.budget == k)
            ].set_index("metric")
            for metric, r in stats.iterrows():
                compare(block[metric].quantile([0.025, 0.975]), [r.low, r.high])
                compare(block[metric].mean() - r.point, r["shift"])
    return len(x)


def verify_raw(part, data, out):
    # Validate the actual replicates behind the released quantiles separately
    # from the per-item arithmetic checked by recount.py.
    inv = pd.read_csv(out / "inventory.csv")
    stats = pd.read_csv(out / "sensitivity.csv.gz")
    for key in ["refit", "fixed"]:
        weights = inv.source.map(1 / inv.source.value_counts()) / inv.source.nunique()
        v = []
        failed = 0
        for task in inv.task:
            with np.load(data / task / f"{key}.npz") as draw:
                cols = list(draw["metrics"])
                if key == "refit":
                    a = draw["score"].mean(1)
                    failed += int((draw["flags"] == "fail").sum())
                else:
                    a = draw["mean"][:, 3]
                v.append(a[:, cols.index("v")] - a[:, cols.index("h")])
        series = weights.to_numpy() @ np.vstack(v)
        r = stats[
            (stats.source == "ALL")
            & (stats.method == key)
            & (stats.metric == "v_h")
            & (stats.budget == 100)
        ].iloc[0]
        compare(np.quantile(series, [0.025, 0.975]), [r.low, r.high])
        draws = pd.read_csv(out / f"{key}_draws.csv.gz")
        compare(series, draws.loc[draws.budget == 100, "v_h"])
        print(key, "replicates", len(series), "refit failures", failed)
    numerical = pd.read_csv(out / "recount.csv")
    compare(numerical.audits.sum(), len(inv) * 100)
    compare(
        numerical.joint_fits.sum(), len(inv) * 20 * (120 if part == "train" else 2000)
    )
    for col in ("point_error", "max_joint_error"):
        compare(numerical[col], 0.0)
    print(
        "Alternate solver changes",
        numerical.point_flips.sum(),
        numerical.joint_flips.sum(),
    )


def write_provenance(data, out):
    stages = {
        stage: json.loads((data / f"{stage}.json").read_text())
        for stage in ("point", "fixed", "refit")
    }
    records = {
        p.relative_to(data).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(data.glob("*/*"))
        if p.is_file()
    }
    (out / "provenance.json").write_text(
        json.dumps({"stages": stages, "raw_sha256": records}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("train", "test"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    print("Checked split records", verify_tables(args.part, args.out))
    if args.data:
        verify_raw(args.part, args.data, args.out)
        write_provenance(args.data, args.out)
