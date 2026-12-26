"""Aggregate in the fixed order split → task → source → archive. Units are fractions."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .policies import RULES
from .settings import ALPHA, DRAWS, MARGIN, PRIMARY, REFITS
from .study import BUDGETS, SPLITS

DIFFS = {
    "v_h": ("v", "h"),
    "h_s": ("h", "s"),
    "v_s": ("v", "s"),
    "prior": ("v", "no_prior"),
    "s_empirical": ("s", "empirical"),
    "equal_h": ("equal", "h"),
    "v_equal": ("v", "equal"),
    "ridge_h": ("ridge", "h"),
    "scaled_h": ("ridge_scaled", "h"),
    "reg": ("ridge", "ridge_scaled"),
    "v_weak_max": ("v", "h_fixed"),
    "max_increment": ("h", "h_fixed"),
}
ORDER = ["source", "task", "budget"]


def save(df, out, key, compress=False):
    path = out / (key + ".csv")
    if compress:
        with gzip.GzipFile(
            filename=path.with_suffix(".csv.gz"), mode="wb", mtime=0
        ) as fp:
            df.to_csv(fp, index=False, float_format="%.15g")
    else:
        df.to_csv(path, index=False)


def add_contrasts(d):
    for name, (left, right) in DIFFS.items():
        if left in d and right in d:
            d[name] = d[left] - d[right]
    return d


def levels(rows):
    """Macro weighting. Blank controls at zero labels remain undefined."""
    tasks = rows.groupby(ORDER, sort=False).mean(numeric_only=True)
    sources = tasks.groupby(["source", "budget"], sort=False).mean(numeric_only=True)
    macro = sources.groupby("budget", sort=False).mean().reindex(BUDGETS)
    return tasks.reset_index(), sources.reset_index(), macro.reset_index()


def summarize(samples, point):
    m = np.asarray(samples)
    low, high = np.quantile(m, [ALPHA, 1 - ALPHA])
    return {
        "point": point,
        "low": low,
        "high": high,
        "sd": m.std(ddof=1),
        "shift": m.mean() - point,
        "draws": len(m),
    }


def gate(primary, lower, omissions, complete):
    checks = {
        "above_one_point": bool(primary > MARGIN),
        "positive_lower": bool(lower > 0),
        "every_omission_positive": bool(len(omissions) > 0 and min(omissions) > 0),
        "complete_positive": bool(complete > 0),
    }
    return {
        "continue_study": all(checks.values()),
        "v_h": primary,
        "lower": lower,
        "worst_omission": min(omissions),
        "complete_v_h": complete,
        "checks": checks,
    }


def raw_records(part, data, out):
    marker = json.loads((data / "point.json").read_text())
    if marker["part"] != part or len(marker["tasks"]) != (12 if part == "test" else 75):
        raise ValueError("Missing tasks")
    for stage in ("fixed", "refit"):
        other = json.loads((data / f"{stage}.json").read_text())
        if (marker["part"], list(marker["tasks"])) != (
            other["part"],
            list(other["tasks"]),
        ):
            raise ValueError(stage)
    index = []
    rows = []
    for name in marker["tasks"]:
        p = data / name
        info = json.loads((p / "inventory.json").read_text())
        frame = pd.read_csv(p / "point.csv")
        if (
            list(frame.budget) != list(BUDGETS) * SPLITS
            or not (frame.task == name).all()
            or not (frame.source == info["source"]).all()
            or not np.array_equal(
                frame.split, np.repeat(np.arange(SPLITS), len(BUDGETS))
            )
        ):
            raise ValueError(f"Changed design in {name}")
        if (frame.n_complete == 0).any() or frame[
            ["v", "s", "h", "complete_v_h"]
        ].isna().any().any():
            raise ValueError(f"Undefined comparison {name}")
        with np.load(p / "calculations.npz") as calc:
            pooled = np.mean([calc[f"individual_{i}"] for i in range(SPLITS)], axis=0)
        frame["h_pooled"] = pooled.max()
        frame["h_reselection"] = frame.h - frame.h_pooled
        frame["v_pooled"] = frame.v - frame.h_pooled
        frame["disjoint_gap"] = frame.h - frame.disjoint
        frame["v_disjoint"] = frame.v - frame.disjoint
        frame["h_fixed"] = frame.h
        with np.load(p / "fixed.npz") as f, np.load(p / "refit.npz") as j:
            info.update(
                fixed_redraws=int(f["rejected"]),
                joint_redraws=int(j["rejected"]),
                refit_fallbacks=int((j["flags"] != "ok").sum()),
                refit_mean_distinct=float(j["unique"].mean()),
            )
        info["failures"] = int((frame.status == "fail").sum())
        info["nonpositive"] = int((frame.status == "allneg").sum())
        info["no_prior_failures"] = int((frame.no_prior_status == "fail").sum())
        info["no_prior_nonpositive"] = int((frame.no_prior_status == "allneg").sum())
        rows.append(add_contrasts(frame))
        index.append(info)
    table = pd.concat(rows, ignore_index=True)
    index = pd.DataFrame(index)
    if index.source.nunique() != (12 if part == "test" else 56):
        raise ValueError("Unexpected roster of sources")
    if not np.allclose(table.v_h + table.h_s, table.v_s, atol=1e-12, rtol=0):
        raise ValueError("Decomposition failed")
    save(table, out, "split", compress=True)
    save(index, out, "inventory")
    return table, index


def replicas(method, p):
    with np.load(p / f"{method}.npz") as f:
        cols = f["metrics"].tolist()
        if method == "refit":
            a = f["score"].mean(axis=1)[:, None, :]
        else:
            a = f["mean"]
    return add_contrasts({name: a[:, :, i] for i, name in enumerate(cols)})


def intervals(part, data, out, index, sources, overall):
    # Multiple tasks per training source have local cluster IDs. Training
    # summaries average their independent streams, not inferential intervals.
    rows = []
    changes = []
    for method, k_values in [("fixed", BUDGETS), ("refit", (PRIMARY,))]:
        count = (DRAWS if method == "fixed" else REFITS)[part]
        sums = {}
        for src, subset in index.groupby("source", sort=False):
            raw = [replicas(method, data / name) for name in subset.task]
            scores = {key: np.mean([r[key] for r in raw], axis=0) for key in raw[0]}
            for key, x in scores.items():
                if x.shape != (count, len(k_values)):
                    raise ValueError("Unexpected draw counts")
                if key not in sums:
                    sums[key] = np.zeros_like(x)
                sums[key] += x / index.source.nunique()
            pts = sources[sources.source == src].set_index("budget")
            for key, values in scores.items():
                for j, k in enumerate(k_values):
                    if pd.isna(pts.loc[k, key]):
                        continue
                    rows.append(
                        dict(
                            method=method,
                            source=src,
                            budget=k,
                            metric=key,
                            **summarize(values[:, j], pts.loc[k, key]),
                        )
                    )
        macro = overall.set_index("budget")
        for key, values in sums.items():
            for j, k in enumerate(k_values):
                if pd.isna(macro.loc[k, key]):
                    continue
                rows.append(
                    dict(
                        method=method,
                        source="ALL",
                        budget=k,
                        metric=key,
                        **summarize(values[:, j], macro.loc[k, key]),
                    )
                )
            if method == "fixed":
                for k, later in [(0, 100), (25, 100), (50, 100), (100, -1), (25, -1)]:
                    if pd.isna(macro.loc[k, key]):
                        continue
                    changes.append(
                        dict(
                            start=k,
                            end=later,
                            metric=key,
                            **summarize(
                                values[:, k_values.index(later)]
                                - values[:, k_values.index(k)],
                                macro.loc[later, key] - macro.loc[k, key],
                            ),
                        )
                    )
        if part == "test":
            draws = pd.DataFrame({key: val.ravel() for key, val in sums.items()})
            draws.insert(0, "budget", np.tile(k_values, count))
            draws.insert(0, "rep", np.repeat(np.arange(count), len(k_values)))
            save(draws, out, method + "_draws", compress=True)
    summary = pd.DataFrame(rows)
    save(summary, out, "sensitivity", compress=True)
    save(pd.DataFrame(changes), out, "changes")
    return summary


def calls(overall, rows):
    """Screen votes on calibration cases are reused. No simulated cash costs."""
    charges = []
    for row in overall.itertuples():
        sl = rows[rows.budget == row.budget]
        for method in RULES:
            if pd.isna(getattr(row, method)):
                continue
            audit = method != "equal" and row.budget != 0
            charges.append(
                {
                    "method": method,
                    "budget": row.budget,
                    "agreement": getattr(row, method),
                    "screen_calls": row.screen_calls if audit else 0,
                    "new_labels_mean": row.labels if audit else 0,
                    "new_labels_min": sl.labels.min() if audit else 0,
                    "new_labels_max": sl.labels.max() if audit else 0,
                    "calls_per_decision": 1 if method in ("s", "empirical") else 30,
                }
            )
    return pd.DataFrame(charges)


def run(part, data, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, index = raw_records(part, data, out)
    task, source, overall = levels(rows)
    for name, frame in zip(
        ["task", "source", "macro"], [task, source, overall], strict=True
    ):
        frame = frame.drop(columns=["s_id", "h_id", "split"])
        save(frame, out, name)
    summary = intervals(part, data, out, index, source, overall)
    save(calls(overall, rows), out, "calls")
    records = []
    src = source[source.budget == PRIMARY]
    for exclude in src.source:
        other = src[src.source != exclude]
        records.append(
            dict(
                omitted=exclude,
                **other[["v_h", "h_s", "v_s", "complete_v_h"]].mean().to_dict(),
            )
        )
    omitted = pd.DataFrame(records)
    save(omitted, out, "omissions")
    m = overall.set_index("budget").loc[PRIMARY]
    lower = summary.loc[
        (summary.method == "refit")
        & (summary.source == "ALL")
        & (summary.metric == "v_h"),
        "low",
    ].item()
    decision = gate(m.v_h, lower, omitted.v_h.tolist(), m.complete_v_h)
    decision["part"] = part
    if part == "train":
        decision["rehearsal_only"] = True
    (out / "screen.json").write_text(
        json.dumps(decision, indent=2, allow_nan=False) + "\n"
    )
    print(part, "complete", len(rows), len(index), len(src))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("train", "test"))
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
