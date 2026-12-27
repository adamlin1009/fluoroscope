"""Publishable aggregate validation diagnostics from private out-of-fold records."""

import argparse
import csv
import json
import re

import numpy as np
from scipy.stats import rankdata

from .archive import DEVELOPMENT, SIZES, require, targets
from .runtime import AXES, transition


def top(score, proportion):
    """Include every tied score with equal fractional weight."""
    if not len(score) or not 0 <= proportion <= 1 or not np.isfinite(score).all():
        raise ValueError("Invalid ranking")
    quota = len(score) * proportion
    if quota == 0:
        return np.zeros(len(score))
    boundary = np.sort(score)[-int(np.ceil(quota))]
    mask = score > boundary
    tied = score == boundary
    return mask.astype(float) + tied * ((quota - mask.sum()) / tied.sum())


def calibration(estimate, actual):
    """Deciles of the prediction. Split ties fractionally across bins."""
    frontier = np.zeros(len(estimate))
    for k in range(1, 11):
        nxt = top(-estimate, k / 10)
        w = nxt - frontier
        yield dict(
            decile=k,
            weight=w.sum(),
            predicted=estimate @ w / w.sum(),
            observed=actual @ w / w.sum(),
        )
        frontier = nxt


def diagnostics(estimate, actual, risk=False):
    err = estimate - actual
    centered = estimate - estimate.mean()
    covariance = centered @ actual
    ss = centered @ centered
    out = dict(
        n=len(actual),
        predicted=estimate.mean(),
        observed=actual.mean(),
        mse=np.mean(err**2),
        bias=err.mean(),
        slope=covariance / ss if ss > 1e-14 else None,
        auroc=None,
    )
    if risk:
        event = actual > 0.5
        pos = event.sum()
        neg = len(actual) - pos
        if pos and neg:
            out["auroc"] = (rankdata(estimate)[event].sum() - pos * (pos + 1) / 2) / (pos * neg)
    return out


def routes(predictions, observed, split, denominator):
    n = len(split)
    scores = dict(random=np.ones(n), disagreement=split.astype(float), **predictions)
    for key, item in scores.items():
        if key in ("harm", "lost", "wrong", "defer", "panel_failure_raw"):
            continue  # diagnostics for individual events do not rank cases by expected harm
        w = top(item, 0.1)
        gain = w @ observed["value"]
        selected = w.sum()
        yield dict(
            score=key,
            valid=n,
            denominator=denominator,
            selected=selected,
            disputes=w @ split,
            boundary_ties=np.count_nonzero((w > 0) & (w < 1)),
            predicted_direct_gain=w @ predictions["value"] / selected,
            observed_gain=gain / selected,
            gain_per_valid=gain / n,
            gain_per_input=gain / denominator,
            writer_error=w @ observed["risk"] / selected,
            rescue=w @ observed["correction"] / selected,
            spoil=w @ observed["harm"] / selected,
            lost=w @ observed["lost"] / selected,
        )


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def diagnostic_target(name):
    if name.startswith("risk"):
        return "risk"
    if name.startswith("value") or name in ("component_value", "srr_adjusted"):
        return "value"
    if name in ("lexical", "semantic", "srr", "rescue_only"):
        return None
    return name


def summarize(folder):
    cases = [
        json.loads(line) for line in (folder / "development.private.jsonl").read_text().splitlines()
    ]
    joint = np.array([targets(case) for case in cases])
    obs = transition(joint)
    obs.update(
        value=obs.pop("component_value"),
        risk=joint[:, 3:].sum(axis=1),
        panel_failure_raw=obs["wrong"] + obs["defer"],
    )
    disputed = np.array([x["stratum"] == "disputed" for x in cases])
    data = np.array([x["corpus"] for x in cases])
    components = np.array([x["component"] for x in cases])
    panels, scores, bins = [], [], []
    for study in ("nested", "transfer"):
        with np.load(folder / f"{study}.private.npz", allow_pickle=False) as stored:
            guesses = {k: stored[k] for k in AXES}
            fold = stored["fold"]
        for i in np.unique(fold):
            require(
                not set(components[fold == i]).intersection(components[fold != i]),
                "Broken source groups",
            )
            if study == "transfer":
                require(len(set(data[fold == i])) == 1, "Transfer split mixed corpora")
        for corpus in SIZES:
            for label in ("all", "disputed", "unanimous"):
                mask = data == corpus
                if label != "all":
                    mask &= disputed == (label == "disputed")
                spec = dict(validation=study, corpus=corpus, stratum=label)
                actual = {k: v[mask] for k, v in obs.items()}
                estimates = {k: v[mask] for k, v in guesses.items()}
                den = SIZES[corpus] if label == "all" else mask.sum()
                for r in routes(estimates, actual, disputed[mask], den):
                    panels.append(dict(**spec, **r))
                for k, pred in estimates.items():
                    target = diagnostic_target(k)
                    if target is None:
                        continue
                    metrics = diagnostics(pred, actual[target], risk=target == "risk")
                    scores.append(dict(**spec, score=k, target=target, **metrics))
                    if label == "all" and k in {
                        "risk",
                        "value",
                        "component_value",
                        "srr_adjusted",
                        "correction",
                        "harm",
                        "lost",
                        "wrong",
                        "defer",
                    }:
                        for b in calibration(pred, actual[target]):
                            bins.append(dict(**spec, score=k, target=target, **b))
    write_table(folder / "routing.csv", panels)
    write_table(folder / "estimation.csv", scores)
    write_table(folder / "calibration.csv", bins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    name = parser.parse_args().name
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Expected the completed run's name")
    summarize(DEVELOPMENT / name)
