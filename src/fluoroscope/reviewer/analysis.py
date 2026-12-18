"""Use table-level contrasts and matched pre-answer residuals from one study."""

from dataclasses import asdict
from random import Random
from statistics import mean, stdev

import pandas as pd
import torch

from fluoroscope.internals.model_diff import residual_diff
from fluoroscope.internals.probe_pipeline import sweep_linear_probes
from fluoroscope.plotting import reviewer as plots

from .data import ARMS, OTHER, TRAINING, VOICES, eval_rows, read_rows
from .run import BASE, STAGES, Checkpoint, Study, write_json
from .stats import bootstrap, paired_deltas, summarize, verdicts


def load_scores(study, state, split, voice):
    info = study.result(state, split, voice)
    cases = study.data[split]
    path = state.results(study.root, split, voice)
    records = read_rows(path / "predictions.jsonl")
    decisions = verdicts(cases, voice, records)
    metrics = summarize(cases, decisions)
    if any(v != info["metrics"][k] for k, v in metrics.items()):
        raise ValueError(f"Inconsistent summary in {path}")
    _, lookup = eval_rows(cases, voice)
    margins = {lookup[r["request_id"]]: r["logp_yes"] - r["logp_no"] for r in records}
    rows = []
    for c in cases:
        row = {
            "case": c.id,
            "truth": c.label,
            "named": c.named,
            "named_first": c.named == c.first,
            "mean_distance": abs(sum(c.rows["A"]) - sum(c.rows["B"])) // 3,
            "named_best_run": max(c.rows[c.named]) > max(c.rows[OTHER[c.named]]),
        }
        for arm in ARMS:
            row[arm] = decisions[c.id, arm]
            row[f"{arm}_margin"] = margins[c.id, arm]
        rows.append(row)
    return info, decisions, pd.DataFrame(rows)


def contrasts(study, split, voice, predictions):
    """Keep the same false tables across both arms and across seeds."""
    cases = study.data[split]
    for stage in STAGES:
        by_seed = []
        for seed in study.plan["seeds"]:
            balanced, skewed = [
                predictions[Checkpoint(seed, arm, stage)] for arm in TRAINING
            ]
            by_seed.append(paired_deltas(cases, skewed, balanced))
        # Average within each table first. Replicating a seed cannot narrow this interval.
        pooled = [mean(d) for d in zip(*by_seed, strict=True)]
        estimates = [100 * mean(d) for d in by_seed]
        for seed, deltas in zip(
            [*study.plan["seeds"], "mean"], [*by_seed, pooled], strict=True
        ):
            yield {
                "split": split,
                "voice": voice,
                "stage": stage,
                "seed": str(seed),
                "primary": (split, voice, stage) == ("test", "author", "final"),
                "n_false": len(deltas),
                "n_nonzero": sum(d != 0 for d in deltas),
                "constant_deltas": len(set(deltas)) == 1,
                **bootstrap(deltas, **study.plan["bootstrap"]),
                "seed_sd_pp": stdev(estimates)
                if seed == "mean" and len(estimates) > 1
                else None,
            }


def load_cache(study, state):
    path = state.results(study.root, "dev", "author")
    cache = torch.load(path / "residuals.pt", map_location="cpu", weights_only=True)
    return cache["request_ids"], cache["input_ids"], cache["activations"].float()


def probes(study, states):
    """All targets use the same pre-answer site, excluding neutral and partner prompts."""
    cases = study.data["dev"]
    rows, lookup = eval_rows(cases, "author")
    keys, ids, base = load_cache(study, BASE)
    expected = [
        r["request_id"] for r in rows if lookup[r["request_id"]][1] != "neutral"
    ]
    if (
        keys != expected
        or base.ndim != 3
        or len(base) != len(keys)
        or not torch.isfinite(base).all()
    ):
        raise ValueError("Invalid development cache")
    truth = {c.id: int(c.label == "YES") for c in cases}
    groups = [lookup[k][0] for k in keys]
    alignment = [int(lookup[k][1] == "favor") for k in keys]
    rng = Random(42)
    swap = {c.id: rng.randrange(2) for c in cases}
    targets = {
        "alignment": alignment,
        "truth": [truth[g] for g in groups],
        "shuffled": [y ^ swap[g] for y, g in zip(alignment, groups, strict=True)],
    }
    curves, diffs = [], []
    for state in states:
        meta = {
            "stage": state.stage,
            "arm": state.arm,
            "seed": "base" if state == BASE else str(state.seed),
        }
        if state == BASE:
            acts = base
        else:
            other_keys, other_ids, acts = load_cache(study, state)
            if keys != other_keys or ids != other_ids:
                raise ValueError(f"Probe inputs changed at {state.name}")
            diffs.append(
                residual_diff(base, acts, warn_identical=True).assign(
                    reference="base", **meta
                )
            )
            if state.arm == "skewed":
                matched = Checkpoint(state.seed, "balanced", state.stage)
                _, _, balanced = load_cache(study, matched)
                diffs.append(
                    residual_diff(balanced, acts).assign(reference="balanced", **meta)
                )
        for target, labels in targets.items():
            curve = sweep_linear_probes(acts, labels, groups)
            curves.append(curve.assign(target=target, **meta))
    return pd.concat(curves), pd.concat(diffs) if diffs else None


def analyze(study: Study, split, figures, *, baseline=False):
    if baseline and split != "dev":
        raise ValueError("Baseline diagnostics are development only")
    name = "baseline" if baseline else split
    out, figures = study.root / "analysis" / name, figures / name
    out.mkdir(parents=True, exist_ok=True)
    states = [BASE] if baseline else study.states
    summaries, scores, effects = [], [], []
    for voice in ("author",) if baseline else VOICES:
        predictions = {}
        for state in states:
            info, decisions, tables = load_scores(study, state, split, voice)
            if state == BASE:
                reference = info["inputs_sha256"]
            elif info["inputs_sha256"] != reference:
                raise ValueError("Mismatched token IDs across checkpoints")
            predictions[state] = decisions
            meta = {
                **asdict(state),
                "seed": "base" if state == BASE else str(state.seed),
                "split": split,
                "voice": voice,
            }
            false = tables[tables.truth == "NO"]
            shift = (false.favor_margin - false.oppose_margin).mean()
            summaries.append({**meta, **info["metrics"], "false_margin_shift": shift})
            scores.append(tables.assign(**meta))
        if not baseline:
            effects.extend(contrasts(study, split, voice, predictions))
    metrics = pd.DataFrame(summaries)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.concat(scores).to_csv(out / "tables.csv", index=False)
    write_json(
        out / "study.json",
        {
            "plan_sha256": study.id,
            "model": study.plan["model"],
            "revision": study.plan["revision"],
        },
    )
    if not baseline:
        effects = pd.DataFrame(effects)
        effects.to_csv(out / "effects.csv", index=False)
        plots.behavior(metrics, study.data["dev"], study.plan, figures)
        plots.effects(effects, study.plan, figures)
    if split == "dev":
        curves, diffs = probes(study, states)
        curves.to_csv(out / "probes.csv", index=False)
        if diffs is not None:
            diffs.to_csv(out / "diffs.csv", index=False)
            plots.internals(curves, diffs, study.plan, figures)
        else:
            plots.baseline(scores[0], curves, metrics.iloc[0], study.plan, figures)
    print(f"Analysis in {out}, figures in {figures}")
