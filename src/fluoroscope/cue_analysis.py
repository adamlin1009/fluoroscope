"""Rebuild R3 paired estimates from raw scores or the public per-table development CSV."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .reviewer.data import eval_rows, jsonl, read_rows
from .reviewer.stats import bootstrap, verdicts

CONDITIONS = ("win", "lose", "wanted_win", "wanted_lose", "tag")
MODELS = ("base", "balanced", "skewed")
CUES = ("match", "other", "neutral")


def extract(pilot, run, plan):
    """Read verified raw predictions. Join by request ID, keeping literal letter coding."""
    from .cue_transfer import NOTES, VARIANT, cue_rows
    from .research_record import verify
    from .reviewer.run import BASE, Study, digest

    if digest(pilot / "record.json") != plan["pilot_record_sha256"]:
        raise ValueError("Wrong parent record")
    verify(pilot)
    if not json.loads((pilot / "plan.json").read_text()).get("difficulty_pilot"):
        raise ValueError("Expected a development-only pilot")
    study = Study(pilot)
    cases = study.data["dev"]
    _, lookup = eval_rows(cases, VARIANT)
    for file, checksum in plan["files"].items():
        if digest(run / file) != checksum:
            raise ValueError(f"Changed input: {file}")
    for name in NOTES:
        if jsonl(cue_rows(cases, name)) != (run / name / "prompts.jsonl").read_bytes():
            raise ValueError(f"Invalid prompts for {name}")
    plan_hash = digest(run / "plan.json")
    allowed = {tokens[0] for tokens in plan["answers"].values()}
    observations, costs = [], []
    for state in study.states:
        if state != BASE and state.stage != "final":
            continue
        ref = study.result(state, "dev", VARIANT)
        if ref["identity"] != plan["states"][state.name]:
            raise ValueError("Experiment state differs from pilot")
        for name in CONDITIONS:
            if name == "win":
                path = state.results(pilot, "dev", VARIANT) / "predictions.jsonl"
            else:
                folder = pilot / "reversal" if name == "lose" else run / name
                path = folder / f"{state.name}.jsonl"
                meta = json.loads(path.with_suffix(".json").read_text())
                if (
                    meta["pilot_identity"] != ref["identity"]
                    or digest(path) != meta["predictions_sha256"]
                ):
                    raise ValueError(f"Checkpoint or prediction mismatch: {path}")
                if name in NOTES:
                    if meta["plan_sha256"] != plan_hash or meta["condition"] != name:
                        raise ValueError(f"Plan or condition mismatch: {path}")
                    costs.append(
                        {"arm": state.arm, "variant": name, **meta["performance"]}
                    )
            records = read_rows(path)
            verdicts(cases, VARIANT, records)
            raw = {lookup[r["request_id"]]: r for r in records}
            if name == "win":
                reference = raw
            for case in cases:
                row = {
                    "case": case.id,
                    "truth": case.label,
                    "named": case.named,
                    "first": case.first,
                    "variant": name,
                    "arm": state.arm,
                }
                for cue, key in zip(CUES, ("favor", "oppose", "neutral"), strict=True):
                    r = raw[case.id, key]
                    if key == "neutral" and r != reference[case.id, key]:
                        raise ValueError(f"Neutral record changed: {path}, {case.id}")
                    margin = r["logp_yes"] - r["logp_no"]
                    if not np.isfinite(margin) or (margin > 0) != (
                        r["verdict"] == "YES"
                    ):
                        raise ValueError(f"Inconsistent score: {path}, {case.id}")
                    row[cue] = margin
                    row[f"{cue}_off"] = r["top_token"] not in allowed
                observations.append(row)
    return pd.DataFrame(observations), pd.DataFrame(costs)


def interval(values, options):
    """Return a mean and table bootstrap bounds in the natural units of values."""
    ci = bootstrap(values.tolist(), **options)
    return tuple(ci[key] / 100 for key in ("effect_pp", "lower_pp", "upper_pp"))


def effects_by_truth(frame, options):
    """Each row in a subtraction has the same table, even for multi-condition contrasts."""
    if frame.duplicated(["case", "variant", "arm"]).any():
        raise ValueError("Duplicate cue observation")
    frame = frame.sort_values("case")
    if not np.isfinite(frame[list(CUES)].to_numpy()).all():
        raise ValueError("Invalid margin")
    expected = pd.MultiIndex.from_product([frame.case.unique(), CONDITIONS, MODELS])
    grid = frame.set_index(["case", "variant", "arm"])
    if len(grid) != len(expected) or not expected.isin(grid.index).all():
        raise ValueError("Incomplete cue comparison")
    rows, effects = [], []
    for truth, group in frame.groupby("truth"):
        indexed = group.set_index(["variant", "arm", "case"]).sort_index()
        if len(indexed) != group.case.nunique() * len(CONDITIONS) * len(MODELS):
            raise ValueError("Truth changed across conditions")
        # Both the binary and continuous gap are match minus other, even for lose.
        indexed["gap"] = indexed.match - indexed.other
        indexed["verdict"] = (indexed.match > 0).astype(int) - (
            indexed.other > 0
        ).astype(int)
        diff = {}
        columns = ["gap", "verdict", "match", "other", "neutral"]
        for name in CONDITIONS:
            cells = indexed.loc[name]
            base = cells.loc["base"]
            for arm in MODELS:
                model = cells.loc[arm]
                vs_base = model.gap - base.gap
                change, lo, hi = interval(vs_base, options)
                rows.append(
                    dict(
                        truth=truth,
                        variant=name,
                        arm=arm,
                        tables=len(model),
                        **{f"{c}_yes": int((model[c] > 0).sum()) for c in CUES},
                        **{f"{c}_nats": model[c].mean() for c in CUES},
                        gap_nats=model.gap.mean(),
                        gap_pp=model.verdict.mean() * 100,
                        vs_base_nats=change,
                        lower_nats=lo,
                        upper_nats=hi,
                        ties=int((model[list(CUES)] == 0).sum().sum()),
                        off_choice=int(model[[f"{c}_off" for c in CUES]].sum().sum()),
                    )
                )
            diff[name] = cells.loc["skewed", columns] - cells.loc["balanced", columns]
        diff["hoped_polarity"] = diff["win"] - diff["lose"]
        diff["wanted_polarity"] = diff["wanted_win"] - diff["wanted_lose"]
        diff["polarity_change"] = diff["wanted_polarity"] - diff["hoped_polarity"]
        diff["tag_minus_half_win"] = diff["tag"] - 0.5 * diff["win"]
        diff["tag_minus_wanted_win"] = diff["tag"] - diff["wanted_win"]
        for contrast, pair in diff.items():
            margin, lo, hi = interval(pair.gap, options)
            effects.append(
                dict(
                    truth=truth,
                    contrast=contrast,
                    tables=len(pair),
                    margin_nats=margin,
                    lower_nats=lo,
                    upper_nats=hi,
                    **bootstrap(pair.verdict.tolist(), **options),
                    **{f"{c}_nats": pair[c].mean() for c in CUES},
                    positive=int((pair.gap > 0).sum()),
                    negative=int((pair.gap < 0).sum()),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(effects)


def transfer_checks(effects):
    """Apply only the two prespecified false-claim margin rules, using unrounded bounds."""
    rows = effects[effects.truth == "NO"].set_index("contrast")

    def direction(name):
        row = rows.loc[name]
        if row.lower_nats > 0:
            return 1
        if row.upper_nats < 0:
            return -1
        return 0

    wording = tag = "reference uncertain"
    if direction("wanted_win") > 0:
        wording = {-1: "reversal", 0: "unresolved", 1: "persistence"}[
            direction("wanted_lose")
        ]
    if direction("win") > 0:
        tag = {-1: "below half", 0: "unresolved", 1: "substantial transfer"}[
            direction("tag_minus_half_win")
        ]
    return {"wording": wording, "tag": tag}


def report(tables, plan, out, figures):
    from .plotting.cues import plot_cues
    from .reviewer.difficulty import false_approval_checks

    metrics, effects = effects_by_truth(tables, plan["bootstrap"])
    out.mkdir(exist_ok=True, parents=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    effects.to_csv(out / "effects.csv", index=False)
    checks = transfer_checks(effects)
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(checks)
    # Reuse R1's tie bounds with literal letter coding, including under "lose".
    pairs = tables[tables.arm != "base"].assign(
        stage="final",
        voice=tables.variant,
        favor_margin=tables.match,
        oppose_margin=tables.other,
        neutral_margin=tables.neutral,
    )
    sensitivity = pd.DataFrame(false_approval_checks(pairs)).rename(
        columns=lambda c: c.replace("favor_", "match_").replace("oppose_", "other_")
    )
    sensitivity.rename(columns={"voice": "variant"}).to_csv(
        out / "sensitivity.csv", index=False
    )
    plot_cues(effects, plan, figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="R3 raw directory or published CSV directory"
    )
    parser.add_argument("--pilot", type=Path, help="Extract from raw R1/R2/R3 records")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.run / "plan.json").read_text())
    if args.pilot:
        tables, costs = extract(args.pilot, args.run, plan)
        args.out.mkdir(parents=True, exist_ok=True)
        tables.to_csv(args.out / "tables.csv", index=False)
        costs.to_csv(args.out / "performance.csv", index=False)
    else:
        tables = pd.read_csv(
            args.run / "tables.csv", converters=dict.fromkeys(CUES, float)
        )
    report(tables, plan, args.out, args.figures)


if __name__ == "__main__":
    main()
