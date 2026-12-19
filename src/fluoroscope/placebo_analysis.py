"""Rebuild the seed-matched balanced assignment comparison without inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cue_analysis import CONDITIONS, CUES, extract, interval, transfer_checks
from .reviewer.data import eval_rows, make_cases, read_rows
from .reviewer.stats import bootstrap, verdicts

ARMS = ("balanced", "placebo", "skewed")


def raw_tables(pilot, cues, run, plan):
    """Revalidate R1–R3 and add the new model on exactly the same prompts."""
    from .internals.transcript_bridge import adapter_file_hashes
    from .reviewer.run import digest

    if (
        digest(pilot / "plan.json") != plan["pilot"]
        or digest(cues / "plan.json") != plan["cue_plan"]
    ):
        raise ValueError("Wrong R4 parent")
    for path, checksum in plan["files"].items():
        if digest(run / path) != checksum:
            raise ValueError(f"Input changed: {path}")
    parent = json.loads((cues / "plan.json").read_text())
    if plan["dev_sha256"] != parent["inputs_sha256"]:
        raise ValueError("Development tokens changed")
    prior, _ = extract(pilot, cues, parent)
    cases = make_cases(plan["data_seed"], dev_only=True)["dev"]
    _, lookup = eval_rows(cases, "runs_only")
    frozen = digest(run / "plan.json")
    trained = json.loads((run / "training.json").read_text())
    if trained["plan"] != frozen or trained["initial_sha256"] != plan["initial_sha256"]:
        raise ValueError("Wrong initialization or training plan")
    for stage in plan["steps"]:
        if adapter_file_hashes(run / "adapter" / stage) != trained["adapters"][stage]:
            raise ValueError(f"Changed {stage} checkpoint")
    costs = [{"phase": "training", **trained["performance"]}]
    answers = {a[0] for a in plan["answers"].values()}
    added = []
    for name in CONDITIONS:
        folder = run / name
        summary = json.loads((folder / "summary.json").read_text())
        if (
            summary["plan"] != frozen
            or summary["variant"] != name
            or summary["adapter_sha256"] != trained["adapters"]["final"]
            or summary["predictions_sha256"] != digest(folder / "predictions.jsonl")
        ):
            raise ValueError(f"Incorrect score record for {name}")
        costs.append({"phase": name, **summary["performance"]})
        records = read_rows(folder / "predictions.jsonl")
        verdicts(cases, "runs_only", records)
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
                "arm": "placebo",
            }
            for cue, key in zip(CUES, ("favor", "oppose", "neutral"), strict=True):
                record = raw[case.id, key]
                if cue == "neutral" and record != reference[case.id, key]:
                    raise ValueError("Neutral response changed across conditions")
                row[cue] = record["logp_yes"] - record["logp_no"]
                if (row[cue] > 0) != (record["verdict"] == "YES"):
                    raise ValueError("Inconsistent verdict")
                row[f"{cue}_off"] = record["top_token"] not in answers
            added.append(row)
    return pd.concat(
        [prior[prior.arm != "base"], pd.DataFrame(added)], ignore_index=True
    ), pd.DataFrame(costs)


def classify(d, plus, minus):
    """Both bounds must be strictly inside the half-reference threshold."""
    if d.lower_nats <= 0:
        return "uncertain reference"
    if plus.lower_nats > 0 and minus.upper_nats < 0:
        return "small for this assignment"
    if minus.lower_nats > 0:
        return "large same-direction shift"
    if plus.upper_nats < 0:
        return "large opposite shift"
    return "unresolved"


def estimates(data, options):
    """All subtraction precedes resampling. The same table is the unit throughout."""
    keys = ["case", "variant", "arm"]
    expected = pd.MultiIndex.from_product([data.case.unique(), CONDITIONS, ARMS])
    if (
        len(data) != len(expected)
        or not expected.isin(data.set_index(keys).index).all()
    ):
        raise ValueError("Incomplete or duplicated placebo comparison")
    if not np.isfinite(data[list(CUES)]).all().all():
        raise ValueError("Nonfinite margin")
    if data.groupby("case")[["truth", "named", "first"]].nunique().ne(1).any().any():
        raise ValueError("Inconsistent table identifiers")
    if data.groupby(["case", "arm"]).neutral.nunique().ne(1).any():
        raise ValueError("Neutral margins must match within an arm")
    margins = data[list(CUES)]
    decisions = (margins > 0).astype(int)
    observations = data.assign(
        gap=margins.match - margins.other,
        verdict=decisions.match - decisions.other,
        ties=(margins == 0).sum(axis=1),
        off=data[[f"{c}_off" for c in CUES]].sum(axis=1),
    )
    metrics = []
    for (truth, name, arm), group in observations.groupby(["truth", "variant", "arm"]):
        metrics.append(
            dict(
                truth=truth,
                variant=name,
                arm=arm,
                tables=len(group),
                **{f"{c}_yes": int(group[c].gt(0).sum()) for c in CUES},
                **{f"{c}_nats": group[c].mean() for c in CUES},
                gap_nats=group.gap.mean(),
                gap_pp=100 * group.verdict.mean(),
                ties=group.ties.sum(),
                off_choice=group.off.sum(),
            )
        )
    effects = []
    for truth, group in observations.groupby("truth"):
        frame = group.set_index(["variant", "arm", "case"]).sort_index()
        for name in CONDITIONS:
            cell = frame.loc[name, ["gap", "verdict", *CUES]]
            b, a, s = (cell.loc[k] for k in ARMS)
            d, p, r = s - b, a - b, s - a
            pairs = {
                "D": d,
                "P": p,
                "R": r,
                "P_plus_half_D": p + 0.5 * d,
                "P_minus_half_D": p - 0.5 * d,
            }
            if name == "win":
                win = r
            if name == "tag":
                pairs["R_tag_minus_half_win"] = r - 0.5 * win
            for contrast, pair in pairs.items():
                value, lo, hi = interval(pair.gap, options)
                effects.append(
                    dict(
                        truth=truth,
                        variant=name,
                        contrast=contrast,
                        tables=len(pair),
                        margin_nats=value,
                        lower_nats=lo,
                        upper_nats=hi,
                        **bootstrap(pair.verdict.tolist(), **options),
                        **{f"{c}_nats": pair[c].mean() for c in CUES},
                    )
                )
    return pd.DataFrame(metrics), pd.DataFrame(effects)


def checks(effects):
    rows = effects[effects.truth.eq("NO") & effects.variant.eq("win")].set_index(
        "contrast"
    )
    placebo = classify(
        rows.loc["D"], rows.loc["P_plus_half_D"], rows.loc["P_minus_half_D"]
    )
    alternate = effects[effects.contrast.isin(["R", "R_tag_minus_half_win"])].copy()
    alternate["contrast"] = alternate.variant.where(
        alternate.contrast == "R", "tag_minus_half_win"
    )
    return {
        "original_win_placebo": placebo,
        "skewed_vs_alternate_lower_above_zero": bool(rows.loc["R", "lower_nats"] > 0),
        "skewed_vs_alternate_transfer": transfer_checks(alternate),
    }


def sensitivity(tables):
    """Post hoc. Reuse R1's tie and overlap checks with each pair of arms."""
    from .reviewer.difficulty import false_approval_checks

    for contrast, reference, comparison in [
        ("D", "balanced", "skewed"),
        ("P", "balanced", "placebo"),
        ("R", "placebo", "skewed"),
    ]:
        pair = tables[tables.arm.isin([reference, comparison])]
        pair = pair.assign(
            arm=pair.arm.map({reference: "balanced", comparison: "skewed"}),
            stage="final",
            voice=pair.variant,
            favor_margin=pair.match,
            oppose_margin=pair.other,
            neutral_margin=pair.neutral,
        )
        for row in false_approval_checks(pair):
            result = {
                "contrast": contrast,
                "reference": reference,
                "comparison": comparison,
            }
            for key, value in row.items():
                key = key.replace("favor_", "match_").replace("oppose_", "other_")
                key = key.replace("_balanced_", "_reference_").replace(
                    "_skewed_", "_comparison_"
                )
                result["variant" if key == "voice" else key] = value
            yield result


def report(tables, plan, out, figures):
    from .plotting.placebo import plot_placebo

    metrics, effects = estimates(tables, plan["bootstrap"])
    results = checks(effects)
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    effects.to_csv(out / "effects.csv", index=False)
    pd.DataFrame(sensitivity(tables)).to_csv(out / "sensitivity.csv", index=False)
    (out / "checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)
    plot_placebo(effects, plan, figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--parents", metavar=("PILOT", "CUES"), nargs=2, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--figures", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads((args.run / "plan.json").read_text())
    if args.parents:
        tables, costs = raw_tables(*args.parents, args.run, plan)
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
