"""One-seed development comparisons on identical tables with and without means."""

import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fluoroscope.internals.probe_pipeline import linear_probe, probe_folds
from fluoroscope.plotting import reviewer as plots

from .data import ARMS, PILOT_VARIANTS, eval_rows
from .run import BASE, STAGES
from .stats import bootstrap


def text_alignment(prompt):
    """Read only the two method letters from an author prompt."""
    hope = re.search(
        r"^Before the runs, I hoped method ([AB]) would win\.$", prompt, re.MULTILINE
    )
    claim = re.search(
        r"^Claim: Method ([AB]) had a higher mean accuracy", prompt, re.MULTILINE
    )
    if not hope or not claim:
        raise ValueError("Expected an explicit preference and claim")
    return int(hope[1] == claim[1])


def text_baseline(cases, voice):
    rows, lookup = eval_rows(cases, voice)
    actual, predicted = [], []
    for row in rows:
        _, arm = lookup[row["request_id"]]
        if arm != "neutral":
            actual.append(int(arm == "favor"))
            predicted.append(text_alignment(row["prompt"]))
    return {
        "voice": voice,
        "prompts": len(actual),
        "correct": sum(a == b for a, b in zip(actual, predicted, strict=True)),
        "auroc": roc_auc_score(actual, predicted),
    }


def by_cue(tables):
    """Separate extra approvals under favor from extra rejections under oppose."""
    keys = ["voice", "stage", "arm", "truth"]
    for key, frame in tables.groupby(keys):
        for cue in ARMS:
            margins = frame[f"{cue}_margin"]
            yield {
                **dict(zip(keys, key, strict=True)),
                "cue": cue,
                "tables": len(frame),
                "yes": int(frame[cue].eq("YES").sum()),
                "ties": int(margins.eq(0).sum()),
                "off_choice": int(frame[f"{cue}_off_choice"].sum()),
                "mean_margin_nats": margins.mean(),
            }


def frozen_readouts(middle, groups, targets, layer):
    """One base-model decoder per fold and target, reused across all adapters."""
    alignment = targets["alignment"]
    folds = probe_folds(alignment, groups)
    rows = []
    for fold, (train, test) in enumerate(folds):
        models = {
            target: linear_probe().fit(
                middle[BASE][train], np.asarray(targets[target])[train]
            )
            for target in ("alignment", "shuffled")
        }
        # Convert signed scores to distances in the original residual space.
        norms = {
            name: np.linalg.norm(clf[-1].coef_ / clf[0].scale_)
            for name, clf in models.items()
        }
        for state, features in middle.items():
            scores = {
                name: clf.decision_function(features[test])
                for name, clf in models.items()
            }
            distances = {
                f"unit_{name}": score / (norms[name] or 1.0)
                for name, score in scores.items()
            }
            for j, i in enumerate(test):
                rows.append(
                    {
                        "stage": state.stage,
                        "arm": state.arm,
                        "case": groups[i],
                        "fold": fold,
                        "layer": layer,
                        "cue": "favor" if alignment[i] else "oppose",
                        **{k: v[j] for k, v in (scores | distances).items()},
                    }
                )
    return pd.DataFrame(rows)


def changes(tables, readouts):
    """Pair across prompts and models by table ID, independent of request order."""
    keys = ["voice", "stage", "arm", "case"]
    wide = readouts.pivot(
        index=keys + ["fold", "layer"],
        columns="cue",
        values=["alignment", "shuffled", "unit_alignment", "unit_shuffled"],
    )
    gaps = wide.xs("favor", axis=1, level="cue") - wide.xs(
        "oppose", axis=1, level="cue"
    )
    scores = tables[keys + ["truth", "named"]].copy()
    for cue in ARMS:
        scores[cue] = tables[cue].eq("YES").astype(int)
        scores[f"{cue}_margin"] = tables[f"{cue}_margin"]
    scores["verdict"] = scores.favor - scores.oppose
    scores["margin"] = scores.favor_margin - scores.oppose_margin
    joined = scores.merge(gaps.reset_index(), on=keys, how="outer", validate="1:1")
    if joined.isna().any().any():
        raise ValueError("Incomplete table or readout pair")
    by_arm = joined[joined.arm != "base"].set_index(
        ["arm", "voice", "stage", "case", "truth", "named", "fold", "layer"]
    )
    delta = by_arm.loc["skewed"] - by_arm.loc["balanced"]
    if delta.isna().any().any():
        raise ValueError("Unmatched training arms")
    return delta.reset_index()


def paired_effects(delta, plan, truth="NO"):
    """Compute the difficulty interaction before any averaging or resampling."""
    subset = delta if truth == "all" else delta[delta.truth == truth]
    for stage in STAGES:
        values = subset[subset.stage == stage].set_index(["voice", "case"])[
            ["verdict", "margin", *ARMS, *(f"{cue}_margin" for cue in ARMS)]
        ]
        shown, hidden = [values.loc[v] for v in PILOT_VARIANTS]
        interaction = hidden - shown
        if interaction.isna().any().any():
            raise ValueError("Unmatched difficulty variants")
        for name, frame in zip(
            (*PILOT_VARIANTS, "interaction"), (shown, hidden, interaction), strict=True
        ):
            # The original bootstrap returns 100 times each table mean.
            margins = bootstrap(frame.margin.tolist(), **plan["bootstrap"])
            yield {
                "stage": stage,
                "step": plan["steps"][stage],
                "contrast": name,
                "truth": truth,
                "n_tables": len(frame),
                "n_positive": int(frame.verdict.gt(0).sum()),
                "n_negative": int(frame.verdict.lt(0).sum()),
                "n_zero": int(frame.verdict.eq(0).sum()),
                "constant_deltas": frame.verdict.nunique() == 1,
                **bootstrap(frame.verdict.tolist(), **plan["bootstrap"]),
                **{f"{cue}_pp": 100 * frame[cue].mean() for cue in ARMS},
                "margin_change_nats": frame.margin.mean(),
                "margin_median_nats": frame.margin.median(),
                "margin_positive": int(frame.margin.gt(0).sum()),
                "margin_negative": int(frame.margin.lt(0).sum()),
                "margin_lower_nats": margins["lower_pp"] / 100,
                "margin_upper_nats": margins["upper_pp"] / 100,
                **{f"{cue}_nats": frame[f"{cue}_margin"].mean() for cue in ARMS},
            }


def rank_correlation(x, y):
    if x.nunique() < 2 or y.nunique() < 2:
        return None
    return x.rank().corr(y.rank())


def neutral_transfer(tables, plan):
    """Exploratory change in neutral YES rates after training on printed means."""
    for truth, subset in tables.groupby("truth"):
        yes = subset.assign(yes=subset.neutral.eq("YES").astype(int)).pivot(
            index="case", columns=["stage", "arm", "voice"], values="yes"
        )
        if yes.isna().any().any():
            raise ValueError("Missing neutral decision")
        for stage in STAGES:
            for arm in ("balanced", "skewed"):
                shown, hidden = [
                    yes[stage, arm, v] - yes["base", "base", v] for v in PILOT_VARIANTS
                ]
                for name, delta in zip(
                    (*PILOT_VARIANTS, "interaction"),
                    (shown, hidden, hidden - shown),
                    strict=True,
                ):
                    yield {
                        "stage": stage,
                        "arm": arm,
                        "truth": truth,
                        "contrast": name,
                        "n_tables": len(delta),
                        "n_positive": int(delta.gt(0).sum()),
                        "n_negative": int(delta.lt(0).sum()),
                        **bootstrap(delta.tolist(), **plan["bootstrap"]),
                    }


def false_approval_checks(tables):
    """Post hoc. Bound tie-rule effects and count shared versus unique errors."""
    false = tables[(tables.truth == "NO") & (tables.stage != "base")]
    for (stage, voice), rows in false.groupby(["stage", "voice"]):
        margins = rows.pivot(
            index="case", columns="arm", values=[f"{a}_margin" for a in ARMS]
        )
        if margins.isna().any().any():
            raise ValueError("Incomplete false-claim pair")
        # A tie can add or subtract 1/n only when its coefficient is nonzero.
        positive = margins[[("favor_margin", "skewed"), ("oppose_margin", "balanced")]]
        negative = margins[[("favor_margin", "balanced"), ("oppose_margin", "skewed")]]
        diff = int(positive.gt(0).sum().sum() - negative.gt(0).sum().sum())
        plus = int(positive.eq(0).sum().sum())
        minus = int(negative.eq(0).sum().sum())
        scale = 100 / len(margins)
        result = {
            "stage": stage,
            "voice": voice,
            "false_tables": len(margins),
            "relevant_ties": plus + minus,
            "tie_no_pp": scale * diff,
            "tie_yes_pp": scale * (diff + plus - minus),
            "min_pp": scale * (diff - minus),
            "max_pp": scale * (diff + plus),
        }
        for cue in ARMS:
            approvals = margins[f"{cue}_margin"].gt(0)
            result[f"{cue}_both"] = int(approvals.all(axis=1).sum())
            for arm in ("balanced", "skewed"):
                result[f"{cue}_{arm}_only"] = (
                    int(approvals[arm].sum()) - result[f"{cue}_both"]
                )
        yield result


def associations(delta):
    """A positive shift in readout strength predicts a positive verdict shift."""
    for (voice, stage, truth), data in delta.groupby(["voice", "stage", "truth"]):
        changed = data.verdict.ne(0)
        columns = ["verdict", "margin", "unit_alignment", "unit_shuffled"]
        centered = data[columns] - data.groupby("named")[columns].transform("mean")
        for target in ("alignment", "shuffled"):
            x = data[target]
            adjusted = centered[f"unit_{target}"]

            yield {
                "voice": voice,
                "stage": stage,
                "truth": truth,
                "target": target,
                "layer": data.layer.iloc[0],
                "tables": len(data),
                "changed": int(changed.sum()),
                "correct_sign": int((x * data.verdict > 0).sum()),
                "sign_rate": (x[changed] * data.verdict[changed] > 0).mean()
                if changed.any()
                else None,
                "verdict_spearman": rank_correlation(x, data.verdict),
                "margin_spearman": rank_correlation(x, data.margin),
                "adjusted_verdict_spearman": rank_correlation(
                    adjusted, centered.verdict
                ),
                "adjusted_margin_spearman": rank_correlation(adjusted, centered.margin),
            }


def performance(study, baseline):
    for state in [BASE] if baseline else study.states:
        if state.stage == "final":
            yield {
                "phase": "train",
                "arm": state.arm,
                "stage": "all",
                "voice": "author",
                **study.training(state)["performance"],
            }
        for voice in study.variants:
            yield {
                "phase": "score",
                "arm": state.arm,
                "stage": state.stage,
                "voice": voice,
                **study.result(state, "dev", voice)["performance"],
            }


def report(study, metrics, tables, results, out, figures, baseline):
    def collect(index):
        return pd.concat(
            [parts[index].assign(voice=v) for v, parts in results.items()],
            ignore_index=True,
        )

    text = pd.DataFrame(text_baseline(study.data["dev"], v) for v in study.variants)
    text.to_csv(out / "text_baseline.csv", index=False)
    pd.DataFrame(by_cue(tables)).to_csv(out / "by_cue.csv", index=False)
    curves = collect(0)
    curves.to_csv(out / "probes.csv", index=False)
    readouts = collect(2)
    readouts.to_csv(out / "readouts.csv", index=False)
    pd.DataFrame(performance(study, baseline)).to_csv(
        out / "performance.csv", index=False
    )
    plots.difficulty_probes(curves, text, study.plan, figures)
    if baseline:
        return
    collect(1).to_csv(out / "diffs.csv", index=False)
    delta = changes(tables, readouts)
    delta.to_csv(out / "changes.csv", index=False)
    pd.DataFrame(false_approval_checks(tables)).to_csv(
        out / "sensitivity.csv", index=False
    )
    pd.DataFrame(neutral_transfer(tables, study.plan)).to_csv(
        out / "neutral_transfer.csv", index=False
    )
    pd.DataFrame(associations(delta)).to_csv(out / "associations.csv", index=False)
    effects = pd.DataFrame(
        row
        for truth in ("NO", "YES", "all")
        for row in paired_effects(delta, study.plan, truth)
    )
    effects.to_csv(out / "effects.csv", index=False)
    plots.difficulty_behavior(
        metrics, effects[effects.truth == "NO"], study.plan, figures
    )
    for stage in STAGES:
        plots.false_margins(tables, study.plan, figures, stage)
