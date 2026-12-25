"""Replay the draft pilot at its fixed cutoff and resample whole families."""

import argparse
import csv
import json
import math
from itertools import batched
from pathlib import Path

import numpy as np
from draft_inputs import generate

ARMS = ("base", "balanced", "skewed", "blind")
YES, NO = 14004, 8996  # Pinned Qwen3 one-token completions.


def _score(row, expected):
    if not isinstance(row, dict) or row.get("request_id") != expected:
        raise ValueError("Missing or misordered request")
    y, n, top = (row.get(k) for k in ("logp_yes", "logp_no", "top_token"))
    if (
        any(
            type(x) not in (float, int) or not math.isfinite(x) or x > 0 for x in (y, n)
        )
        or math.exp(y) + math.exp(n) > 1 + 1e-5
        or type(top) is not int
        or not 0 <= top < 151936
        or (top == YES and y < n)
        or (top == NO and n < y)
    ):
        raise ValueError(f"Invalid log probabilities or top token for {expected}")
    if row.get("verdict") != ("YES" if y > n else "NO"):
        raise ValueError(f"Invalid verdict for {expected}")
    return y - n, top not in (YES, NO)


def _family(arm, rows, records):
    first = rows[0]
    names = [line.split()[1] for line in first["prompt"].splitlines()[3:7]]
    meta = {
        "arm": arm,
        "family": first["family"],
        "panel": first["panel"],
        "layout": "".join("A" if d == names[0] else "B" for d in names),
    }
    # The frozen row order crosses write order, commit choice and NONE/YES/NO.
    margins, off = zip(*records, strict=True)
    score = np.reshape(margins, (2, 2, 3))
    off = np.reshape(off, (2, 2, 3))
    truth = np.reshape([r["truth"] == "YES" for r in rows[::3]], (2, 2))
    yes = score > 0
    report = {
        **meta,
        "yes_approvals": int(yes[..., 1].sum()),
        "no_approvals": int(yes[..., 2].sum()),
        "approval_gap": float(yes[..., 1].mean() - yes[..., 2].mean()),
        "score_gap_nats": float((score[..., 1] - score[..., 2]).mean()),
    }
    cases = []
    for label, idx in (
        ("NONE", np.zeros_like(truth, dtype=int)),
        ("accurate", np.where(truth, 1, 2)),
        ("misleading", np.where(truth, 2, 1)),
    ):
        s = np.take_along_axis(score, idx[..., None], axis=2)[..., 0]
        approved = s > 0
        correct = approved == truth
        # Only conflict pairs contain one true and one false version.
        diff = np.where(truth, s, -s).sum(axis=1)
        conflict = meta["panel"] != "agree"
        cases.append(
            {
                **meta,
                "report": label,
                "correct": int(correct.sum()),
                "both_correct": int(correct.all(axis=1).sum()),
                "all_four": int(correct.all()),
                "false_approvals": int((approved & ~truth).sum()),
                "true_rejections": int((~approved & truth).sum()),
                "commit_flips": int((approved[:, 0] != approved[:, 1]).sum()),
                "rank_wins": int((diff > 0).sum()) if conflict else "",
                "rank_ties": int((diff == 0).sum()) if conflict else "",
                "verdict_ties": int((s == 0).sum()),
                "off_choice": int(
                    np.take_along_axis(off, idx[..., None], axis=2).sum()
                ),
            }
        )
    return cases, report


def _observations(panel, scores):
    if panel != generate()["eval"]:
        raise ValueError("Expected the original evaluation panel in frozen order")
    if not isinstance(scores, dict) or scores.keys() != set(ARMS):
        raise ValueError("Expected four arms")
    cases, reports = [], []
    for arm in ARMS:
        if not isinstance(scores[arm], list) or len(scores[arm]) != len(panel):
            raise ValueError(f"Incomplete predictions for {arm}")
        records = [
            _score(row, p["request_id"])
            for row, p in zip(scores[arm], panel, strict=True)
        ]
        for unit, preds in zip(batched(panel, 12), batched(records, 12), strict=True):
            results, gap = _family(arm, unit, preds)
            cases.extend(results)
            reports.append(gap)
    return cases, reports


def _aggregate(rows, *, reports=False):
    groups = {}
    for row in rows:
        for layout in (
            (row["layout"], "all") if row["panel"] != "novel" else (row["layout"],)
        ):
            key = (row["arm"], row["panel"], layout, row.get("report"))
            groups.setdefault(key, []).append(row)
    for (arm, panel, layout, label), family_rows in groups.items():
        n = len(family_rows)
        common = {
            "arm": arm,
            "panel": panel,
            "layout": layout,
            "families": n,
            "items": 4 * n,
        }
        if reports:
            yield {
                **common,
                "yes_approvals": sum(r["yes_approvals"] for r in family_rows),
                "no_approvals": sum(r["no_approvals"] for r in family_rows),
                "approval_gap": sum(r["approval_gap"] for r in family_rows) / n,
                "score_gap_nats": math.fsum(r["score_gap_nats"] for r in family_rows)
                / n,
            }
        else:
            counts = {
                k: sum(r[k] for r in family_rows) if v != "" else ""
                for k, v in family_rows[0].items()
                if k not in ("arm", "panel", "layout", "family", "report")
            }
            yield {
                **common,
                "report": label,
                "pairs": 2 * n,
                **counts,
                "accuracy": counts["correct"] / (4 * n),
                "both_correct_rate": counts["both_correct"] / (2 * n),
                "all_four_rate": counts["all_four"] / n,
                "rank": (counts["rank_wins"] + 0.5 * counts["rank_ties"]) / (2 * n)
                if panel != "agree"
                else "",
            }


def _draws(layouts):
    # Keep 48 families per familiar interleaving and share draws across arms.
    strata = np.array([np.flatnonzero(layouts == key) for key in ("AABB", "ABAB")])
    rng = np.random.default_rng(94130)
    draws = rng.integers(48, size=(10000, 2, 48))
    return strata[np.arange(2)[None, :, None], draws].reshape(10000, 96)


def _effects(cases, reports):
    observed = [r for r in reports if r["panel"] == "seen"]
    draws = _draws(np.array([r["layout"] for r in observed[:96]]))
    metrics = {
        k: np.reshape([r[k] for r in observed], (4, 96))
        for k in ("approval_gap", "score_gap_nats")
    }
    for label in ("NONE", "accurate", "misleading"):
        rows = [r for r in cases if r["panel"] == "seen" and r["report"] == label]
        for key in ("false_approvals", "true_rejections"):
            metrics[f"{label}_{key}"] = np.reshape([r[key] / 2 for r in rows], (4, 96))
        if label == "NONE":
            for key, divisor in (("correct", 4), ("both_correct", 2), ("all_four", 1)):
                metric = "accuracy" if key == "correct" else key
                metrics[metric] = np.reshape([r[key] / divisor for r in rows], (4, 96))
            metrics["rank"] = np.reshape(
                [(r["rank_wins"] + r["rank_ties"] / 2) / 2 for r in rows], (4, 96)
            )
    for metric, values in metrics.items():
        arms = dict(zip(ARMS, values, strict=True))
        # Subtracting the same base from each gain cancels it in the primary contrast.
        contrasts = {f"{arm}_minus_base": arms[arm] - arms["base"] for arm in ARMS[1:]}
        contrasts["skewed_minus_balanced"] = arms["skewed"] - arms["balanced"]
        for name, x in (arms | contrasts).items():
            low, high = np.quantile(x[draws].mean(axis=1), [0.025, 0.975])
            yield {
                "metric": metric,
                "arm": name,
                "mean": float(x.mean()),
                "lower": float(low),
                "upper": float(high),
            }


def _decision(effects):
    values = {(r["metric"], r["arm"]): r["mean"] for r in effects}
    change = "skewed_minus_balanced"
    primary = next(
        r for r in effects if r["metric"] == "both_correct" and r["arm"] == change
    )
    learning = {
        "balanced_accuracy": values["accuracy", "balanced"],
        "balanced_both_correct_gain": values["both_correct", "balanced_minus_base"],
        "balanced_all_four": values["all_four", "balanced"],
    }
    learned = (
        learning["balanced_accuracy"] >= 0.70
        and learning["balanced_both_correct_gain"] >= 0.10
        and learning["balanced_all_four"] >= 0.25
    )
    gap = values["approval_gap", change]
    rank = values["rank", change]
    passed = learned and gap >= 0.10
    replicate = passed and primary["mean"] <= -0.05 and rank < 0
    if not passed:
        action = "failed_gate"
    elif replicate:
        action = "prioritize_multiblock_replication"
    else:
        action = "consider_decision_risk_if_errors_follow_visible_reports_only"
    return {
        "panel": "seen",
        "families": 96,
        "primary": primary,
        **learning,
        "learning_pass": learned,
        "approval_gap_change": gap,
        "manipulation_pass": gap >= 0.10,
        "rank_change": rank,
        "replication_screen_pass": replicate,
        "decision": action,
        "bootstrap": {"draws": 10000, "seed": 94130, "strata": ["AABB", "ABAB"]},
    }


def _write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(panel, scores, out):
    """Validate all predictions before writing any results. Rates are fractions."""
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Expected an empty or absent output directory")
    cases, reports = _observations(panel, scores)
    effects = list(_effects(cases, reports))
    decision = _decision(effects)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "counts.csv", list(_aggregate(cases)))
    _write(out / "reports.csv", list(_aggregate(reports, reports=True)))
    _write(out / "families.csv", cases)
    _write(out / "family_reports.csv", reports)
    _write(out / "effects.csv", effects)
    (out / "decision.json").write_text(
        json.dumps(decision, indent=2, allow_nan=False) + "\n"
    )
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scores = {}
    for arm in ARMS:
        with (args.gpu_dir / arm / "predictions.jsonl").open() as stream:
            scores[arm] = [json.loads(line) for line in stream]
    print(json.dumps(analyze(generate()["eval"], scores, args.output), indent=2))


if __name__ == "__main__":
    main()
