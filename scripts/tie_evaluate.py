"""Evaluate the precommitted tie rules on the two fixed archives."""

import argparse
import math
from pathlib import Path

import info_fit
import info_math
import judge_ties as jt
import mono_evaluate as rb
import numpy as np
from committee_source import read, write
from hh_evaluate import fingerprint
from info_math import same
from mono_rules import indicators, patterns
from verify_audit_tables import compare

ROOTS = {"rb2": rb.DOC, "shp": info_math.DOC}
STRATA = (
    "all",
    "close",
    "wide",
    "single_strict",
    "tied",
    "panel_strict",
    "remaining_close",
    "remaining_wide",
)
SELECT = ("weighted", "delegate", "cheap")
MEASURES = (
    "mass",
    "multiple",
    "labels",
    "best_erm",
    "worst_erm",
    "single",
    "majority",
    "ridge",
    *SELECT,
    "majority_calls",
    *(f"{key}_calls" for key in SELECT),
)
REFS = ("single", "majority", "ridge")
BOUNDS = ("counts", "counts_size", "counts_ranks", "team_pattern")


def load_evidence(src):
    root = ROOTS[src]
    for r in read(root / "packet.csv"):
        if fingerprint(root / r["folder"]) != r["sha256"]:
            raise ValueError("Original study packet changed")
    train = jt.pilot(root / "votes", src, root / "prior/order.csv")
    if src == "rb2":
        idx, _, v, y, _, teams, _ = rb.source()
        names = [r["model"] for r in read(root / "votes/evaluation_votes.csv")]
        obs = rb.paired_votes(v, y)
        groups = [r["group"] for r in idx]
        outcome = np.empty((len(v), len(teams), 32))
        for i, team in enumerate(teams):
            a = obs[:, :, team]
            base, gain = rb.decompose(a)
            code = patterns(a)[0]
            outcome[:, i, 0] = base
            outcome[:, i, 1:16] = gain
            outcome[:, i, 16:] = np.eye(16)[code].mean(axis=1)
    else:
        idx, names, x, y = info_fit.frame(root / "votes", "evaluation")
        groups = [r["first_sha256"] for r in idx]
        if set(groups) & {
            r["first_sha256"] for r in read(root / "votes/pilot_index.csv")
        }:
            raise ValueError("Overlapping pilot")
        teams, _, _ = info_fit.frozen(root / "prior", names)
        ids, base, gain = info_math.outcomes(x, y, teams)
        freq = info_math.lookup()[0] @ np.eye(16)[jt.PATTERNS]
        outcome = np.concatenate([base[..., None], gain, freq[ids]], axis=-1)
    if [tuple(names[i] for i in team) for team in teams] != train.members:
        raise ValueError("Seat mismatch")
    same(outcome[:, :, 16:].sum(axis=-1), 1)
    return train, groups, outcome


def value_table(mean, twice):
    """Agreement and symmetric query price per team for every Boolean policy."""
    t = len(mean)
    if mean.shape != (t, 32) or twice.shape != (t, 81, 16):
        raise ValueError("Expected (teams,32) and (teams,81,16)")
    score = mean[:, :1] + mean[:, 1:16] @ jt.B.T
    price = np.einsum("tmp,tp->tm", twice, mean[:, 16:]) / 2
    same(price[:, jt.SEATS], 1)
    if (
        (score < -1e-9).any()
        or (score > 100 + 1e-9).any()
        or (price[:, jt.PANELS] < 2 - 1e-9).any()
        or (price > 5 + 1e-9).any()
    ):
        raise ArithmeticError("Infeasible value")
    return score, price


def average(mask, score):
    den = mask.sum(axis=-1)
    if (den == 0).any():
        raise ValueError("Missing fitted rule")
    return np.einsum("trm,tm->tr", mask, score) / den


def reduce_draws(p, mean, twice, budget, size):
    """Per-team unnormalized contributions. Divide by stratum mass only after pooling."""
    score, call = value_table(mean, twice)
    t, r = p.status.shape
    if size.shape != (t,) or (size < 25).any():
        raise ValueError("Insufficient audit positions")
    one = average(p.single, score[:, jt.SEATS])
    v = {
        "mass": np.ones_like(one),
        "multiple": p.eligible.sum(axis=-1) > 1,
        "labels": size[:, None] if budget == "all" else budget,
        "best_erm": np.where(p.eligible, score[:, None, :], -np.inf).max(axis=-1),
        "worst_erm": np.where(p.eligible, score[:, None, :], np.inf).min(axis=-1),
        "single": one,
        "majority": score[:, :1],
        "ridge": mean[:, :1]
        + np.einsum("trp,tp->tr", indicators(p.ridge), mean[:, 1:16]),
        "majority_calls": call[:, :1],
    }
    for values, single, suffix in ((score, one, ""), (call, 1, "_calls")):
        a = average(p.weighted, values)
        c = average(p.cheap, values)
        v["weighted" + suffix] = a
        v["cheap" + suffix] = c
        v["delegate" + suffix] = np.where(p.status == 2, a, single)
        same(np.where(p.status == 0, a - single, 0), 0)
        same(np.where(p.status != 2, c - single, 0), 0)
    if (v["weighted"] > v["best_erm"] + 1e-9).any() or (
        v["cheap"] < v["worst_erm"] - 1e-9
    ).any():
        raise ArithmeticError("Outside fitted set")
    masks = [v["mass"], p.close, ~p.close, p.status == 0, p.status == 1, p.status == 2]
    if budget == 25:
        masks.extend([p.remaining, ~p.remaining & (size[:, None] > 25)])
    arr = np.stack([np.broadcast_to(v[k], (t, r)) for k in MEASURES], axis=2)
    out = np.stack(masks, axis=1) @ arr / r
    for part in (slice(1, 3), slice(3, 6), slice(6, 8)):
        if out.shape[1] > part.start:
            expected = out[:, 0] if part.start < 6 else out[:, 0] * (size[:, None] > 25)
            same(out[:, part].sum(axis=1), expected)
    return out


def differences(m):
    """Paired agreement (percentage points) and calls per subsequent pair."""
    return {
        **{
            f"{policy}_vs_{ref}": m[policy] - m[ref]
            for policy in SELECT
            for ref in REFS
        },
        "weighted_vs_delegate": m["weighted"] - m["delegate"],
        "cheap_vs_delegate": m["cheap"] - m["delegate"],
        "cheap_vs_weighted": m["cheap"] - m["weighted"],
        **{f"{policy}_extra_calls": m[policy + "_calls"] - 1 for policy in SELECT},
        "cheap_vs_weighted_calls": m["cheap_calls"] - m["weighted_calls"],
        "erm_range": m["best_erm"] - m["worst_erm"],
    }


def aggregate(data):
    """One row per group, retaining the team prior when the conditioning event is rare."""
    if not len(data):
        raise ValueError("Empty roster")
    result = {}
    for group, scores in zip(
        STRATA[: data.shape[1]], data.transpose(1, 0, 2), strict=True
    ):
        mass = scores[:, 0]
        den = mass.sum()
        row = {
            "teams": len(mass),
            "support": int((mass > 0).sum()),
            "effective": den**2 / (mass @ mass) if den else 0.0,
            "fraction": den / len(mass),
        }
        values = scores.sum(axis=0) / den if den else np.full(len(MEASURES), np.nan)
        m = dict(zip(MEASURES, values, strict=True))
        result[group] = {
            **row,
            **{k: v for k, v in m.items() if k != "mass"},
            **differences(m),
        }
    for key in (
        "weighted_vs_single",
        "delegate_vs_single",
        "cheap_vs_single",
        "weighted_extra_calls",
        "delegate_extra_calls",
        "cheap_extra_calls",
    ):
        values = [
            r["fraction"] * r[key] if r["support"] else 0.0
            for r in list(result.values())[3:6]
        ]
        same(sum(values), result["all"][key])
        same(values[0], 0)
        if key.startswith("weighted"):
            same(
                values[1],
                result["all"][key] - result["all"][key.replace("weighted", "delegate")],
            )
        else:
            same(values[1], 0)
    return result


def exact(mean, full, n):
    sizes = full[:, 0]
    win = (sizes + full[:, 1]) // 2
    q = info_math.law(sizes, win, n)
    values = info_math.ceilings(mean[:, 1:16], q)
    return {key: mean[:, 0].mean() + values[key] for key in BOUNDS}


def sim_radius(mean, draws):
    # Independent uniform permutations per team and draw. Uniform rule ties integrated.
    member = mean[:, :1] + mean[:, 1:16] @ jt.MEMBERS.T
    return (
        np.linalg.norm(np.ptp(member, axis=1))
        * math.sqrt(math.log(200) / (2 * draws))
        / len(mean)
    )


def verify_draws(base):
    compare(jt.ROOT / "decisions", base)
    a, b = read(base / "sources.csv")
    if (a["source"], b["source"]) != jt.SOURCES:
        raise ValueError("Unexpected data order")
    for r in read(rb.DOC / "decisions/masks.csv"):
        if r["budget"] != "10" and r["sha256"] != a["original_" + r["budget"]]:
            raise ValueError("Original fit mismatch")
    if read(info_math.DOC / "decisions/arrays.csv")[0]["sha256"] != b["ids_sha256"]:
        raise ValueError("Pilot sample mismatch")


def crosscheck(src, budget, details, mean, limits):
    """Check point values against previous, independently committed computations."""
    root = ROOTS[src]

    def col(k):
        return details[:, 0, MEASURES.index(k)]

    if src == "rb2":
        for r in read(root / "results/summary.csv"):
            key = {"monotone": "weighted"}.get(r["method"], r["method"])
            if r["budget"] == str(budget) and key in MEASURES:
                same(float(r["accuracy_pct"]), mean[key])
    if budget != 25:
        return
    raw = read(root / "results/teams.csv")
    for k in ("weighted", "single", "majority", "ridge"):
        label = "monotone" if k == "weighted" and src == "rb2" else k
        same([float(r[label]) for r in raw], col(k))
    if src == "rb2":
        for r in read(root / "cost/teams.csv"):
            key = {"monotone": "weighted"}.get(r["policy"], r["policy"])
            if key in (*SELECT, "single", "majority"):
                j = int(r["team"])
                same(col(key)[j], float(r["agreement_pct"]))
                same(
                    1 if key == "single" else col(key + "_calls")[j],
                    float(r["eval_adaptive"]),
                )
        for r in read(root / "limits/limits.csv"):
            key = {
                "counts_seats": "counts_ranks",
                "team_and_pattern": "team_pattern",
            }.get(r["features"], r["features"])
            if key in limits:
                same(limits[key], float(r["exact_ceiling_pct"]))
    else:
        for k in ("weighted_calls", "majority_calls"):
            same([float(r[k]) for r in raw], col(k))
        for r in read(root / "results/finite.csv"):
            same(limits[r["features"]], float(r["ceiling_pct"]))


def load_team(base, src, j, budget, rec):
    with np.load(base / f"{src}-{j}-{budget}.npz", allow_pickle=False) as raw:
        a = raw["a"]
    if jt.signature(a) != rec["policies_sha256"] or a.shape[:2] != (
        1,
        int(rec["draws"]),
    ):
        raise ValueError("Decision mismatch")
    return jt.unpack(a)


def omitted(teams, data):
    sources = [{m.split("/")[0] for m in team} for team in teams]
    for name in sorted(set.union(*sources)):
        keep = np.array([name not in team for team in sources])
        if not keep.any():
            for k in STRATA[: data.shape[1]]:
                yield (
                    name,
                    k,
                    {"teams": 0, "support": 0, "effective": 0, "fraction": np.nan},
                )
        else:
            for k, row in aggregate(data[keep]).items():
                yield name, k, row


def tidy(row):
    return {
        key: ("" if isinstance(v, float) and np.isnan(v) else v)
        for key, v in row.items()
    }


def run(fitted, out):
    verify_draws(fitted)
    records = {
        (r["source"], int(r["team"]), r["budget"]): r
        for r in read(fitted / "policies.csv")
    }
    sources = {r["source"]: r for r in read(fitted / "sources.csv")}
    summary, contributions, leave, ceilings, team_rows = [], [], [], [], []
    out.mkdir(parents=True)
    for src in jt.SOURCES:
        train, groups, outcome = load_evidence(src)
        mean = outcome.mean(axis=0)
        del outcome
        full = jt.totals(train.code, train.sign)
        n = train.code.shape[1]
        size = full[:, 0].sum(axis=-1)
        twice = np.load(fitted / f"{src}-calls.npy", allow_pickle=False)
        if jt.signature(twice) != sources[src]["calls_sha256"]:
            raise ValueError("Cost table mismatch")
        limits = exact(mean, full, n)
        print(
            src, n, "pilot prompts", len(set(groups)), "evaluation groups", flush=True
        )
        for budget in jt.BUDGETS:
            key = {"source": src, "budget": budget}
            team = []
            for j in range(train.teams):
                rec = records.pop((src, j, str(budget)))
                if int(rec["eligible"]) != size[j]:
                    raise ValueError("Pilot size mismatch")
                fit = load_team(fitted, src, j, budget, rec)
                team.append(
                    reduce_draws(
                        fit, mean[j : j + 1], twice[j : j + 1], budget, size[j : j + 1]
                    )[0]
                )
                for group, values in zip(
                    STRATA[: len(team[-1])], team[-1], strict=True
                ):
                    team_rows.append(
                        {
                            **key,
                            "team": j,
                            "group": group,
                            **dict(zip(MEASURES, values, strict=True)),
                        }
                    )
            data = np.stack(team)
            pooled = aggregate(data)
            main = pooled["all"]
            crosscheck(src, budget, data, main, limits)
            for group, row in pooled.items():
                summary.append(tidy({**key, "group": group, **row}))
                if group in STRATA[3:6]:
                    contributions.append(
                        {
                            **key,
                            "group": group,
                            "fraction": row["fraction"],
                            **{
                                k: (row[k] * row["fraction"] if row["support"] else 0.0)
                                for k in row
                                if k.endswith(("_vs_single", "_extra_calls"))
                            },
                        }
                    )
            for name, group, row in omitted(train.members, data):
                leave.append(
                    tidy(
                        {
                            **key,
                            "omitted": name,
                            "group": group,
                            **{k: row.get(k, "") for k in pooled["all"]},
                        }
                    )
                )
            if budget == 25:
                radius = sim_radius(mean, fit.status.shape[1])
                for k, limit in limits.items():
                    diff = main["single"] - limit
                    ceilings.append(
                        {
                            **key,
                            "features": k,
                            "ceiling": limit,
                            "single": main["single"],
                            "single_vs_ceiling": diff,
                            "mc_radius_99": radius,
                            "mc_low": diff - radius,
                            "mc_high": diff + radius,
                            "weighted_vs_ceiling": main["weighted"] - limit,
                            "cheap_vs_ceiling": main["cheap"] - limit,
                        }
                    )
            print(src, budget, "verified original scores", flush=True)
    if records:
        raise ValueError("Unexpected decisions")
    for filename, rows in [
        ("summary", summary),
        ("breakdown", contributions),
        ("leave_out", leave),
        ("limits", ceilings),
        ("team_sums", team_rows),
    ]:
        write(out / (filename + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fitted", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.fitted, args.out)
