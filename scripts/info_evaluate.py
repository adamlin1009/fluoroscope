"""Evaluate the saved transfer choices on unseen posts, keeping the roster fixed."""

import argparse
import math
from pathlib import Path

import numpy as np
from committee_source import read, write
from hh_evaluate import fingerprint
from info_fit import DRAWS, METHODS, B, frame, frozen, sha
from info_math import (
    DOC,
    LOW,
    OBS,
    POSITIVE,
    ceilings,
    design,
    law,
    local_actions,
    lookup,
    outcomes,
    same,
    totals,
)
from info_source import sources
from mono_rules import counts

SEED = 97102
RESAMPLES = 4000
SCORES = (*METHODS, "longer")
CEILINGS = ("counts", "counts_size", "counts_ranks", "team_pattern")


def paired(x, y):
    return (x > y).astype(float) + 0.5 * (x == y)


def verified(raw):
    sources()
    for r in read(DOC / "packet.csv"):
        if fingerprint(DOC / r["folder"]) != r["sha256"]:
            raise ValueError("Analysis packet changed")
    data = {}
    for r in read(DOC / "decisions/arrays.csv"):
        v = np.load(raw / (r["file"] + ".npy"), allow_pickle=False, mmap_mode="r")
        if (
            list(map(int, r["shape"].split())) != list(v.shape)
            or r["dtype"] != v.dtype.str
            or sha(v) != r["sha256"]
        ):
            raise ValueError("Audit record changed")
        data[r["file"]] = v
    return data


def check_draws(data, code, sign, rows):
    for j, r in enumerate(rows):
        ix = code[j] > 0
        ids = data["pilot_ids"][j]
        f = data["cell_counts"][j]
        if (
            sha(ids) != r["audit_hash"]
            or sha(f) != r["cells_hash"]
            or (ids >= ix.sum()).any()
            or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
        ):
            raise ValueError("Invalid observed audits")
        n = counts(code[j, ix] - 1, np.ones(ix.sum()), ids).astype(int)
        margin = counts(code[j, ix] - 1, sign[j, ix], ids).astype(int)
        cells = (n * (n + 1) + n + margin) // 2
        for p in range(15):
            if not np.array_equal(np.bincount(cells[:, p], minlength=len(OBS)), f[p]):
                raise ValueError("Invalid cell counts")


def restore(raw):
    data = verified(raw)
    p, names, v, target = frame(DOC / "votes", "pilot")
    panels, maps, ranks = frozen(DOC / "prior", names)
    records = read(DOC / "decisions/action.csv")
    teams = read(DOC / "decisions/teams.csv")
    if (
        [(int(r["team"]), int(r["pattern"])) for r in records]
        != list(np.ndindex(len(panels), 15))
        or len(teams) != len(panels)
        or any(
            int(r["team"]) != j
            or list(map(int, r["non_safety_ranks"].split())) != list(ranks[panels[j]])
            for j, r in enumerate(teams)
        )
    ):
        raise ValueError("Unexpected team keys")
    code, sign = design(v, target, panels)
    sizes, wins = totals(code, sign)
    same(sizes.ravel(), [int(r["available"]) for r in records])
    same(wins.ravel(), [int(r["wins"]) for r in records])
    q = law(sizes, wins, len(p))
    check_draws(data, code, sign, teams)
    simulation = data["cell_counts"] / DRAWS
    same(simulation.sum(axis=-1), 1)
    actions = np.array([[float(r[k]) for k in METHODS] for r in records]).reshape(
        len(panels), 15, len(METHODS)
    )
    same(actions[:, :, 0], field(teams, "weights") @ B)
    for name, x in local_actions(q, *maps).items():
        same(actions[:, :, METHODS.index(name)], x)
    idx, order, x, y = frame(DOC / "votes", "evaluation")
    if {r["first_sha256"] for r in idx} & {
        r["first_sha256"] for r in p
    } or order != names:
        raise ValueError("Overlapping data or different roster")
    lengths = read(DOC / "votes/evaluation_lengths.csv")
    if [r["id"] for r in idx] != [r["id"] for r in lengths]:
        raise ValueError("Misaligned lengths")
    high = np.array([[int(r[k]) for k in ("words0", "words1")] for r in lengths])
    rows = np.arange(len(y))
    length = 100 * paired(high[rows, y], high[rows, 1 - y])
    return idx, x, y, names, panels, teams, actions, q, simulation, length


def field(rows, key):
    return np.array([[float(a) for a in r[key].split()] for r in rows])


def costs(rows, ids):
    result = []
    for key in ("weighted_calls", "maj_calls"):
        full = field(rows, key)
        if (
            not np.isfinite(full).all()
            or full.min() < 1 - 1e-10
            or full.max() > 5 + 1e-10
        ):
            raise ValueError("Impossible query cost")
        expected = lookup()[0] @ ((full + full[:, ::-1]) / 2).T
        result.append(expected[ids, np.arange(len(rows))])
    return result


def discordance(keys, rows):
    # Benefits and harms on the same pilot samples and the same tied ballots.
    q = lookup()[0]
    add = field(rows, "minority_only_weighted")
    remove = field(rows, "minority_only_single")
    up = 100 * (q[:, LOW] @ add.T + q[:, 31 - LOW] @ remove.T)
    down = 100 * (q[:, LOW] @ remove.T + q[:, 31 - LOW] @ add.T)
    return [a[keys, np.arange(len(rows))] for a in (up, down)]


def radius(gain):
    ranges = np.ptp(gain @ B.T, axis=-1)
    return math.sqrt(math.log(200) * np.sum(ranges**2) / (2 * len(gain) ** 2 * DRAWS))


def points(items, gain, q):
    baseline = items[SCORES.index("majority")]
    return {
        **dict(zip(SCORES, items, strict=True)),
        **{k: v + baseline for k, v in ceilings(gain, q).items()},
    }


def bootstrap(case, gains, q):
    """Maximize after resampling, keeping the pilot and shared prompts paired."""
    rng = np.random.default_rng(SEED)
    n = len(case)
    raw = []
    for offset in range(0, RESAMPLES, 100):
        k = min(100, RESAMPLES - offset)
        ids = rng.integers(n, size=(k, n))
        f = np.array([np.bincount(i, minlength=n) for i in ids]) / n
        draw = (f @ gains.reshape(n, -1)).reshape(k, *gains.shape[1:])
        values = points((f @ case).T, draw, q)
        raw.append(
            np.column_stack(
                [values["weighted"] - values[m] for m in (*SCORES[1:], *CEILINGS)]
            )
        )
    return np.quantile(np.vstack(raw), [0.025, 0.975], axis=0)


def compare(case, gains, q):
    values = points(case.mean(axis=0), gains.mean(axis=0), q)
    lo, hi = bootstrap(case, gains, q)
    return [
        {
            "comparator": name,
            "oracle": int(name in CEILINGS),
            "weighted_pct": values["weighted"],
            "other_pct": values[name],
            "weighted_minus_other_pp": values["weighted"] - values[name],
            "conditional_low": lo[i],
            "conditional_high": hi[i],
            "groups": len(case),
            "resamples": RESAMPLES,
            "seed": SEED,
        }
        for i, name in enumerate((*SCORES[1:], *CEILINGS))
    ]


def checks(idx, x, names, panels, hits, gains, q):
    rows = []
    tag = np.array([r["community"] for r in idx])
    groups, which, size = np.unique(tag, return_inverse=True, return_counts=True)

    def add(name, label, weights, select):
        w = weights / weights.sum()
        a = (
            (w @ hits.reshape(len(idx), -1))
            .reshape(hits.shape[1:])[select]
            .mean(axis=0)
        )
        g = (w @ gains.reshape(len(idx), -1)).reshape(gains.shape[1:])[select]
        res = points(a, g, q[select])
        rows.append(
            {
                "case": name,
                "label": label,
                "items": np.count_nonzero(w),
                "teams": select.sum(),
                "weighted_pct": res["weighted"],
                **{
                    "vs_" + k: res["weighted"] - v
                    for k, v in res.items()
                    if k != "weighted"
                },
            }
        )

    all_teams = np.ones(len(panels), dtype=bool)
    all_rows = np.ones(len(idx))
    add("all", "all", all_rows, all_teams)
    add("no_ties", "all", (x != 0.5).all(axis=1), all_teams)
    add("equal_communities", "all", 1 / size[which], all_teams)
    for key in groups:
        add("omit_community", key, tag != key, all_teams)
    owner = np.array([m.split("/")[0] for m in names])
    for key in sorted(set(owner)):
        add("omit_namespace", key, all_rows, (owner[panels] != key).all(axis=1))
    return rows


def evaluate(raw, out):
    idx, x, y, names, panels, rows, actions, q, sim, length = restore(raw)
    ids, base, gains = outcomes(x, y, panels)
    scores = base[:, :, None] + np.einsum("itp,tpm->itm", gains, actions)
    hits = np.concatenate(
        [scores, np.broadcast_to(length[:, None, None], base.shape + (1,))], axis=-1
    )
    case = hits.mean(axis=1)
    mean = gains.mean(axis=0)
    majority = base.mean()
    target = case[:, 0].mean()
    a, b = costs(rows, ids)
    up, down = discordance(ids, rows)
    same(up - down, hits[:, :, 0] - hits[:, :, 1])
    if hits.min() < -1e-8 or hits.max() > 100 + 1e-8:
        raise ArithmeticError("Invalid agreement")
    flat = hits.mean(axis=0)
    by_team = []
    for j, r in enumerate(rows):
        by_team.append(
            {
                "team": j,
                "non_safety_ranks": r["non_safety_ranks"],
                "weighted_calls": a[:, j].mean(),
                "majority_calls": b[:, j].mean(),
                "fixes_pct": up[:, j].mean(),
                "harms_pct": down[:, j].mean(),
                **dict(zip(SCORES, flat[j], strict=True)),
            }
        )
    direct = case[:, SCORES.index("unrestricted")].mean()
    sampled = majority + ((sim @ POSITIVE) * mean).sum(axis=1).mean()
    exact = ceilings(mean, q)
    empirical = ceilings(mean, sim)
    for level, floor in [(exact, direct), (empirical, sampled)]:
        values = [floor - majority, *[level[k] for k in CEILINGS]]
        if min(np.diff(values)) < -1e-9:
            raise ArithmeticError("Non-nested ceilings")
    half = radius(mean)
    finite = []
    for k in CEILINGS:
        bound = majority + exact[k]
        finite.append(
            {
                "features": k,
                "weighted_pct": target,
                "ceiling_pct": bound,
                "difference_pp": target - bound,
                "mc_radius_pp": half,
                "lower_mc_only": target - bound - half,
                "upper_mc_only": target - bound + half,
                "sample_ceiling_pct": majority + empirical[k],
                "sample_difference_pp": target - majority - empirical[k],
                "teams": len(rows),
                "audit_draws": DRAWS,
            }
        )
    summary = {
        "groups": len(idx),
        "teams": len(rows),
        "per_team_draws": DRAWS,
        "weighted_calls": a.mean(),
        "single_calls": 1,
        "majority_calls": b.mean(),
        "fixes_pct": up.mean(),
        "harms_pct": down.mean(),
        "single_comparison_pp": (up - down).mean(),
        "weighted_better_teams": int((flat[:, 0] > flat[:, 1] + 1e-10).sum()),
        "weighted_worse_teams": int((flat[:, 0] < flat[:, 1] - 1e-10).sum()),
        "unrestricted_exact_pct": direct,
        "unrestricted_mc_pct": sampled,
        "mc_minus_exact_pp": sampled - direct,
    }
    if abs(direct - sampled) > math.sqrt(
        math.log(200)
        * np.sum(abs(mean).sum(axis=1) ** 2)
        / (2 * len(mean) ** 2 * DRAWS)
    ):
        raise ArithmeticError("Unrestricted sample outside 99% computation bound")
    contrast = compare(case, gains, q)
    breakdown = checks(idx, x, names, panels, hits, gains, q)
    out.mkdir(parents=True)
    for name, records in (
        ("teams", by_team),
        ("finite", finite),
        ("summary", [summary]),
        ("comparisons", contrast),
        ("sensitivity", breakdown),
    ):
        write(out / f"{name}.csv", records)
    write(
        out / "cases.csv",
        (
            {
                "id": r["id"],
                "community": r["community"],
                "tie": int((x[i] == 0.5).any()),
                **dict(zip(SCORES, case[i], strict=True)),
                "weighted_calls": a[i].mean(),
                "fixes_pct": up[i].mean(),
                "harms_pct": down[i].mean(),
            }
            for i, r in enumerate(idx)
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    evaluate(args.raw, args.out)
