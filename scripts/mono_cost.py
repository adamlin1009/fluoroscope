"""Explore the cost of exact votes and tie-breaking in the frozen 25-label audit."""

import argparse
from pathlib import Path

import numpy as np
from committee_source import read, write
from hh_evaluate import DRAWS as BOOTS
from hh_evaluate import bootstrap
from mono_evaluate import LABELS, SEED, decompose, packet, paired_votes, source
from mono_fit import DRAWS, load
from mono_fit import SEED as FIT_SEED
from mono_query import BIT, orders
from mono_query import counts as frequencies
from mono_rules import IDENTITY, MONOTONE, counts, design, indicators, placebos, samples
from mono_source import DOC
from replay_vote_audit import agree

POLICIES = ("monotone", "cheap", "delegate", "six", "single", "majority", "ranked")
EXCEPTIONS = indicators(MONOTONE)
IS_MEMBER = np.isin(MONOTONE, IDENTITY)
INDEX = np.full(32768, -1)
INDEX[MONOTONE] = np.arange(len(MONOTONE))


def matched(margins, placebo, winners):
    """Fit a scrambled rule with the same number of accepted exceptions."""
    m = len(placebo)
    rows = margins.reshape(-1, m, 15).transpose(1, 0, 2).copy()
    options = indicators(placebo)
    scores = rows @ options.astype(float).transpose(0, 2, 1)
    wanted = EXCEPTIONS.sum(axis=1)[winners].reshape(-1, m).T
    allowed = options.sum(axis=2)[:, None, :] == wanted[:, :, None]
    constrained = np.where(allowed, scores, -np.inf)
    if not allowed.any(axis=2).all():
        raise ValueError("Missing rule size")
    return tuple(
        np.take_along_axis(placebo, arr.argmax(axis=2), axis=1).T.ravel()
        for arr in (scores, constrained)
    )


def choose(margins, cost, masks):
    """Consider every empirical maximizer, retaining the original tie order."""
    values = margins @ EXCEPTIONS.T
    winner = values.argmax(axis=1)
    if not np.array_equal(MONOTONE[winner], masks[0]):
        raise ValueError("Original decision was not reproduced")
    eligible = values == values.max(axis=1, keepdims=True)
    cheap = np.where(eligible, cost, np.inf).argmin(axis=1)
    delegate = (eligible * (1 + IS_MEMBER)).argmax(axis=1)
    baseline = np.zeros_like(winner)
    decisions = np.stack(
        [
            winner,
            cheap,
            delegate,
            INDEX[masks[3]],
            INDEX[masks[4]],
            baseline,
            baseline + INDEX[IDENTITY[0]],
        ]
    )
    if (
        (decisions < 0).any()
        or (cost[cheap] > cost[winner]).any()
        or not np.array_equal(IS_MEMBER[delegate], IS_MEMBER[cheap])
        or not np.array_equal(cheap[IS_MEMBER[cheap]], delegate[IS_MEMBER[cheap]])
    ):
        raise ValueError("Invalid tie policy")
    return decisions, eligible.sum(axis=1)


def grouping(changes, members, valid):
    rows = []
    for strict in (True, False):
        for single in (True, False):
            take = (valid == strict) & (members == single)
            d = changes[take]
            rows.append(
                [
                    len(d),
                    (d > 1e-9).sum(),
                    (d < -1e-9).sum(),
                    d.clip(min=0).sum(),
                    d.clip(max=0).sum(),
                ]
            )
    return np.array(rows)


def per_item(table, ballots):
    # Table has a column for each oriented ballot. Balance both presentations.
    symmetric = (table + table[:, ::-1]) / 2
    return symmetric[:, ballots].mean(axis=2).T


def compare(scores, calls, same_size, groups):
    tests = [
        ("cheap", "monotone"),
        ("delegate", "monotone"),
        ("cheap", "delegate"),
        ("monotone", "single"),
        ("cheap", "single"),
        ("delegate", "single"),
        ("six", "single"),
        ("monotone", "majority"),
    ]
    values = {}
    for left, right in tests:
        i, j = POLICIES.index(left), POLICIES.index(right)
        for unit, v in (("agreement_pp", scores), ("calls", calls["adaptive"])):
            values[left, right, unit] = v[:, i] - v[:, j]
    for method in ("rank", "fixed", "certificate"):
        values["adaptive", method, "monotone_calls"] = (
            calls["adaptive"][:, 0] - calls[method][:, 0]
        )
    values["monotone", "matched_scramble", "agreement_pp"] = scores[:, 0] - same_size
    matrix = np.column_stack(list(values.values()))
    lo, hi = bootstrap(matrix, groups, SEED)
    return [
        {
            "left": left,
            "right": right,
            "measure": label,
            "left_minus_right": matrix[:, j].mean(),
            "lower": lo[j],
            "upper": hi[j],
            "groups": len(set(groups)),
            "draws": BOOTS,
            "seed": SEED,
        }
        for j, (left, right, label) in enumerate(values)
    ]


def run(raw, out):
    masks = packet(raw, only=25)[25]
    idx, rank, v, y, _, teams, plans = source()
    _, prior, pilot, labels = load(DOC / "votes", "pilot")
    signed = pilot[:, :, 1] - pilot[:, :, 0]
    if prior != rank:
        raise ValueError("Pilot order changed")
    words = ((signed[:, np.asarray(teams)] > 0) @ BIT).T
    hist = frequencies(words)
    best, tab, _ = orders(hist)
    votes = paired_votes(v, y)
    _, placebo = placebos()
    n, p, t = len(y), len(POLICIES), len(teams)
    scores = np.zeros((n, p))
    calls = {key: np.zeros_like(scores) for key in tab}
    same_size = np.zeros(n)
    splits = np.zeros((4, 5))
    policies, choices = [], []
    prior_results = read(DOC / "results/teams.csv")
    for j, team in enumerate(teams):
        pat, sign = design(signed[:, team], 2 * labels - 1)
        ids = samples(len(pat), 100, DRAWS, np.random.default_rng([FIT_SEED, j]))[
            :, :25
        ]
        margins = counts(pat, sign, ids)
        fit, ties = choose(margins, best[j], masks[j])
        regular, matched_fit = matched(margins, placebo, fit[0])
        if not np.array_equal(regular, masks[j, 2]):
            raise ValueError("Scrambled decision not reproduced")
        weights = (
            np.stack([np.bincount(row, minlength=len(MONOTONE)) for row in fit]) / DRAWS
        )
        x = votes[:, :, team]
        ballots = (x > 0) @ BIT
        base, g = decompose(x)
        hits = base[:, None] + g @ (weights @ EXCEPTIONS).T
        scores += hits / t
        matched_hits = base + g @ indicators(matched_fit).mean(axis=0)
        same_size += matched_hits / t
        prev = {name: float(prior_results[j][name]) for name in LABELS}
        for i in [0, 3, 4, 5, 6]:
            agree(hits[:, i].mean(), prev[POLICIES[i]])
        gap = (EXCEPTIONS[fit[0]].astype(int) - indicators(masks[j, 1])) @ g.mean(
            axis=0
        )
        agree(gap.mean(), prev["monotone"] - prev["unrestricted"])
        splits += grouping(gap, IS_MEMBER[fit[0]], INDEX[masks[j, 1]] >= 0)
        pilot_cost, eval_cost = {}, {}
        for name, tree in tab.items():
            values = weights @ tree[j]
            on_eval = per_item(values, ballots)
            calls[name] += on_eval / t
            pilot_cost[name] = values @ hist[j] / hist[j].sum()
            eval_cost[name] = on_eval.mean(axis=0)
        agree(pilot_cost["adaptive"], weights @ best[j] / hist[j].sum())
        # Distribution over number of calls after sampling the pilot and a new comparison.
        test_hist = frequencies(ballots.reshape(1, -1))[0]
        dist = np.stack(
            [
                weights @ (tab["adaptive"][j] == i) @ test_hist / test_hist.sum()
                for i in range(1, 6)
            ],
            axis=1,
        )
        agree(dist @ np.arange(1, 6), eval_cost["adaptive"])
        agree(dist.sum(axis=1), 1)
        for i, name in enumerate(POLICIES):
            policies.append(
                {
                    "team": j,
                    "ranks": plans[j]["ranks"],
                    "policy": name,
                    "agreement_pct": hits[:, i].mean(),
                    "one_member_pct": 100 * weights[i, IS_MEMBER].sum(),
                    "changed_rule_pct": 100 * np.mean(fit[i] != fit[0]),
                    **{f"pilot_{k}": a[i] for k, a in pilot_cost.items()},
                    **{f"eval_{k}": a[i] for k, a in eval_cost.items()},
                    **{f"calls_{k + 1}_pct": 100 * b for k, b in enumerate(dist[i])},
                }
            )
        choices.append(
            {
                "team": j,
                "ranks": plans[j]["ranks"],
                "largest_seat": max(team) + 1,
                "tied_pct": 100 * np.mean(ties > 1),
                "mean_maximizers": ties.mean(),
                **prev,
                "cheap": hits[:, 1].mean(),
                "delegate": hits[:, 2].mean(),
                "matched_scramble": matched_hits.mean(),
            }
        )
    changes = []
    for r, (strict, single) in zip(
        splits, ((a, b) for a in (1, 0) for b in (1, 0)), strict=True
    ):
        num, up, down, pos, neg = r
        changes.append(
            {
                "free_is_monotone": strict,
                "monotone_is_member": single,
                "draws": int(num),
                "weight_pct": num * 100 / (DRAWS * t),
                "improved": int(up),
                "harmed": int(down),
                "tied": int(num - up - down),
                "positive_pp": pos / (DRAWS * t),
                "negative_pp": neg / (DRAWS * t),
                "net_pp": (pos + neg) / (DRAWS * t),
            }
        )
    agree(
        sum(r["net_pp"] for r in changes),
        np.mean([r["monotone"] - r["unrestricted"] for r in choices]),
    )
    roster = []
    for k in (5, 6, 8, len(rank)):
        subset = [r for r in choices if r["largest_seat"] <= k]
        roster.append(
            {
                "top": k,
                "teams": len(subset),
                **{
                    key: np.mean([r[key] for r in subset])
                    for key in list(choices[0])[3:]
                },
            }
        )
    summary = []
    for name in POLICIES:
        sub = [r for r in policies if r["policy"] == name]
        diff = np.array([r["eval_adaptive"] - r["eval_fixed"] for r in sub])
        summary.append(
            {
                "policy": name,
                "teams": len(sub),
                **{key: np.mean([r[key] for r in sub]) for key in list(sub[0])[3:]},
                "adaptive_cheaper": int((diff < -1e-9).sum()),
                "adaptive_costlier": int((diff > 1e-9).sum()),
            }
        )
    intervals = compare(scores, calls, same_size, [r["group"] for r in idx])
    out.mkdir(parents=True)
    for table, rows in (
        ("summary", summary),
        ("intervals", intervals),
        ("changes", changes),
        ("roster", roster),
        ("decisions", choices),
        ("teams", policies),
    ):
        write(out / f"{table}.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("masks", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.masks, args.out)
