"""Exact transitions under every start and matching, including missing mass."""

from itertools import combinations, permutations

import numpy as np

from studies.review_or_resample.analysis import READERS

from .archive import NAMES, check, coded, panel

ROUTES = np.array([list(permutations(t)) for t in combinations(range(6), 3)])
SPLIT = "split"
STRATA = ("split", "majority_correct", "majority_wrong", "unanimous", "first", "recovered")


def masks(drafts):
    w = drafts[:, ROUTES[:, 0]]
    ones = (w == 1).sum(-1)
    valid = (w < 2).all(-1)
    split = valid & (ones > 0) & (ones < 3)
    return dict(
        split=split,
        majority_correct=split & (ones == 2),
        majority_wrong=split & (ones == 1),
        unanimous=valid & ~split,
        first=split[:, :1],
        recovered=split,
    )


def endpoints(bank, recovered=False):
    w, r, b = coded(bank, recovered)
    advised = panel(np.stack([r[:, j, ROUTES[:, :, j]] for j in range(3)], axis=-1))
    return masks(w), panel(b), advised


def flows(old, new, mask):
    """For each input store all nine transition probabilities, given a start rule."""
    # independent [inputs], advised [inputs, starts, assignments]
    if new.shape[1] != mask.shape[1]:
        check(mask.shape[1] == 1, "Wrong start count")
        new = new[:, :1]
    return np.stack(
        [
            np.stack(
                [((old == i) * ((new == j) & mask[:, :, None]).mean((1, 2))) for j in range(3)],
                axis=-1,
            )
            for i in range(3)
        ],
        axis=1,
    )


def panel_totals(a):
    result = {}
    for i, src in enumerate(NAMES):
        for j, dest in enumerate(NAMES):
            result[f"{src}_to_{dest}"] = a[:, i, j]
        result["C_" + src] = a[:, i, :].sum(1)
        result["D_" + src] = a[:, :, i].sum(1)
        result["change_" + src] = result["D_" + src] - result["C_" + src]
    result["mass"] = a.sum((1, 2))
    result["flips"] = a[:, 0, 1] + a[:, 1, 0]
    result["both_issued_delta"] = a[:, 0, 1] - a[:, 1, 0]
    result["issuance_delta"] = a[:, 2, 1] - a[:, 1, 2]
    result["any_transition"] = result["mass"] - a.trace(axis1=1, axis2=2)
    result["discordant_correct"] = result["flips"] + a[:, 2, 1] + a[:, 1, 2]
    check(
        np.allclose(
            result["both_issued_delta"] + result["issuance_delta"], result["change_correct"]
        ),
        "Broken yield identity",
    )
    return result


def reader_totals(w, r, b, mask):
    """Rows are sources. For each reader each member of a start is assigned with 1/3 mass."""
    draft = w[:, ROUTES[:, 0]]
    resp = r[:, ROUTES[:, 0]]
    counts = (draft == 1).sum(2)
    old = b[:, None]

    def avg(v):
        return (v * mask).mean(axis=1)

    def prob(condition, when):
        num = (condition & when).sum(2)
        den = when.sum(2)
        return num / np.maximum(1, den)

    plus = prob(resp == 1, draft == 1)
    minus = prob(resp == 1, draft == 0)
    good_err = prob(resp == 0, draft == 1)
    bad_err = prob(resp == 0, draft == 0)
    c = (old == 1).astype(float)
    d = (resp == 1).mean(2)
    balance = (plus + minus) / 2 - c
    composition = (counts / 3 - 0.5) * (plus - minus)
    check(np.allclose((d - c)[mask], (balance + composition)[mask]), "Advice balance failed")
    results = dict(
        overall_competence=(b == 1).astype(float),
        mass=mask.mean(1),
        old_correct=avg(old == 1),
        old_wrong=avg(old == 0),
        old_defer=avg(old == 2),
        new_correct=avg(d),
        new_wrong=avg((resp == 0).mean(2)),
        new_defer=avg((resp == 2).mean(2)),
        good_wrong=avg(good_err),
        bad_wrong=avg(bad_err),
        wrong_gap=avg(good_err - bad_err),
        good_wrong_change=avg(good_err - (old == 0)),
        bad_wrong_change=avg(bad_err - (old == 0)),
        good_yield=avg(plus),
        bad_yield=avg(minus),
        yield_gap=avg(plus - minus),
        good_change=avg(plus - c),
        bad_change=avg(minus - c),
        net=avg(d - c),
        balanced=avg(balance),
        composition=avg(composition),
        rescued=avg((old == 0) * d),
        spoiled=avg((old == 1) * (resp == 0).mean(2)),
        rescue_if_right_advice=avg((old == 0) * plus),
        spoil_if_wrong_advice=avg((old == 1) * prob(resp == 0, draft == 0)),
        lost_if_wrong_advice=avg((old == 1) * (1 - minus)),
        defer_if_wrong_advice=avg((old == 1) * prob(resp == 2, draft == 0)),
        correct_start_gap=avg((old == 1) * (plus - minus)),
        wrong_start_gap=avg((old == 0) * (plus - minus)),
        correct_to_bad_while_good=avg((old == 1) * prob(resp == 0, draft == 1)),
        wrong_to_good_while_bad=avg((old == 0) * minus),
    )
    for bit, prefix in [(1, "right"), (0, "wrong")]:
        exposure = draft == bit
        paired = (old[:, :, None] != 2) & (resp != 2) & exposure
        results[prefix + "_assigned"] = avg(exposure.mean(2))
        results[prefix + "_both"] = avg(paired.mean(2))
        results[prefix + "_repeat_C"] = avg(((old[:, :, None] == bit) & paired).mean(2))
        results[prefix + "_repeat_D"] = avg(((resp == bit) & paired).mean(2))
    return results


def partial(r, b, mask, ft):
    shown = np.stack([r[:, j, ROUTES[:, :, j]] for j in range(3)], axis=-1)
    for k in (1, 2):
        panels = []
        for subset in combinations(range(3), k):
            use = np.isin(np.arange(3), subset)
            val = panel(np.where(use, shown, b[:, None, None, :]))
            panels.append(val)
            if k == 1:
                ft["only_" + READERS[subset[0]]] = ((val == 1) & mask[:, :, None]).mean(
                    (1, 2)
                ) - ft["C_correct"]
        group = np.stack(panels, axis=-1)
        for i, name in enumerate(NAMES):
            ft[f"show_{k}_change_{name}"] = ((group == i) & mask[:, :, None, None]).mean(
                (1, 2, 3)
            ) - ft["C_" + name]
    for name in NAMES:
        ft["nonadditive_" + name] = ft["change_" + name] - 3 * ft["show_1_change_" + name]


def features(bank):
    output = {}

    def add(stratum, level, features):
        output.update({(stratum, level, k): v for k, v in features.items()})

    for recovery in [False, True]:
        w, r, b = coded(bank, recovery)
        eligibility, base, shown = endpoints(bank, recovery)
        for stratum, mask in eligibility.items():
            if (stratum == "recovered") != recovery:
                continue
            ft = panel_totals(flows(base, shown, mask))
            check(np.allclose(ft["mass"], mask.mean(1)), "Lost assignments")
            if stratum in ("split", "recovered"):
                partial(r, b, mask, ft)
            add(stratum, "panel", ft)
            if stratum in ("unanimous", "first"):
                continue
            for i, reader in enumerate(READERS):
                add(stratum, reader, reader_totals(w, r[:, i], b[:, i], mask))
    return output


def independent_counts(archive):
    """Separate scalar recount with ordered triples instead of vectorized column indexing."""
    grid = np.zeros((3, 3), dtype=np.int64)
    by_task = {}
    orders = tuple(permutations(range(6), 3))
    for task, obj in archive.tables.items():
        rows = []
        for m in ("qwen", "olmo"):
            bank = obj.writers[m]
            n = np.zeros_like(grid)
            for w, r, b in zip(
                bank.drafts.tolist(), bank.reads.tolist(), bank.blind.tolist(), strict=True
            ):
                old = 2 if min(b) < 0 else int(sum(b) > 1)
                for i, j, k in orders:
                    a, d, e = w[i], w[j], w[k]
                    if min(a, d, e) < 0 or a == d == e:
                        continue
                    u, v, x = r[0][i], r[1][j], r[2][k]
                    new = 2 if min(u, v, x) < 0 else int((u + v + x) >= 2)
                    n[old, new] += 1
            rows.append(n / (120 * len(bank.drafts)))
        by_task[task] = np.mean(rows, axis=0)
    return np.mean(list(by_task.values()), axis=0)
