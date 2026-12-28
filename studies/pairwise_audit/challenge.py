"""Final post-result challenges requested by independent reviewers, no new draws."""

import numpy as np

from studies.draft_visibility.retrospective import averages
from studies.review_or_resample.analysis import READERS
from .design import C, E, F, U, W, FIELDS, events, require
from .estimates import PUBLIC, WRITERS, SEED, WRITER_SETS, pool, interval, divide
from .replay import Bank
from .reviews.validate_limits import vertices
from .decision import segments


def fourth_reader(archive, links, banks, reps):
    """Restrict all four panels to the same pre-existing fourth-reader subset."""
    rng = np.random.default_rng(SEED)
    out = []
    tasks = {}
    names = ["base", *["replace_" + r for r in READERS]]
    for t in sorted(PUBLIC):
        tab = archive.tables[t]
        sel = np.flatnonzero(tab.selected)
        per_writer = []
        for w in WRITERS:
            source = tab.writers[w]
            per_panel = []
            for panel in names:
                d, r, g, _ = source.select(False, panel, sel)
                sub = Bank(
                    *(np.where(x < 0, 2, x) for x in (d, r, g)), banks[t, w, False].label[sel]
                )
                mass = sub.average(sub.gap[:, :5]) / 54
                per_panel.append(np.column_stack([sub.trigger.mean(1), mass]))
            per_writer.append(np.stack(per_panel, axis=1))
        matrix = np.stack(per_writer, axis=1)
        block = np.zeros((len(tab.groups), 1 + 2 * 4 * 6))
        block[sel, 0] = 1
        block[sel, 1:] = matrix.reshape(len(sel), -1)
        boot = averages(block, links[t], rng, reps)
        tasks[t] = divide(boot[:, 1:], boot[:, 0, None]).reshape(reps + 1, 2, 4, 6)
    for tag, ww in WRITER_SETS.items():
        x = np.mean(list(tasks.values()), axis=0)[:, [WRITERS.index(w) for w in ww]].mean(1)
        require(np.allclose(x[:, :, 0], x[:, [0], 0]), "Mismatched Phi subset")
        z = divide(x[:, :, 1:], x[:, :, 0, None])
        for i, name in enumerate(names):
            for j, f in enumerate(FIELDS):
                d = interval(z[:, i, j] - z[:, 0, j])
                out.append(
                    dict(
                        writer=tag,
                        panel=name,
                        metric=f,
                        selected=sum(int(archive.tables[t].selected.sum()) for t in PUBLIC),
                        split_rate=x[0, i, 0],
                        **interval(z[:, i, j]),
                        **{"minus_base_" + k: v for k, v in d.items()},
                    )
                )
    return out


def best_gap(lines, menus):
    """Minimum advantage of the simple menu across the whole [0,1] range."""
    knots = sorted({v for _, a, b in segments(lines, menus, None) for v in (a, b)})
    return knots, [min(lines[k][0][0] + c * lines[k][1][0] for k in menus) for c in knots]


def simple(values):
    lines = {"refer": ([0.0], [1.0], 0.0)}
    for key in ("writer", "gemma", "pair", "unaided", "distributed", "shared"):
        x = values[key]
        lines[key] = ([x[E]], [x[F]], 0.0)
        if key in ("unaided", "distributed", "shared"):
            lines[key + "_unanimous"] = ([x[W]], [1 - x[U]], 0.0)
    return lines


def writer_specific(banks, draws):
    p = np.asarray(vertices()) / 18
    laws = []
    mixed = pool(draws, PUBLIC, WRITERS, False)
    d = mixed["split/n"][0]
    lines = simple({k.split("/")[1]: v[0] / d for k, v in mixed.items() if k.startswith("split/")})
    pooled = [mixed["majority_" + s + "/n"][0] for s in ("wrong", "right")]
    baseline = []
    for mass, stratum in zip(pooled, ("wrong", "right"), strict=True):
        baseline.append(
            (mixed["majority_" + stratum + "/A"][0, W] - mixed["majority_" + stratum + "/B"][0, W])
            / mass
        )
    rows = []
    for w in WRITERS:
        q = pool(draws, PUBLIC, (w,), False)
        e = q["split/n"][0]
        weight = e / (2 * d)
        bank = (
            np.mean(
                [
                    events(banks[t, w, False].grid)[:, :5].sum(0) / banks[t, w, False].trigger.size
                    for t in PUBLIC
                ],
                axis=0,
            )
            / e
        )
        spectrum = p @ bank.T
        laws.append((weight, spectrum))
        delta = (q["split/A"][0, W] - q["split/B"][0, W]) / e
        rank = weight * abs(delta)
        implied = (delta - baseline[0]) / (baseline[1] - baseline[0])
        actual = q["majority_right/n"][0] / e
        rows.append(
            dict(
                writer=w,
                split_weight=weight,
                actual_right=actual,
                implied_right_if_pooled_strata=implied,
                observed_delta=delta,
                predicted_if_pooled_strata=(1 - actual) * baseline[0] + actual * baseline[1],
                AB_range_contribution=rank,
                all_range_contribution=weight * np.ptp(spectrum[:, W]),
            )
        )
    costs = []
    knots, optimal = best_gap(lines, list(lines))
    for c, best in zip(knots, optimal, strict=True):
        minimum = 0
        for wt, x in laws:
            # Give hindsight even the choice of issuance or unanimity separately for each writer.
            minimum += wt * min(np.min(x[:, W] + c * (1 - x[:, U])), np.min(x[:, E] + c * x[:, F]))
        costs.append(
            dict(
                referral_loss=c,
                writer_specific_minimum=minimum,
                simpler_minimum=best,
                regret=minimum - best,
            )
        )
    require(np.isclose(sum(w for w, _ in laws), 1.0), "Inconsistent writer mixture")
    return rows, sorted(costs, key=lambda r: r["referral_loss"])


def noncopy(banks, data, draws):
    """Hypothetical right-wrong proportions. They require truth, never policy inputs."""
    keys = ["A", "B", "writer", "gemma", "pair", "unaided", "distributed", "shared"]
    by_writer = {}
    for w in WRITERS:
        blocks = []
        for t in PUBLIC:
            b = banks[t, w, False]
            keep = ~np.all(b.grid == b.votes[:, None, :], axis=(1, 2))
            h = b.actions()
            z = np.stack([h[k] for k in keys], axis=1)
            one = (
                np.stack([z[keep & (b.right == i)].sum(0) / 54 for i in range(2)]) / b.trigger.size
            )
            require(
                np.allclose(
                    one.sum(0)[0] - one.sum(0)[1],
                    (data[t, w, False]["noncopy/A"] - data[t, w, False]["noncopy/B"]).mean(0),
                ),
                "Non-copy reconstruction",
            )
            blocks.append(one)
        by_writer[w] = np.mean(blocks, axis=0)
    rows = []
    for tag, ww in WRITER_SETS.items():
        block = np.mean([by_writer[w] for w in ww], axis=0)
        weights = block[:, 0, :3].sum(1)
        v = pool(draws, PUBLIC, ww, False)
        require(np.isclose(weights.sum(), v["noncopy/n"][0]), "Non-copy mass")
        for q in (0.25, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.75):
            x = (1 - q) * block[0] / weights[0] + q * block[1] / weights[1]
            lines = simple(dict(zip(keys, x, strict=True)))
            grid, best = best_gap(lines, list(lines))
            regret = min(
                min(np.min(x[:2, W] + c * (1 - x[:2, U])), np.min(x[:2, E] + c * x[:2, F])) - v0
                for c, v0 in zip(grid, best, strict=True)
            )
            rows.append(
                dict(
                    writer=tag,
                    observed_right=weights[1] / weights.sum(),
                    imposed_right=q,
                    unsafe_A_minus_B=x[0, W] - x[1, W],
                    correct_A_minus_B=x[0, C] - x[1, C],
                    minimum_regret=regret,
                )
            )
    return rows


def run(archive, banks, links, data, draws):
    rates, envelope = writer_specific(banks, draws)
    return dict(
        fourth_reader=fourth_reader(
            archive, links, banks, len(next(iter(draws.values()))["split/n"]) - 1
        ),
        writers=rates,
        writer_regret=envelope,
        noncopy_mix=noncopy(banks, data, draws),
    )
