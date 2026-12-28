"""Post-result stress tests specified separately in followup.md."""

from itertools import product

import numpy as np

from studies.draft_visibility.retrospective import averages
from .decision import loss_curves, segments
from .design import W, U, FIELDS, SLOTS, require
from .estimates import PUBLIC, WRITERS, SEED, WRITER_SETS, divide, interval, pool
from .reviews.validate_limits import vertices


def common_range(banks, links, draws, costs):
    """No information per question is available to the optimized common lottery."""
    points = np.asarray(vertices()) / 18
    require(
        points.shape == (66, 27) and len(np.unique(points, axis=0)) == 66, "Unexpected vertex list"
    )
    rng = np.random.default_rng(SEED)
    pooled = pool(draws, PUBLIC, WRITERS, False)
    reps = len(pooled["split/n"]) - 1
    suite = 0.0
    overall = np.zeros((27, 4))
    for task in sorted(PUBLIC):
        a = 0.0
        for writer in WRITERS:
            b = banks[task, writer, False]
            votes = b.grid[:, np.arange(3), SLOTS]
            c, e = (votes == 1).sum(2), (votes == 0).sum(2)
            issued = (c + e) == 3
            x = np.stack([e == 3, (e == 3) | (c == 3), (e > 1) & issued, ~issued], axis=2)
            a = a + b.average(x) / len(WRITERS)
        # Bootstrap W and U under the original component draws.
        summary = averages(a[:, :, :2].reshape(len(a), -1), links[task], rng, reps).reshape(
            reps + 1, 27, 2
        )
        suite = suite + summary / len(PUBLIC)
        overall += a.mean(0) / len(PUBLIC)
    by_draw = (
        np.stack([suite[:, :, j] @ points.T for j in range(2)], axis=2)
        / pooled["split/n"][:, None, None]
    )
    values = by_draw[:, :, 0]
    policies = points @ overall / pooled["split/n"][0]
    require(np.allclose(values[0], policies[:, 0]), "Incompatible weights")
    # Every difference is bounded at once by the range of the *centered* empirical process.
    radius = np.quantile(np.ptp(values[1:] - values[0], axis=1), 0.95)
    width = np.ptp(values[0])
    latin = int((np.count_nonzero(points, axis=1) == 9).sum())
    require(latin == 12, "Integral vertex count")
    band = dict(
        n_vertices=len(points),
        n_latin=latin,
        width=width,
        simultaneous_radius=radius,
        lower=max(0.0, width - radius),
        upper=width + radius,
    )

    # The advantage over a fixed competitor is affine between its envelope's knots.
    lines = loss_curves(pooled, costs)
    menu = ["refer", "distributed_unanimous", "unaided_unanimous", "gemma"]
    checks = []
    for fee in (None, 0.01, 1.0, 100.0):
        envelope = segments(lines, menu, fee)
        for c in sorted({v for _, lo, hi in envelope for v in (lo, hi)}):
            best = min(
                lines[n][0][0] + c * lines[n][1][0] + (lines[n][2] / fee if fee else 0.0)
                for n in menu
            )
            price = lines["A_unanimous"][2] / fee if fee else 0.0
            for key, loss in (
                ("unanimous", policies[:, 0] + c * (1 - policies[:, 1])),
                ("majority", policies[:, 2] + c * policies[:, 3]),
            ):
                checks.append(
                    dict(
                        error_USD=fee,
                        referral_loss=c,
                        accept=key,
                        competitor=best,
                        lowest_loss=min(loss) + price,
                        regret=min(loss) + price - best,
                    )
                )
    return band, checks, mixture_check(by_draw, draws, costs)


def labels(banks):
    """Unresolved width |ΔU−2ΔW| uses only the absolute contrast of the two verdicts."""
    # Each bank stores correctness codes. Swap 0 and 1 for an entire question,
    # including both writers. This negates the sum before the absolute value,
    # so the labels are unnecessary. Do not access the label field here.
    out = []
    for t in PUBLIC:
        terms = 0
        trigger = 0
        for w in WRITERS:
            b = banks[t, w, False]
            signed = b.gap[:, U] - 2 * b.gap[:, W]
            terms = terms + np.rint(b.average(signed) * 20).astype(np.int64)
            trigger += len(b.source)
        out.append((terms, len(terms), trigger))
    total = sum(s / n for _, n, s in out)
    weight = np.concatenate([np.abs(x) / n / 54 / total for x, n, _ in out])
    width = np.sort(weight)[::-1]
    remaining = np.r_[width[::-1].cumsum()[::-1], 0.0]
    rows = []
    for tolerance in (None, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0001, 0.0):
        k = int(np.flatnonzero(remaining <= tolerance)[0]) if tolerance is not None else 0
        rows.append(
            dict(
                target_width=tolerance,
                resolved=k,
                total=len(width),
                remaining_width=remaining[k],
                fraction=k / len(width),
            )
        )
    return rows


def blind_lottery(draws):
    rows = []
    for t, ww in product(["all", *PUBLIC], WRITER_SETS):
        if t != "all" and ww != "both":
            continue
        v = pool(draws, PUBLIC if t == "all" else (t,), WRITER_SETS[ww], False)
        blind = v["split/blind_random"]
        x = divide(blind, v["split/n"][:, None])
        for key in ("A", "B", "distributed", "unaided"):
            other = v["split/" + key]
            name = key
            if key in ("A", "B"):
                other = (other * 2 + v["split/unaided"]) / 3
                name = key + "_two_thirds_plus_unaided"
            y = divide(other, v["split/n"][:, None])
            for j, metric in enumerate((*FIELDS, "risk", "matched_unsafe")):
                if j < 5:
                    delta = x[:, j] - y[:, j]
                else:
                    delta = divide(x[:, W], x[:, U]) - divide(y[:, W], y[:, U])
                    if j == 6:
                        delta *= np.minimum(x[:, U], y[:, U])
                rows.append(
                    dict(
                        scope=t,
                        writer=ww,
                        comparison="one_random_blind_minus_" + name,
                        metric=metric,
                        **interval(delta),
                    )
                )
    return rows


def alignment(draws):
    rows = []
    for t, ww in product(["all", *PUBLIC], WRITER_SETS):
        v = pool(draws, PUBLIC if t == "all" else (t,), WRITER_SETS[ww], False)
        split = v["split/n"]
        sign = 2 * v["majority_right/n"] / split - 1
        right = (v["majority_right/A"] - v["majority_right/B"]) / split[:, None]
        wrong = (v["majority_wrong/A"] - v["majority_wrong/B"]) / split[:, None]
        change = right + wrong
        minority = right[:, W] + wrong[:, U] - wrong[:, W]
        coverage = change[:, U] / 2
        naive = sign * (minority - coverage)
        covariance = change[:, W] - coverage - naive
        for name, term in (
            ("minority_unanimity", minority),
            ("half_coverage", coverage),
            ("product", naive),
            ("covariance", covariance),
            ("total", change[:, W]),
        ):
            rows.append(dict(scope=t, writer=ww, term=name, **interval(term)))
    return rows


def extras(banks, links, draws, costs):
    band, checks, mix = common_range(banks, links, draws, costs)
    return dict(
        width_sensitivity=[band],
        mixture=mix[0],
        mixture_costs=mix[1],
        regret=checks,
        annotation=labels(banks),
        blind_mix=blind_lottery(draws),
        alignment=alignment(draws),
    )


def mixture_check(vertices_by_draw, draws, costs):
    """Post-result fair coin versus all fixed pair-uniform laws for automatic acceptance.

    W and U columns in vertices_by_draw. Positive always favors the alternative.
    An endpoint sup norm covers every mixture weight and referral price in [0,1].
    """
    gaps = []
    summaries = []
    actions = ("distributed", "unaided")
    for writers in (WRITERS, *[(w,) for w in WRITERS]):
        tag = writers[0] if len(writers) == 1 else "both"
        p = pool(draws, PUBLIC, writers, False)
        scale = p["split/n"][:, None]

        def rates(name, p=p, scale=scale):
            return p["split/" + name][:, [W, U]] / scale

        def good(a):
            return np.stack([-a[..., 0], a[..., 1] - a[..., 0], a[..., 1]], axis=-1)

        proposals = np.stack([good(rates(a)) for a in actions], axis=1)
        coin = proposals.mean(axis=1)
        # For priced loss, the advantage equals (1-c)*errors_avoided + c*extra_correct.
        comparisons = ["A", "B", "blind_random"]
        if tag == "both":
            comparisons.append("all_common")
            extreme = good(vertices_by_draw)
            err = extreme[1:] - extreme[0]
            variations = [
                np.max(abs(q[1:, None] - q[0] - err), axis=(1, 2))
                for q in proposals.transpose(1, 0, 2)
            ]
            max_deviation = np.maximum.reduce(variations)
        c = {
            row["arm"]: row
            for row in costs
            if row["stage"] == "split_extra"
            and row["scope"] == "all"
            and row["format"] == "natural"
            and row["writer"] == tag
        }
        for method in comparisons:
            if method == "all_common":
                values = coin[0] - extreme[0].max(0)
                radius = np.quantile(max_deviation, 0.95)
            else:
                z = good(rates(method))
                change = coin - z
                values = change[0]
            for i, stat in enumerate(("errors_avoided", "extra_correct", "extra_coverage")):
                row = dict(
                    writer=tag,
                    comparison=method,
                    metric=stat,
                    coin=(-1 if i == 0 else 1) * coin[0, i],
                    advantage=values[i],
                    point_low=None,
                    point_high=None,
                    uniform_low=None,
                    uniform_high=None,
                )
                if method == "all_common":
                    row.update(uniform_low=values[i] - radius, uniform_high=values[i] + radius)
                else:
                    lo, hi = np.quantile(change[1:, i], [0.025, 0.975])
                    row.update(point_low=lo, point_high=hi)
                gaps.append(row)
        for metric in ("requests", "calls", "tokens", "input", "output", "latency", "usd"):
            summaries.append(
                dict(
                    writer=tag,
                    metric=metric,
                    coin=np.mean([c[k][metric] for k in actions]),
                    A=c["A"][metric],
                    B=c["B"][metric],
                    blind_random=c["blind_random"][metric],
                )
            )
    return gaps, summaries
