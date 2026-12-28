"""Policy losses on a split. Report all actions and all crossings, with no fitted policy claim."""

from itertools import combinations

import numpy as np
from .estimates import pool, interval, PUBLIC, WRITERS
from .design import E, F, W, U, require

PRICES = (0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1)


def loss_curves(x, costs):
    """Intercept and slope in units of one wrong issued answer. Writers are sunk."""
    price = {
        q["arm"]: q["usd"]
        for q in costs
        if q["scope"] == "all"
        and q["writer"] == "both"
        and q["format"] == "natural"
        and q["stage"] == "split_extra"
    }
    zero = x["split/n"] * 0
    lines = {"refer": (zero, zero + 1, 0.0)}
    for name, usd in price.items():
        v = x["split/" + name] / x["split/n"][:, None]
        if name in ("gemma", "writer", "pair"):
            lines[name] = (v[:, E], v[:, F], usd)
        else:
            lines[name + "_unanimous"] = (v[:, W], 1 - v[:, U], usd)
            lines[name + "_majority"] = (v[:, E], v[:, F], usd)
    return lines


def segments(lines, options, price_per_error):
    """Exact lower envelope on c in [0,1]. Retain ties, not winners at isolated knots."""
    lns = {}
    for name in options:
        a, b, usd = lines[name]
        lns[name] = (a[0] + (usd / price_per_error if price_per_error else 0.0), b[0])
    knots = {0.0, 1.0}
    for (x, y), (s, t) in combinations(lns.values(), 2):
        if abs(t - y) > 1e-14:
            c = (x - s) / (t - y)
            if 0 < c < 1:
                knots.add(c)
    grid = sorted(knots)
    out = []
    for a, b in zip(grid[:-1], grid[1:], strict=True):
        if b - a < 1e-12:
            continue
        p = (a + b) / 2
        vals = {k: x + p * y for k, (x, y) in lns.items()}
        winners = "|".join(sorted(k for k, v in vals.items() if v <= min(vals.values()) + 1e-12))
        if out and out[-1][0] == winners:
            out[-1][-1] = b
        else:
            out.append([winners, a, b])
    return out


def analyze(draws, costs):
    v = pool(draws, PUBLIC, WRITERS, False)
    lines = loss_curves(v, costs)
    sets = {
        "all": list(lines),
        "A_B_unanimous": ["A_unanimous", "B_unanimous"],
        "A_B_majority": ["A_majority", "B_majority"],
        "pair_matched_or_refer": [
            "A_unanimous",
            "B_unanimous",
            "A_majority",
            "B_majority",
            "refer",
        ],
        "uniform_safeguard_or_AB": [
            "blind_random_unanimous",
            "A_unanimous",
            "B_unanimous",
            "refer",
        ],
        "unanimity_only": ["refer", *(k for k in lines if k.endswith("_unanimous"))],
        "no_named_blind": [
            "refer",
            "writer",
            "gemma",
            "pair",
            *(
                k
                for k in lines
                if k.endswith(("_majority", "_unanimous"))
                and (not k.startswith("blind_") or k.startswith("blind_random_"))
            ),
        ],
    }
    # These are accounting scenarios, not price forecasts or requests for authorization.
    regions = []
    for label, opts in sets.items():
        for fee in (None, 0.01, 1.0, 100.0):
            for winners, a, b in segments(lines, opts, fee):
                regions.append(
                    dict(
                        actions=label,
                        error_USD=fee,
                        lower=a,
                        upper=b,
                        smallest_observed_loss=winners,
                    )
                )
    result = []
    pairings = [("A_unanimous", "B_unanimous"), ("A_majority", "B_majority")]
    for g in ("blind_random", "blind_llama", "blind_gemma", "blind_mistral"):
        for h in ("A", "B", "unaided", "distributed"):
            pairings.append((g + "_unanimous", h + "_unanimous"))
    for c in PRICES:
        values = {k: a + b * c for k, (a, b, _) in lines.items()}
        for key, loss in values.items():
            bad, refer, usd = lines[key]
            result.append(
                dict(
                    referral_loss=c,
                    action=key,
                    errors=bad[0],
                    referred=refer[0],
                    incremental_USD=usd,
                    **interval(loss),
                )
            )
        for a, b in pairings:
            result.append(
                dict(
                    referral_loss=c,
                    action=a + " minus " + b,
                    errors=lines[a][0][0] - lines[b][0][0],
                    referred=lines[a][1][0] - lines[b][1][0],
                    incremental_USD=lines[a][2] - lines[b][2],
                    **interval(values[a] - values[b]),
                )
            )
    # Simultaneous conservative band over all c for the focal A versus B contrast.
    band = []
    for tag in ("unanimous", "majority"):
        a = lines["A_" + tag]
        b = lines["B_" + tag]
        for c in (0, 1):
            x = (a[0] - b[0]) + c * (a[1] - b[1])
            require(np.all(np.isfinite(x)), "Undefined split loss")
            lo, hi = np.quantile(x[1:], [0.0125, 0.9875])
            band.append(dict(rule=tag, c=c, delta=x[0], low=lo, high=hi))
    return dict(loss=result, envelopes=regions, loss_bands=band)
