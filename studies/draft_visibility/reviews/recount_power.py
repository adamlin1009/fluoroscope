"""Independent planning recount. No project imports, study files or network access.

Each pass starts the same generator anew, as in the original checks. Preserve
scenario order, category order, arithmetic and stratum order for exact replay.
Print one JSON object per cell to standard output.
"""

import json
from statistics import NormalDist

import numpy as np

SEED = 129772
BANKS = 200_000
Z = NormalDist().inv_cdf
V0 = ((120, 120, 50), (1024, 256, 250), (4096, 1024, 1000))
V1 = ((96, 96, 50), (896, 224, 250), (3584, 896, 1000))
CENTRAL = (0.15, 0.06, 0.14, 0.4, 0.35)
OPTIMISTIC = (0.04, 0.12, 0.18, 0.4, 0.35)
SCENARIOS = {
    "central": CENTRAL,
    "rare": (0.08, 0.01, 0.03, 0.4, 0.35),
    "high_dependence": (0.15, 0.1, 0.1, 0.9, 0.9),
    "archive_like": (0.292, 0.0794, 0.2837, 0.4, 0.35),
    "high_discordance": (0.5, 0.06, 0.14, 0.4, 0.35),
    "max_discordance": (1, 0.06, 0.14, 0.4, 0.35),
}
X = np.array([2, 1, -2, -1, 0, 1, -1, 0, 0])
T = np.array([2] * 5 + [1] * 3 + [0])


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def weights(scale, delta, params):
    """Marginalize writer identity within each of the nine (T, X) cells."""
    q, p, r, link, rho = params
    a, b, c = (q + delta) / 2, (q - delta) / 2, 1 - q
    j = link * min(p, r) * scale + (1 - link) * p * r * scale * scale
    single = (p + r) * scale - 2 * j
    probs = [
        j * (rho * a + (1 - rho) * a * a),
        j * (1 - rho) * 2 * a * c,
        j * (rho * b + (1 - rho) * b * b),
        j * (1 - rho) * 2 * b * c,
        j * (rho * c + (1 - rho) * (2 * a * b + c * c)),
        single * a,
        single * b,
        single * c,
        1 - j - single,
    ]
    assert min(probs) >= 0 and abs(sum(probs) - 1) < 1e-10
    return probs


def costs(price, cap, expected):
    return dict(
        expected_usd=expected,
        mean_usd=price.mean(),
        p95_usd=np.quantile(price, 0.95),
        funded=np.mean(price <= cap - 0.2),
        double_funded=np.mean(2 * price <= cap - 0.2),
    )


def normal_pass(rng, n, k, delta, params, cap=None):
    """The original v0 calculation and the separate v1 equivalence check."""

    def domain(scale):
        probs = weights(scale, delta, params)
        g = rng.multinomial(k // 2, probs, size=BANKS)
        h = rng.multinomial((n - k) // 2, probs, size=BANKS) + g
        bothpos, pos, bothneg, neg, even, up, down, same, none = h.T
        double = bothpos + pos + bothneg + neg + even
        single = up + down + same
        x2 = 4 * (bothpos + bothneg) + pos + neg + up + down
        x = 2 * bothpos + pos - 2 * bothneg - neg
        xt = 2 * x + up - down
        controls = 2 * g[:, :5].sum(axis=1) + g[:, 5:8].sum(axis=1)
        return np.stack(
            [
                single + 2 * double,
                x + up - down,
                x2,
                4 * double + single,
                xt,
                n // 2 - none,
                up + bothpos + pos,
                down + bothneg + neg,
                controls,
            ]
        )

    g, h = domain(0.8), domain(1.2)
    total, x, _, _, _, sources, positive, negative, extras = g + h
    n2 = n // 2
    assert np.all(total > 0)
    correct = x / total
    per = x / (2 * n)
    v = w = 0
    for group in (g, h):
        t, y, yy, tt, yt = group[:5]
        v += yy - 2 * correct * yt + correct**2 * tt - (y - correct * t) ** 2 / n2
        w += yy - y**2 / n2
    se = np.sqrt(n2 / (n2 - 1) * v) / total
    seall = np.sqrt(n2 / (n2 - 1) * w) / (2 * n)
    gate = (sources >= 100) & (positive >= 20) & (negative >= 20)
    eq = np.abs(correct) + Z(0.95) * se < 0.02
    eqall = np.abs(per) + Z(0.95) * seall < 0.001
    result = dict(
        sources=n,
        delta=delta,
        mean_splits=total.mean(),
        sd_splits=total.std(),
        empirical_se=correct.std(),
        mean_se=se.mean(),
        mean_positive=positive.mean(),
        mean_negative=negative.mean(),
        eligible=gate.mean(),
        equivalent=np.mean(eq & gate),
        both_equivalent=np.mean(eq & gate & eqall),
    )
    m = params[1] + params[2]
    if cap is None:
        expected = 0.1504 + 0.04512 * n + 0.39376 * m * n + 0.62464 * m * k
        scenario = "central" if params == CENTRAL else "optimistic"
        emit(check="v1_equivalence", scenario=scenario, expected_usd=expected, **result)
    else:
        win = correct > Z(0.975) * se
        price = 0.1504 + 0.04512 * n + 0.33104 * total + 0.56192 * extras
        expected = 0.1504 + 0.04512 * n + 0.33104 * m * n + 0.56192 * m * k
        emit(
            check="v0",
            scenario="central",
            **result,
            **costs(price, cap, expected),
            ungated_win=win.mean(),
            gated_funded_win=np.mean(gate & win & (price <= cap - 0.2)),
        )


def product_pass(rng, n, k, cap, delta, name, params):
    """v1 generated both control strata first, then both remaining strata."""

    def group(size, scale):
        return rng.multinomial(size, weights(scale, delta, params), size=BANKS)

    g = group(k // 2, 0.8) + group(k // 2, 1.2)
    h = group((n - k) // 2, 0.8) + group((n - k) // 2, 1.2)
    counts = g + h
    price = 0.1504 + 0.04512 * n + 0.39376 * (counts @ T) + 0.62464 * (g @ T)
    m = params[1] + params[2]
    expected = 0.1504 + 0.04512 * n + 0.39376 * m * n + 0.62464 * m * k
    funded = price <= cap - 0.2
    pos = counts @ np.log1p(0.25 * X) >= np.log(40)
    harm = counts @ np.log1p(-0.25 * X) >= np.log(40)
    log_futility = counts @ np.log1p(0.25 * (0.05 * T - X))
    stop = log_futility >= np.log(20)
    # Retain the preliminary sensitivity checks. The v1 products have no gate.
    gate = (counts @ (T > 0) >= 100) & (counts @ (X != 0) >= 40)
    emit(
        check="v1_product",
        scenario=name,
        sources=n,
        delta=delta,
        **costs(price, cap, expected),
        expected_splits=m * n,
        half90_zero_central=Z(0.95) * (0.8267592 / n) ** 0.5 if name == "central" else None,
        superior=pos.mean(),
        superior_funded=np.mean(pos & funded),
        harm_funded=np.mean(harm & funded),
        exclude=stop.mean(),
        exclude_funded=np.mean(stop & funded),
        stricter_exclude_funded=np.mean((log_futility >= np.log(40)) & funded),
        preliminary_gate=gate.mean(),
        preliminary_superior=np.mean(pos & funded & gate),
        preliminary_exclude=np.mean(stop & funded & gate),
    )


def growth(name, params, delta):
    """Analytic expected log growth. The grid never selects a test on observed data."""
    w = (np.array(weights(0.8, delta, params)) + np.array(weights(1.2, delta, params))) / 2
    grid = np.linspace(0, 0.47, 4701)
    for label, y in (("direction", X), ("exclusion", 0.05 * T - X)):
        optimum = grid[np.argmax(3584 * np.log1p(np.outer(grid, y)) @ w)]
        emit(
            check="growth",
            scenario=name,
            delta=delta,
            test=label,
            expected_log=3584 * np.dot(w, np.log1p(0.25 * y)),
            grid_optimum=optimum,
            optimum_log=3584 * np.dot(w, np.log1p(optimum * y)),
        )


def main():
    emit(seed=SEED, banks_per_cell=BANKS, numpy=np.__version__)
    rng = np.random.default_rng(SEED)
    for n, k, cap in V0:
        for delta in (0, 0.02, 0.05):
            normal_pass(rng, n, k, delta, CENTRAL, cap)

    rng = np.random.default_rng(SEED)
    for name, params in SCENARIOS.items():
        for n, k, cap in V1:
            for delta in (0, 0.02, 0.05):
                product_pass(rng, n, k, cap, delta, name, params)

    rng = np.random.default_rng(SEED)
    for n, k in ((896, 224), (3584, 896), (17704, 4426), (70808, 17702)):
        normal_pass(rng, n, k, 0, CENTRAL)
    for n in (3584, 3272, 6400, 7200, 8000, 8800):
        normal_pass(rng, n, n // 4, 0, OPTIMISTIC)
    for name, params in SCENARIOS.items():
        for delta in (0, 0.02, 0.05):
            growth(name, params, delta)


if __name__ == "__main__":
    main()
