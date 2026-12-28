"""Falsification checks using synthetic logs, frozen parameters and aggregate CSVs.

Run from the repository root with Python 3.12 as
python -B -m studies.escalation_audit.reviews.validation
"""

import csv
from dataclasses import replace
from itertools import combinations, permutations, product
from math import comb, sqrt
from pathlib import Path

import numpy as np
from scipy.special import betainc

from ..bank import Bank
from ..design import plans
from ..exact import exact_operating, sign_ci
from ..planning import config
from ..profiles import all_profiles, paired, random_audit, service
from ..randomization import allocations, finite_variance, permuted_estimates
from ..stress import broken, label_bounds

OLD, NEW = (0, 1, 2), (3, 4, 5)
RESULTS = Path(__file__).resolve().parents[1] / "results"


def close(x, y):
    np.testing.assert_allclose(x, y, atol=5e-11, rtol=5e-11)


def fixture():
    # Include every action pair, different releases both wrong, unanimous
    # failures and a high-conflict block ensuring a positive audit target.
    rng = np.random.default_rng(730523)
    x = np.vstack(
        [
            np.array(list(product(range(-1, 3), repeat=2))).repeat(3, axis=1),
            np.tile([0, 0, 0, 1, 1, 1], (40, 1)),
            rng.integers(-1, 3, (64, 6)),
        ]
    )
    return Bank(
        "synthetic",
        "synthetic",
        x,
        rng.integers(0, 3, 120),
        np.repeat(np.arange(80), np.tile([1, 2], 40)),
        3,
    )


def action(votes, roles):
    return np.array(
        [r[0] if len(set(r)) == 1 and r[0] >= 0 else -1 for r in votes[:, roles]]
    )


def mask_check(bank, cfg):
    """Mutate every hidden reference and unused role for each arm in isolation."""
    profiles = all_profiles(bank, cfg)
    assert "equal_labels" in profiles
    designed = plans(cfg)
    checks = 0
    for k, p in profiles.items():
        for j, row in enumerate(p.value):
            if k in designed:
                r = designed[k].arms[j]
                observed = action(bank.votes, r) == -1
                if k == "forced" and j >= 2:
                    observed[:] = True
            elif p.access == "audit":
                r = (OLD, NEW)[j // (len(p.p) // 2)]
                observed = action(bank.votes, r) == -1
                if k == "audit100" or j % 2:
                    observed[:] = True
            else:
                r = tuple(set(OLD + p.new))
                a = action(bank.votes, OLD)
                b = action(bank.votes, p.new)
                conflict = (a != b) & (a >= 0) & (b >= 0)
                if k in ("shadow", "shadow_fix"):
                    observed = (a, b)[j] == -1
                    if k == "shadow_fix":
                        observed |= conflict
                elif k == "union":
                    observed = (a == -1) | (b == -1)
                elif k == "paired_full":
                    observed = (a == -1) | (b == -1) | conflict
                elif k in ("paired", "common_pair"):
                    observed = a != b
                else:
                    assert k in ("optimal", "scarce")
                    prob = cfg["active"][k]
                    u = sum(p.p[:j]) + p.p[j] / 2
                    observed = np.array(
                        [
                            x != y and u < prob[2 if x < 0 else (1 if y < 0 else 3)]
                            for x, y in zip(a, b, strict=True)
                        ]
                    )
            # Preserve only the observed data. Allocation, coefficients and
            # the optional oracle fractional audit rate stay fixed.
            x, y = bank.votes.copy(), bank.truth.copy()
            unseen = sorted(set(range(6)) - set(r))
            x[:, unseen] = (x[:, unseen] + 2) % 4 - 1
            y[~observed] = (y[~observed] + 1) % 3
            b2 = replace(bank, votes=x, truth=y)
            if k in designed:
                other = service(b2, designed[k])
            elif p.access == "audit":
                f = 1 if len(p.p) == 2 else 2 * p.p[1]
                other = random_audit(b2, cfg, f, k in ("adjust10", "equal_labels"), k)
            else:
                other = paired(b2, k, cfg)
            close(other.value[j], row)
            close(other.radius[j], p.radius[j])
            close(p.costs[j, 0], len(r))
            close(p.costs[j, 2], observed.mean())
            checks += 1
    for plan in allocations(bank, profiles):
        if "three" in plan.tags and profiles[plan.name].resources()["calls"] < 3.01:
            assert plan.ns.sum() == bank.g
    print(f"{checks} arm masks and cost records, {len(profiles)} designs")


def group_check():
    """Enumerate complete assignment of seven groups, leaving one unassigned."""
    rng = np.random.default_rng(165)
    group = np.repeat(np.arange(7), [4, 1, 2, 3, 1, 5, 1])
    obs = rng.integers(-1, 2, (3, len(group)))
    b = Bank(
        "synthetic",
        "synthetic",
        np.zeros((len(group), 6), int),
        np.zeros(len(group), int),
        group,
        2,
    )
    x = b.scaled(obs.T).T
    orders = np.array(list(permutations(range(7))))
    cuts = np.array([2, 2, 2])
    values = permuted_estimates(orders, x, np.zeros_like(x), cuts)[:, 0]
    # Compute directly from original input rows, bypassing group aggregation.
    arm = orders.argsort(axis=1)[:, group] // 2
    exact = sum((arm == j) @ z for j, z in enumerate(obs)) * 7 / (2 * len(group))
    close(values, exact)
    close(values.mean(), obs.sum() / len(group))
    close(values.var(), finite_variance(x, cuts))
    print(f"{len(orders)} clustered assignments with unequal sizes and omitted groups")


def sign_check():
    """Compare counts from a trinomial law against the implemented iid gates."""
    n = 17
    checks = 0
    for name, scale in (
        ("paired", 1),
        ("lean", 2),
        ("sparse8", 8 / 3),
        ("eight", 4 / 3),
    ):
        for sign in (-1, 1):
            _, lo, hi = sign_ci([sign] * 100, name)
            assert -1 <= lo <= hi <= 1
        active = (1.0,) if name == "eight" else (0.0, 0.35, 0.5)
        for q, change in product(active, (0, -0.08, 0.08)):
            if q == 0 and change:
                continue
            pos, neg = (q + change / scale) / 2, (q - change / scale) / 2
            decision = np.zeros(3)
            coverage = 0
            for m in range(n + 1):
                for k in range(m + 1):
                    weight = (
                        comb(n, m)
                        * comb(m, k)
                        * pos**k
                        * neg ** (m - k)
                        * (1 - q) ** (n - m)
                    )
                    if weight == 0:
                        continue
                    _, lo, hi = sign_ci([1] * k + [-1] * (m - k) + [0] * (n - m), name)
                    assert -1 <= lo <= hi <= 1
                    coverage += weight * (lo <= change <= hi)
                    direction = 1 if lo > 0 else -1 if hi < 0 else 0
                    index = 2 if not direction else int(direction * change <= 0)
                    decision[index] += weight
            close(decision, exact_operating(n, change, q, name))
            assert coverage >= 0.95 - 1e-12
            checks += 1
    print(f"{checks} exact sign laws, all-positive and all-negative stress")


def counterexamples(bank, cfg):
    # All votes and references agree, yet the per-item intercept of a dense
    # score induces variance if rescaled by unequal group sizes.
    perfect = replace(bank, votes=bank.votes * 0, truth=bank.truth * 0)
    dense = service(perfect, plans(cfg)["eight"])
    x = perfect.scaled(dense.value.T).T
    counts = [10] * 8
    sd = sqrt(finite_variance(x, counts))
    close(sd, 4 / (9 * sqrt(79)))
    close(dense.value.sum(0), 0)
    print(f"All-correct variable groups, dense assignment SD {1000 * sd:.5f}/1000")

    # Match three dimensions of one benchmark with wholly synthetic data.
    # There is no assignment noise in the paired score given an item.
    sizes = np.r_[np.ones(240, int), np.full(226, 2), 8]
    group = np.repeat(np.arange(467), sizes)
    v = np.zeros((700, 6), int)
    v[:7, 3:] = 1
    v[-7:, :3] = 1
    b = Bank("null", "synthetic", v, np.zeros(700, int), group, 2)
    p = paired(b, "paired", cfg)
    x = b.scaled(p.value.T).T
    close(x.sum(), 0)
    result = np.zeros(3)
    for big, small in product(range(2), range(8)):
        zeros = 233 - small - big
        ix = np.r_[np.arange(small), np.arange(7, 7 + zeros), np.repeat(466, big)]
        mean, lo, hi = permuted_estimates(ix[None, :], x, np.zeros_like(x), [233])[0]
        assert (lo > 0) == (not big and small >= 4)
        assert hi >= 0
        weight = comb(7, small) * comb(459, zeros) / comb(467, 233)
        result += weight * np.array([mean, mean**2, float(lo > 0)])
    close(result[:2], [0, finite_variance(x, [233])])
    close(result[2], 0.2505353319057816)
    print(f"Clustered null, false direction probability {result[2]:.7%}")


def stress_check(bank, cfg):
    """Integrate the perturbation mechanisms rather than differentiating scores."""
    designs = plans(cfg)
    rows = broken(bank, cfg)
    clone = replace(bank, votes=np.tile(bank.votes[:, :3], (1, 2)))
    for rec in rows:
        b = clone if rec["contrast"] == "AA" else bank
        p = designs[rec["design"]]
        eps = rec["probability"]
        mu = b.change().mean()
        expected = np.zeros(5)
        changed = 0
        for j, (r, prob) in enumerate(zip(p.arms, p.p, strict=True)):
            s = b.emit(r)
            z = p.score(s)
            # Draw an alternate feedback tuple for each perturbation.
            y = b.truth.copy()
            alt = (j == 1) & (s.votes[:, -1] >= 0) & s.handoff
            y[alt] = s.votes[alt, -1]
            moved = p.score(replace(b, truth=y).emit(r))
            changed += eps * prob * (b.truth != y).mean()
            v = b.votes.copy()
            if j >= 2:
                v[:, r[-1]] = -1
            outage = p.score(replace(b, votes=v).emit(r))
            excess = eps * min(p.p[:2]) * np.linspace(-1, 1, b.n)
            propensity = prob + (1 if j == 0 else -1 if j == 1 else 0) * excess
            positive = np.where(s.handoff, 1 - eps, 1)
            adjusted = z / positive
            expected += [
                ((1 - eps) * z + eps * moved).mean(),
                ((1 - eps) * z + eps * outage).mean(),
                (propensity * z).mean() / prob,
                (positive * z).mean(),
                ((positive * adjusted**2).mean() - (positive * adjusted).mean() ** 2)
                / prob,
            ]
        close(changed, rec["labels_changed_per_input"])
        expected[:4] -= mu
        names = (
            "force_to_last_bias",
            "missing_role_bias",
            "order_bias",
            "missing_label_naive_bias",
            "corrected_mcar",
        )
        close(expected, [rec[k] for k in names])
    print(f"{len(rows)} A/A and A/B perturbation cells")


def contamination(bank):
    """Try every single and double relabeling on a three-class bank of 40."""
    v = bank.votes[:40]
    y = bank.truth[:40]
    b = replace(bank, truth=y, votes=v, group=np.arange(40))
    a, c = action(v, OLD), action(v, NEW)

    def score(t):
        return ((c >= 0) & (c != t)).astype(int) - ((a >= 0) & (a != t))

    all_d = [score(y).mean()]
    for k in (1, 2):
        for ix in combinations(range(40), k):
            for delta in product((1, 2), repeat=k):
                alt = y.copy()
                alt[list(ix)] = (alt[list(ix)] + delta) % 3
                all_d.append(score(alt).mean())
    record = label_bounds(b, NEW)[-1]
    close((min(all_d), max(all_d)), (record["low"], record["high"]))
    alt = 0.5 * sum(score((y + j) % 3).mean() for j in (1, 2))
    close(0.95 * all_d[0] + 0.05 * alt, record["uniform_flip"])
    print(f"{len(all_d)} complete label contaminations on 40 rows")


def table(k):
    with (RESULTS / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def conditional_gate(n, q, change, scale):
    """Reconstruct the activity distribution by ratios from its mode."""
    mode = min(n, int((n + 1) * q))
    relative = {mode: 1.0}
    if q < 1:
        for m in range(mode, n):
            relative[m + 1] = relative[m] * (n - m) / (m + 1) * q / (1 - q)
            if relative[m + 1] < 1e-18:
                break
        for m in range(mode, 0, -1):
            relative[m - 1] = relative[m] * m / (n - m + 1) * (1 - q) / q
            if relative[m - 1] < 1e-18:
                break
    m = np.array(list(relative))
    mass = np.array(list(relative.values()))
    mass /= mass.sum()
    # Find the first strict upper-tail rejection count by bisection of
    # the incomplete beta function. This does not call the study cutoff.
    alpha = 0.05 if scale == 4 / 3 else 0.049
    left = np.zeros_like(m)
    right = m + 1
    while (right - left > 1).any():
        mid = (left + right) // 2
        reject = betainc(mid, m - mid + 1, 0.5) < alpha / 2
        left = np.where(reject, left, mid)
        right = np.where(reject, mid, right)
    use = right <= m
    k = right[use]
    p = 0.5 + abs(change) / (2 * scale * q)
    success = mass[use] @ betainc(k, m[use] - k + 1, p)
    failure = mass[use] @ betainc(k, m[use] - k + 1, 1 - p)
    return (success, failure) if change else (0.0, success + failure)


def gate_check():
    scales = {"iid_paired": 1, "iid_lean": 2, "iid_sparse8": 8 / 3, "iid_eight": 4 / 3}
    exact = 0
    counts = 0
    limits = {}
    for r in table("simulations"):
        key = r["design"]
        if key == "abstain":
            continue
        counts += 1
        n = int(r["reps"])
        d = float(r["delta"])
        good = round(n * float(r["decisive"]))
        bad = round(n * float(r["wrong"]))
        lo, hi = float(r["success_l99"]), float(r["error_u99"])
        if good:
            assert abs(betainc(good, n - good + 1, lo) - 0.01) < 1e-8
        if bad < n:
            assert abs(betainc(n - bad, bad + 1, 1 - hi) - 0.01) < 1e-8
        if key in scales:
            exact += 1
            lo, hi = conditional_gate(int(r["n"]), float(r["activity"]), d, scales[key])
            close([lo, hi], [float(r["exact_decisive"]), float(r["exact_wrong"])])
        s, w = limits.get(key, (1.0, 0.0))
        limits[key] = (min(s, lo) if abs(d) == 0.01 else s, max(w, hi))
    for row in table("gates"):
        s, w = limits[row["design"]]
        close([s, w], [float(row["min_success"]), float(row["max_wrong"])])
        assert (row["passes"] == "True") == (s >= 0.8 and w <= 0.05)
    print(f"{counts} simulation confidence checks and {exact} enumerated sign laws")


def aggregate_check():
    """No individual logs. Cross-check conditional and new-source summaries."""

    assignment, costs = table("assignment"), table("resources")
    benchmark = {
        (r["roster"], r["task"]): (float(r["paid"]) + 0.08 / 3)
        for r in table("efficiency")
        if r["design"] == "bridge" and float(r["cost_per_call"]) == 0.01
    }
    paired_full = {
        (r["roster"], r["task"]): float(r["fresh_se"])
        for r in assignment
        if r["design"] == "paired" and r["budget"] == "all"
    }
    sd = {}
    for a, c in zip(assignment, costs, strict=True):
        for k in ("roster", "task", "design", "change", "budget", "allocation"):
            assert a[k] == c[k]
        close(float(a["decisive"]) + float(a["wrong"]) + float(a["undecided"]), 1)
        n, g = int(c["bank_n"]), int(c["bank_groups"])
        close(float(c["expected_inputs"]), int(c["assigned_groups"]) * n / g)
        close(float(c["labels"]), float(c["routine"]) + float(c["extra"]))
        close(float(c["price"]), float(c["labels"]) + 0.01 * float(c["calls"]))
        if c["budget"] == "three":
            assert float(c["calls"]) <= n * 3 + 1e-8
            if c["access"] in ("service", "audit", "forced", "shared"):
                assert int(c["assigned_groups"]) == g
        elif c["budget"] == "pilot":
            assert float(c["calls"]) <= n * 8 / 3 + 1e-8
        elif c["budget"] == "price":
            assert float(c["price"]) <= n * benchmark[c["roster"], c["task"]] + 1e-8
        if a["design"] == "paired":
            full = paired_full[a["roster"], a["task"]]
            close(float(a["fresh_se"]) ** 2, full**2 + float(a["exact_sd"]) ** 2)
            if a["budget"] == "all":
                close(float(a["exact_sd"]), 0)
            if n == g:
                m = int(a["assigned_groups"])
                close(float(a["exact_sd"]), full * sqrt(n / m - 1))
        if a["design"] == "abstain":
            continue
        if a["access"] != "bounds":
            close([float(a[k]) for k in ("ident_low", "ident_high")], float(a["delta"]))
        if a["roster"] != "turnover" or a["task"] == "jigsaw" or a["budget"] != "three":
            continue
        sd.setdefault(a["design"], []).append(float(a["exact_sd"]) * 1000)
    print(f"{len(assignment)} matched aggregate records")
    for k in ("bridge", "pairs_fit", "pairs_sd", "pairs_bal", "paired"):
        assert len(sd[k]) == 3
        avg = sum(sd[k]) / 3
        sigma = sqrt(sum(s * s for s in sd[k])) / 3
        print(f"{k} mean SD {avg:.5f}, SD of mean {sigma:.5f}")


def main():
    bank, cfg = fixture(), config()
    mask_check(bank, cfg)
    group_check()
    sign_check()
    counterexamples(bank, cfg)
    stress_check(bank, cfg)
    contamination(bank)
    gate_check()
    aggregate_check()


if __name__ == "__main__":
    main()
