"""Development-only allocation, sample sizing and prospective decision exercises."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, norm

from .bank import DEV, ROLES, public
from .comparators import active_fit
from .design import learn, split_integer
from .exact import SCALES, activity, cutoff, exact_operating
from .profiles import all_profiles
from .randomization import interval, report

HERE = Path(__file__).resolve().parent
DIGEST = {
    "strategyqa": "b5c31921663c3af6fd4bf0d1de8505df3ed335d7c6dcedd9b47b53101bbcef38",
    "mmlu": "9da2611ec941297161887fd44c0980b04b9ea079c77cc1a5f5ee0605210f8909",
}
SHIFTS = (-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02)
EST = (
    "bridge",
    "bridge_sd",
    "links",
    "pairs_fit",
    "pairs_bal",
    "paired",
    "optimal",
    "audit10",
    "common",
)
GATE_Z = float(norm.ppf(0.98))
SIM_REPS = 10000
SEED = 731410
CFG = HERE / "frozen.json"


def development():
    output = []
    for t in DEV:
        bank = public(t, "development")
        data = np.column_stack((bank.truth, bank.votes)).astype(np.int8)
        if hashlib.sha256(data.tobytes()).hexdigest() != DIGEST[t] or bank.n != bank.g:
            raise ValueError("pilot digest or source identity")
        output.append(bank)
    return output


def tilt(d, delta):
    """Preserve total discordance and conditional cell laws. Change the sign mix."""
    if not np.isin(d, (-1, 0, 1)).all():
        raise ValueError("signed contrast expected")
    change = float(abs(d).mean())
    if abs(delta) > change:
        raise ValueError("infeasible tilt")
    q = np.ones(len(d)) / len(d)
    for sign in (-1, 1):
        n = (d == sign).sum()
        if not n:
            raise ValueError("insufficient support")
        q[d == sign] = (change + sign * delta) / (2 * n)
    if not np.isclose(q.sum(), 1.0) or not np.isclose(q @ d, delta):
        raise ArithmeticError("invalid mixture")
    return q


def coeff(p, q):
    mu = p.value @ q
    return float(np.sum((p.value**2 @ q - mu**2) / p.p))


def parameters():
    banks = development()
    base = {
        "version": 1,
        "source_sha256": DIGEST,
        "allocation": learn(banks),
        "active": active_fit(banks),
        "roles": ROLES,
        "shifts": SHIFTS,
        "trials": SIM_REPS,
        "simulation_seed": SEED,
        "replay_seed": 731420,
        "replay_trials": 5000,
        "bootstrap_seed": 731440,
        "bootstrap_reps": 5000,
    }
    needed = {}

    def size(k, var, z):
        n = int(1000 * np.ceil((z + norm.ppf(0.85)) ** 2 * var / 0.01**2 / 1000))
        needed[k] = max(needed.get(k, 0), n)

    for b in banks:
        z = all_profiles(b, base)
        for target in (-0.01, 0.01):
            for k in EST:
                p = z[k]
                weights = tilt(b.change(p.new), target)
                size(k, coeff(p, weights), GATE_Z)
            for k, f in SCALES.items():
                q = tilt(b.change(), target) @ activity(b, k)
                size("iid_" + k, float(f * f * q - target**2), norm.ppf(1 - 0.049 / 2))
    # Direct sharp null calculation supplies the design horizon for the dense gate.
    needed["iid_eight"] = 140000
    return dict(**base, horizons=needed)


def config():
    cfg = json.loads(CFG.read_text())
    if (
        cfg["source_sha256"] != DIGEST
        or tuple(cfg["shifts"]) != SHIFTS
        or cfg["simulation_seed"] != SEED
    ):
        raise ValueError("development lock mismatch")
    return cfg


def finite(x):
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    if isinstance(x, float):
        return round(x, 12)
    return x


def lock():
    base = (
        json.dumps(finite(parameters()), indent=2, allow_nan=False, sort_keys=True)
        + "\n"
    )
    if CFG.exists():
        if CFG.read_text() != base:
            raise RuntimeError(
                "re-fit differs from fixed configuration, refusing overwrite"
            )
    else:
        with CFG.open("x") as f:
            f.write(base)
    return config()


def operating(rng, p, w, n, reps, delta):
    # Draw exact multinomial counts without materializing 100k sources per replay.
    counts = split_integer(n, p.p)
    means = np.zeros(reps)
    var = np.zeros(reps)
    for z, num in zip(p.value, counts, strict=True):
        alphabet, i = np.unique(z, return_inverse=True)
        freq = np.bincount(i, weights=w)
        draw = rng.multinomial(num, freq / freq.sum(), size=reps)
        m = draw @ alphabet / num
        means += m
        var += np.maximum(0, (draw @ (alphabet**2) / num - m**2) / (num - 1))
    lo, hi = interval(means, var, means, var, z=GATE_Z)
    return report(means, lo, hi, delta)


def sign_sim(rng, n, q, k, delta, reps):
    scale = SCALES[k]
    active = rng.binomial(n, q, reps)
    win = rng.binomial(active, 0.5 + delta / (2 * q * scale))
    count = np.unique(active)
    cutoff_table = cutoff(count, 0.05 if k == "eight" else 0.049)
    cutoff_values = cutoff_table[np.searchsorted(count, active)]
    pos = win >= cutoff_values
    neg = win <= active - cutoff_values
    ok = (pos & (delta > 0)) | (neg & (delta < 0))
    a, b, c = exact_operating(n, delta, q, k)
    center = scale * (2 * win - active) / n
    return {
        "decisive": float(ok.mean()),
        "wrong": float(((pos | neg) & ~ok).mean()),
        "undecided": float((~(pos | neg)).mean()),
        "retain_old_regret": abs(delta) * (1 - neg.mean() if delta < 0 else neg.mean()),
        "delta": delta,
        "activity": q,
        "exact_decisive": a,
        "exact_wrong": b,
        "exact_undecided": c,
        "bias": center.mean() - delta,
        "sd": center.std(ddof=1),
    }


def trials(cfg):
    rows = []
    for i, b in enumerate(development()):
        profiles = all_profiles(b, cfg)
        activity_by_design = {k: activity(b, k) for k in SCALES}
        for j, d in enumerate(SHIFTS):
            for l, (key, n) in enumerate(sorted(cfg["horizons"].items())):
                seed = SEED + 10000 * i + 100 * j + l
                rng = np.random.default_rng(seed)
                if key.startswith("iid_"):
                    k = key[4:]
                    prob = tilt(b.change(), d)
                    q = float(np.clip(prob @ activity_by_design[k], 0, 1))
                    if k == "eight":
                        q = 1.0
                    r = sign_sim(rng, n, q, k, d, SIM_REPS)
                    cf = SCALES[k] ** 2 * q - d * d
                else:
                    p = profiles[key]
                    prob = tilt(b.change(p.new), d)
                    r = operating(rng, p, prob, n, SIM_REPS, d)
                    cf = coeff(p, prob)
                ok = round(SIM_REPS * r["decisive"])
                bad = round(SIM_REPS * r["wrong"])
                rows.append(
                    dict(
                        task=b.task,
                        design=key,
                        n=n,
                        reps=SIM_REPS,
                        seed=seed,
                        coefficient=cf,
                        success_l99=0
                        if not ok
                        else beta.ppf(0.01, ok, SIM_REPS - ok + 1),
                        error_u99=1
                        if bad == SIM_REPS
                        else beta.isf(0.01, bad + 1, SIM_REPS - bad),
                        **r,
                    )
                )
            rows.append(
                {
                    "task": b.task,
                    "design": "abstain",
                    "delta": d,
                    "n": 0,
                    "reps": SIM_REPS,
                    "decisive": 0.0,
                    "wrong": 0.0,
                    "undecided": 1.0,
                    "retain_old_regret": max(-d, 0),
                }
            )
    return rows


def gates(rows):
    out = []
    for k in sorted({r["design"] for r in rows} - {"abstain"}):
        rr = [r for r in rows if r["design"] == k]
        exact = k.startswith("iid_")
        p = min(
            r["exact_decisive" if exact else "success_l99"]
            for r in rr
            if abs(r["delta"]) == 0.01
        )
        w = max(r["exact_wrong" if exact else "error_u99"] for r in rr)
        out.append(
            {
                "design": k,
                "n": rr[0]["n"],
                "criterion": "enumerated" if exact else "MC bounds",
                "min_success": p,
                "max_wrong": w,
                "passes": bool(p >= 0.8 and w <= 0.05),
            }
        )
    return out


if __name__ == "__main__":
    print(lock()["horizons"])
