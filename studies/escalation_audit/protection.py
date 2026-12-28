"""Post-result pricing, finite-batch certification and source uncertainty."""

import argparse
from collections import defaultdict

import numpy as np

from .bank import OUT, public
from .comparators import paired_data
from .completion import arm_list, profile
from .feedback import NEW, OLD
from .outcomes import resample, summarize
from .planning import development
from .reviews.minimax_referee import states
from .run import RESULTS, save, verify_aggregate
from .safety import (
    complete_excess,
    excess_signal,
    pair_excess,
    parts,
    row_mixing,
    verify_risk,
    weighted,
)
from .supplement import CAPS
from .veto import certify, minimal, prices

DEST = RESULTS / "protection"


def complete(bank, arm):
    """Only the simulator has a full record. Count each vote request."""
    log = bank.emit(arm)
    c = np.zeros(bank.n, int)
    v = np.zeros((3, bank.n))
    for i in np.flatnonzero(log.handoff):
        loaded = set(arm)

        def ask(k, i=i, loaded=loaded):
            if k in loaded or not log.handoff[i]:
                raise ValueError("duplicate or forbidden request")
            loaded.add(k)
            c[i] += 1
            return int(bank.votes[i, k])

        v[:, i] = parts(arm, tuple(log.votes[i]), int(log.label[i]), ask)
    return v, c


def safety(bank):
    arms, _ = arm_list(0.5)
    y = [complete(bank, a) for a in arms]
    calls = np.array([c for _, c in y])
    v = np.stack([x for x, _ in y], axis=1)
    logs = [bank.emit(a) for a in arms]
    h = np.stack([log.handoff for log in logs])
    wrong = np.stack([bank.wrong(a) for a in arms])
    mid = wrong[:2].mean(axis=0)
    excess = wrong[2:].mean(axis=0) - mid
    if not np.allclose(
        mid + excess,
        [row_mixing(t, r) for t, r in zip(bank.votes, bank.truth, strict=True)],
    ):
        raise ArithmeticError("incorrect mixture count")
    for m in CAPS:
        selected, p = arm_list(m)
        a = slice(2, None) if m == 1 else slice(None)
        z = weighted(v[:, a], m)
        direct = np.divide(
            bank.change(), p @ h[a], out=np.zeros(bank.n), where=(p @ h[a]) > 0
        )
        np.testing.assert_allclose(z, h[a] * direct, rtol=1e-11, atol=1e-12)
        r = profile(bank, "post_early", m, selected, p, z, calls[a], h[a], wrong[a])
        # One review is one cost unit. All price deltas use a 50:50 live comparator.
        add = r["review"] - h[:2].mean()

        def audit_sd(signals, p=p, m=m):
            np.testing.assert_allclose(p @ signals, m * excess, atol=1e-12)
            centered = bank.scaled((signals - excess * m).T)
            return np.sqrt((centered**2 @ p).sum()) / bank.g

        score_sd = pair_sd = None
        if m < 1:
            score_sd = audit_sd(np.stack([excess_signal(log, m) for log in logs]))
            pair_sd = audit_sd(np.stack([pair_excess(log, m) for log in logs]))
        full = np.zeros_like(z)
        for log, sig in zip(logs[a], full, strict=True):
            mask = log.handoff
            sig[mask] = complete_excess(bank.votes[mask], log.label[mask], m)
        full_sd = audit_sd(full)
        yield {
            **r,
            "extra_review": add,
            "extra_loss": 100 * r["extra_wrong"] + add + 0.01 * r["extra_calls"],
            "vs_old": r["wrong"] - wrong[0].mean(),
            "arm_harm_sd": score_sd,
            "pair_harm_sd": pair_sd,
            "full_harm_sd": full_sd,
            "full_harm_calls": 3 + 3 * r["review"],
            "bound_joint": m * 2 / 9 * np.all(h[:2], axis=0).mean(),
            "bound_marginal": m * 2 / 9 * h[:2].mean(axis=1).min(),
            "bound_unconditional": m * 2 / 9,
            "bound_live": (m * 2 / 9) * min(1, r["review"] / (1 - 2 * m / 9)),
        }


def harm_and_bounds(bank, seed):
    arms, _ = arm_list(0.5)
    a, b, kind = paired_data(bank)
    ha, hb = a < 0, b < 0
    midpoint = 0.5 * (bank.wrong(OLD).astype(int) + bank.wrong(NEW))
    mixed = np.stack([bank.wrong(r) for r in arms[2:]]).mean(axis=0)
    diff = 0.5 * (mixed - midpoint)
    status = ha.astype(int) + hb
    s = bank.change() * ((kind == 1) | (kind == 2))
    k = (kind == 3).astype(int)
    if np.any(diff > 1 / 9 * (status == 2) + 1e-12):
        raise ArithmeticError("excess cap")
    values = {
        "neither": diff * (status == 0),
        "one": diff * (status == 1),
        "both": diff * (status == 2),
        "net": diff,
        "both_review": ha * hb * 1.0,
        "vs_old": diff + 0.5 * bank.change(),
        "lower": s - k,
        "upper": s + k,
    }
    r = resample(bank, values, seed, 5000)
    for name, pair in r.items():
        yield {"seed": seed, "metric": name, **summarize(*pair)}


def gains_probability(baseline, weights, f):
    """Exact probability of certifying the right strict sign by random group buys."""
    if not 0 <= f <= 1 or min(weights, default=0) < 0:
        raise ValueError("invalid audit weights")
    if baseline > 0:
        return 1.0
    if baseline + sum(weights) <= 0:
        return 0.0
    dist = np.array([1.0])
    for w in weights:
        if w:
            new = np.zeros(len(dist) + int(w))
            new[: len(dist)] = (1 - f) * dist
            new[w:] += f * dist
            dist = new
    return min(1.0, float(sum(dist[1 - int(baseline) :])))


def certificates(bank):
    """Both endpoints observed on all cases. Information differs only by key access."""
    a, b, kind = paired_data(bank)
    delta = bank.change().astype(int)
    sign = int(np.sign(delta.sum()))
    change = kind != 0
    conflict = kind == 3
    joint = (a < 0) | (b < 0)
    for mode in ("change", "conflict"):
        buy = change if mode == "change" else conflict
        # For the true direction, only a release on the opposite side can
        # make the signed contrast negative. Unknown labels vary freely.
        against = (a >= 0 if sign == 1 else b >= 0) & buy
        base = int(sign * delta[~buy].sum() - against.sum())
        gain = np.bincount(bank.group, weights=sign * delta * buy + against).astype(int)
        for f in (0, 0.1, 0.5, 1.0):
            ok = gains_probability(base, gain, f) if sign else 0.0
            yield {
                "labels_available": "none" if mode == "change" else "union",
                "buy": mode,
                "rate": f,
                "eligible": int(buy.sum()),
                "added": f * buy.sum(),
                "paid_labels": f * buy.sum() + (0 if mode == "change" else joint.sum()),
                "calls": 6 * bank.n,
                "sign": sign,
                "correct": ok,
                "wrong": 0.0,
                "undecided": 1 - ok,
            }


def run():
    if verify_risk(states()) != [0, 0, 4]:
        raise ArithmeticError("bad certificate")
    tables = defaultdict(list)
    frames = list(development()) + [
        public(t, r) for r in ("turnover", "composition") for t in OUT
    ]
    for j, b in enumerate(frames):
        for name, data in [
            ("safety", safety(b)),
            ("contributions", harm_and_bounds(b, 733700 + j)),
            ("certificates", certificates(b)),
            ("veto", prices(b)),
            ("veto_sign", certify(b)),
            ("veto_upper", minimal(b)),
        ]:
            tables[name].extend({"task": b.task, "roster": b.roster, **r} for r in data)
    return tables


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--aggregates", action="store_true")
    args = p.parse_args()
    if args.aggregates:
        verify_aggregate(DEST)
    else:
        save(run(), DEST, args.check)
