"""Exploratory X1 control. Two shared roles with one replacement, fair source coins."""

from math import sqrt

import numpy as np

from .bank import archive
from .completion import logged
from .feedback import OLD, Feedback, release, shared_term
from .x1_cost import FIELDS, traces

OTHER = (0, 1, 3)


def reference(s: Feedback):
    """Positive for the old panel. Needs only the shared votes and referral label."""
    if s.roles not in (OLD, OTHER):
        raise ValueError("expected the two common roles first")
    a = release(s.votes[:, :2])
    caught = (a >= 0) & s.handoff & (a != s.label)
    return (1 if s.roles == OLD else -1) * caught.astype(int)


def statistics(bank):
    """Exact conditional randomization under independent fair endpoint draws per group."""
    if bank.shared_new != OTHER or bank.votes.shape != (bank.n, 4):
        raise ValueError("requires a shared pair and two alternatives")
    common, gated, finish, calls = [], [], [], []
    for arm in (OLD, OTHER):
        signal = bank.emit(arm)
        common.append(shared_term(signal, (0, 1), arm == OLD))
        gated.append(reference(signal))
        f, c = logged(bank, arm, new=OTHER)
        finish.append(f)
        calls.append(c)
        np.testing.assert_array_equal(c, abs(gated[-1]))

    # Independent full-information recount below. It has no input to the scores.
    d = bank.change(OTHER)
    a, b, x, y = bank.votes.T
    same = (a >= 0) & (a == b)
    caught_twice = same & (a != bank.truth) & (x != a) & (y != a)
    shared_errors = ((a >= 0) & (a != bank.truth)).astype(int) + (
        (b >= 0) & (b != bank.truth)
    )

    def totals(v):
        return np.bincount(bank.group, weights=v, minlength=bank.g)

    conflicting = totals(np.abs(d))
    both = totals(caught_twice)
    unusable = totals(~same * shared_errors)
    expected = {
        "original": conflicting + 2 * both + unusable,
        "agreement": conflicting + 2 * both,
        "complete": conflicting,
    }
    values = {}
    for name, (old, new) in zip(expected, (common, gated, finish), strict=True):
        np.testing.assert_array_equal(old + new, d)
        difference = totals(old - new)
        np.testing.assert_array_equal(difference, expected[name])
        values[name + "_ss"] = int(difference @ difference)
        values[name + "_sd"] = np.linalg.norm(difference) / bank.n
        if bank.g > 1:
            # Same counts as the original complete-randomization design.
            m = (bank.g + 1) // 2
            u = (bank.g - m) * totals(old) - m * totals(new)
            values[name + "_quota_sd"] = (
                sqrt(u.var(ddof=1) * bank.g / (m * (bank.g - m))) / bank.n
            )
    lost = 4 * int(both @ (conflicting + both))
    if values["agreement_ss"] - values["complete_ss"] != lost:
        raise ArithmeticError("group variance gap")
    extra = np.sum(calls) / 2
    if extra != conflicting.sum() / 2 + both.sum():
        raise ArithmeticError("call count")
    return {
        "task": bank.task,
        "roster": bank.roster,
        "inputs": bank.n,
        "groups": bank.g,
        "delta": d.mean(),
        "shared_issue": int(same.sum()),
        "nonzero": int(conflicting.sum()),
        "dual_wrong_anchor": int(both.sum()),
        "unusable_errors": int(unusable.sum()),
        "calls_on_referral": extra,
        **values,
    }


def work(bank, cost):
    """Trace-weighted requests with the shared pair in a first parallel batch."""
    if cost.shape != (bank.n, 4, len(FIELDS)) or bank.shared_new != OTHER:
        raise ValueError("wrong cost bank")
    need = release(bank.votes[:, :2]) >= 0
    for policy in ("agreement", "complete", "paired"):
        share = np.ones((bank.n, 4))
        share[:, 2:] = need[:, None] * (1 if policy == "paired" else 0.5)
        if policy == "complete":
            for who, missing in ((OLD, 3), (OTHER, 2)):
                share[:, missing] += 0.5 * np.abs(reference(bank.emit(who)))
        totals = (share[:, :, None] * cost).sum(axis=(0, 1))
        meters = dict(zip(FIELDS, totals, strict=True))
        labels = (
            (bank.actions(OLD) != bank.actions(OTHER)).sum()
            if policy == "paired"
            else (bank.emit(OLD).handoff.sum() + bank.emit(OTHER).handoff.sum()) / 2
        )
        yield {
            "task": bank.task,
            "roster": bank.roster,
            "policy": policy,
            "labels": labels,
            "nominal": share.sum(),
            **meters,
            "tokens": meters["input"] + meters["output"],
        }


def replay():
    costs = traces()
    results, usage = [], []
    for bank in archive():
        results.append(statistics(bank))
        usage.extend(work(bank, costs[bank.task]))
    return {"precision": results, "staged": usage}


if __name__ == "__main__":
    import argparse

    from .run import RESULTS, save, verify_aggregate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--aggregates", action="store_true")
    args = parser.parse_args()
    out = RESULTS / "shared"
    if args.aggregates:
        verify_aggregate(out)
    else:
        save(replay(), out, args.check)
