"""Potential observable scores for disjoint assigned arms, built by a simulator.

Only the simulator can construct competing policies and check their targets.
The estimator gets slices of the actual logged score for each allocated arm.
"""

from dataclasses import dataclass

import numpy as np

from .comparators import (
    Paired,
    active_quotas,
    calls_until_disagree,
    expose,
    paired_data,
)
from .design import COST_REVIEW, COST_VOTE, forced_term, plans
from .feedback import NEW, OLD

FIELDS = (
    "calls",
    "routine",
    "labels",
    "extra",
    "analytic",
    "intermediate",
    "middle_reviews",
    "middle_wrong",
    "wrong",
    "joint",
    "conflicts",
    "sequential",
)


@dataclass
class Profile:
    name: str
    p: np.ndarray
    value: np.ndarray
    radius: np.ndarray
    costs: np.ndarray
    new: tuple
    access: str

    def __post_init__(self):
        if (
            len(self.p) != len(self.value)
            or self.value.shape != self.radius.shape
            or self.costs.shape != (len(self.p), len(FIELDS))
        ):
            raise ValueError("misaligned log")
        if (
            min(self.p) <= 0
            or not np.isclose(self.p.sum(), 1)
            or not np.isfinite(self.value).all()
            or np.any(self.radius < 0)
        ):
            raise ValueError("invalid score")
        self.p = self.p / self.p.sum()

    def resources(self, p=None):
        v = dict(zip(FIELDS, (self.p if p is None else p) @ self.costs, strict=True))
        v["price"] = COST_VOTE * v["calls"] + COST_REVIEW * v["labels"]
        v["price_no_routine"] = COST_VOTE * v["calls"] + COST_REVIEW * v["extra"]
        return v

    @property
    def interval(self):
        return self.access == "bounds"

    def verify(self, bank):
        delta = bank.change(self.new)
        v = self.value.sum(axis=0)
        u = self.radius.sum(axis=0)
        if np.any(abs(v - delta) > u + 2e-10) or (not self.interval and np.any(u)):
            raise AssertionError("expected score differs from full-information target")
        return delta


def usage(calls, **kw):
    if set(kw) - set(FIELDS):
        raise ValueError("unknown field")
    return [
        float(np.mean(x))
        for x in (
            calls,
            *(kw.get(k, 0) for k in FIELDS[1:-1]),
            kw.get("sequential", calls),
        )
    ]


def service(bank, plan):
    vals = []
    costs = []
    for r in plan.arms:
        middle = r not in (OLD, plan.new)
        if plan.name == "forced" and len(r) == 2:
            z = forced_term(r, bank.votes[:, r], bank.truth)
            # A forced abstention pays for every label, even perfect agreement.
            h = 1
            extra = (bank.actions(r) >= 0).mean()
            costs.append(
                usage(
                    2,
                    routine=1 - extra,
                    labels=1,
                    extra=extra,
                    analytic=1,
                    intermediate=1,
                    middle_reviews=1,
                    wrong=0,
                    middle_wrong=0,
                )
            )
        else:
            s = bank.emit(r)
            z = plan.score(s)
            h = s.handoff.mean()
            wrong = bank.wrong(r).mean()
            costs.append(
                usage(
                    len(r),
                    routine=h,
                    labels=h,
                    analytic=h,
                    intermediate=middle,
                    middle_reviews=h * middle,
                    middle_wrong=wrong * middle,
                    wrong=wrong,
                )
            )
        vals.append(z)
    return Profile(
        plan.name,
        np.array(plan.p),
        np.array(vals),
        np.zeros_like(vals),
        np.array(costs),
        plan.new,
        "forced"
        if plan.name == "forced"
        else ("shared" if plan.name == "common" else "service"),
    )


def paired(bank, mode, cfg):
    new = bank.shared_new if mode == "common_pair" else NEW
    a, b, h = paired_data(bank, new)
    changed = h != 0
    joint = (a < 0) | (b < 0)
    one = (h == 1) | (h == 2)
    conflict = h == 3
    calls = len(set(OLD + new))
    before = calls_until_disagree(bank.votes[:, OLD])
    seq = before + calls_until_disagree(bank.votes[:, new]) if new == NEW else calls
    bounds = mode in ("shadow", "union")
    prob = []
    v = []
    rad = []
    res = []

    def add(f, w, mask, routine, extra, r=0):
        prob.append(f)
        v.append(w)
        rad.append(np.broadcast_to(r, w.shape))
        res.append(
            usage(
                calls,
                routine=routine,
                labels=mask,
                extra=extra,
                analytic=mask & changed,
                joint=joint,
                conflicts=conflict,
                sequential=seq,
            )
        )

    def log(mask):
        return Paired(a, b, expose(bank.truth, mask), mask)

    if mode == "shadow":
        for e in (a, b):
            mask = e < 0
            add(0.5, log(mask).value(), mask, mask, 0, conflict * 0.5)
    elif mode == "union":
        add(1.0, log(joint).value(), joint, joint, 0, conflict * 1.0)
    elif mode == "shadow_fix":
        for e in (a, b):
            mask = (e < 0) | conflict
            add(0.5, log(mask).value() * np.where(one, 1.0, 0.5), mask, e < 0, conflict)
    elif mode in ("optimal", "scarce"):
        p = cfg["active"][mode]
        for f, u in active_quotas(p):
            mask = np.array(p)[h] > u
            z = log(mask).active(p, cfg["active"]["center"])
            add(f, f * z, mask, mask & joint, mask & conflict)
    elif mode in ("paired", "common_pair", "paired_full"):
        mask = changed if mode != "paired_full" else (changed | joint)
        add(1.0, log(mask).value(), mask, mask & joint, conflict)
    else:
        raise ValueError(mode)
    return Profile(
        mode,
        np.array(prob),
        np.array(v),
        np.array(rad),
        np.array(res),
        new,
        "bounds" if bounds else "paired",
    )


def random_audit(bank, cfg, f, adjust, name):
    """Random, fixed-quota audits by source. Always pay for routine reviews."""
    if not 0 < f <= 1:
        raise ValueError("audit fraction")
    v = []
    p = []
    cost = []
    for j, r in enumerate((OLD, NEW)):
        x = bank.actions(r)
        h = x < 0
        m = cfg["active"]["release_risk"][j] * (~h) if adjust else np.zeros(len(h))
        sign = 2 * j - 1
        if f < 1:
            p.append((1 - f) / 2)
            v.append(sign * (1 - f) * m)
            cost.append(
                usage(3, routine=h, labels=h, extra=0, analytic=0, wrong=bank.wrong(r))
            )
        p.append(f / 2)
        # On this stratum every automatic action is purchased. Routine labels
        # still count even though the direct comparison doesn't need them.
        d = (~h) & (x != bank.truth)
        v.append(sign * (d.astype(float) - (1 - f) * m))
        cost.append(
            usage(3, routine=h, labels=1, extra=~h, analytic=~h, wrong=bank.wrong(r))
        )
    return Profile(
        name, np.array(p), np.array(v), np.zeros_like(v), np.array(cost), NEW, "audit"
    )


def all_profiles(bank, cfg):
    designs = plans(cfg, bank.shared_new)
    if bank.roster == "archive":
        out = [service(bank, designs["common"]), paired(bank, "common_pair", cfg)]
    else:
        out = [service(bank, p) for p in designs.values()]
        out.extend(
            paired(bank, mode, cfg)
            for mode in (
                "paired",
                "paired_full",
                "optimal",
                "scarce",
                "shadow",
                "shadow_fix",
                "union",
                "common_pair",
            )
        )
        for i in (5, 10, 15, 100):
            out.append(random_audit(bank, cfg, i / 100, False, f"audit{i}"))
        out.append(random_audit(bank, cfg, 0.1, True, "adjust10"))
        # Equal expected total labels, analytical budget comparison. Uses only
        # unlabeled escalation rates. Not offered as an adaptive live rule.
        level = next(x for x in out if x.name == "pairs_fit").resources()["labels"]
        base = np.mean([np.mean(bank.actions(a) < 0) for a in (OLD, NEW)])
        if base < level < 1:
            f = (level - base) / (1 - base)
            out.append(random_audit(bank, cfg, f, True, "equal_labels"))
    for profile in out:
        profile.verify(bank)
    return {p.name: p for p in out}
