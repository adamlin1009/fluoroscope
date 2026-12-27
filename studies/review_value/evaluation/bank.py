"""First-three decisions, with exact expectations over anonymous assignments."""

from dataclasses import dataclass
from itertools import permutations
from math import comb

import numpy as np

from .schema import LEAVES

COLUMNS = (*LEAVES, "nominal", "latency", "feature_s", "feature_wall_s")
LAT = COLUMNS.index("latency")
TIME = COLUMNS.index("seconds")
USD = COLUMNS.index("usd")
PERM = np.array(list(permutations(range(3))))
READERS = ("llama", "gemma", "mistral")


@dataclass
class Arm:
    mass: np.ndarray  # [correct, wrong, deferred]
    work: np.ndarray  # additional work for interventions, total for standalones


def mass(votes):
    """Last axis is votes. Nulls coded -1 defer the whole assignment."""
    complete = np.all(votes >= 0, axis=-1)
    count = votes.sum(axis=-1) * 2 - votes.shape[-1]
    c = complete * ((count > 0) + 0.5 * (count == 0))
    return np.stack((c, complete - c, ~complete), axis=-1)


def stage(x):
    """Ready replicas run the required requests in parallel."""
    total = x.sum(axis=-2)
    total[..., LAT] = x[..., LAT].max(axis=-1)
    return total


def panel(v, k, shared=False):
    """Average one-to-one permutations, including assignments with failed reads."""
    slots = np.repeat(np.arange(3)[:, None], 3, axis=1) if shared else PERM
    votes = v[:, np.arange(3), slots]
    cost = k[:, np.arange(3), slots]
    return Arm(mass(votes).mean(axis=1), stage(cost).mean(axis=1))


def beta_stop(a, b):
    """Beta(a+1,b+1) tail above one half, a >= b. Exact binomial identity."""
    return sum(comb(a + b + 1, j) for j in range(a + 1)) / (2 ** (a + b + 1)) > 0.95


def extra_actions(votes, k, base, split):
    """Extra draws are used only after the first-three decision to send."""
    n = len(votes)
    zero = np.zeros_like(base.work)
    masses5 = np.zeros_like(base.mass)
    costs5 = zero.copy()
    early = np.zeros_like(base.mass)
    work = zero.copy()
    for i, j, _ in PERM + 3:
        pair = votes[:, [i, j]]
        vote5 = mass(np.column_stack((votes[:, :3], pair)))
        masses5 += vote5
        costs5 += stage(k[:, [i, j]])
        fourth = pair[:, 0]
        invalid = split & (fourth < 0)
        need5 = split & ~invalid & (fourth != base.mass[:, 0])
        decision = np.where(need5[:, None], vote5, base.mass)
        decision[invalid] = (0, 0, 1)
        early += decision
        work += split[:, None] * k[:, i] + need5[:, None] * k[:, j]

    # With the Beta threshold 0.95, even three identical votes cannot suffice.
    # Parallel first three, then the fixed unused slots sequentially, max six.
    ada = base.mass.copy()
    need = base.mass[:, 2] == 0
    cost = zero.copy()
    for step in range(4, 7):
        cost += need[:, None] * k[:, step - 1]
        prefix = votes[:, :step]
        ada[need] = mass(prefix)[need]
        count = prefix.sum(axis=1)
        lead = np.maximum(count, step - count).clip(0, step)
        stop = np.array([beta_stop(a, step - a) for a in range(step + 1)])
        need &= (ada[:, 2] == 0) & ~stop[lead]
    assert ada.shape == (n, 3)
    return {
        "sample6": Arm(mass(votes), stage(k[:, 3:])),
        "sample5": Arm(masses5 / 6, costs5 / 6),
        "stop5": Arm(early / 6, work / 6),
        "adasc": Arm(ada, cost),
    }


class Bank:
    """One task and writer, in canonical source order. No policy uses future cells."""

    def __init__(self, rows, axes, cpu_usd_per_s):
        self.n = len(rows)
        self.group = np.array([r["group"] for r in rows])
        self.fourth = np.array([r["fourth"] is not None for r in rows])
        y = np.array([r["label"] for r in rows], dtype=np.int8)

        def get(key, shape, fill=False):
            fields = []
            bills = []
            for r in rows:
                if fill and r[key] is None:
                    fields.append([None] * shape[0])
                    bills.append([dict.fromkeys(LEAVES, 0)] * shape[0])
                else:
                    fields.append(r[key])
                    bills.append(r["cost"][key])
            bits = np.asarray(fields, dtype=object).reshape((self.n, *shape))
            present = bits != None  # noqa: E711
            votes = np.where(present, bits == y.reshape((self.n,) + (1,) * len(shape)), -1)
            work = np.zeros((*votes.shape, len(COLUMNS)))
            costs = np.asarray(bills, dtype=object)
            for j, name in enumerate(LEAVES):
                work[..., j] = np.fromiter((d[name] for d in costs.flat), float).reshape(
                    votes.shape
                )
            work[..., COLUMNS.index("nominal")] = work[..., 0] > 0
            work[..., LAT] = work[..., TIME]
            return votes.astype(np.int8), work

        v, k = get("drafts", (6,))
        t = v[:, :3]
        self.base = Arm(mass(t), stage(k[:, :3]))
        self.valid = self.base.mass[:, 2] == 0
        self.split = self.valid & (t.min(axis=1) != t.max(axis=1))
        self.unanimous = self.valid & ~self.split
        self.actions = extra_actions(v, k, self.base, self.split)
        self.alone = {
            "writer1": Arm(mass(t[..., None]).mean(axis=1), k[:, :3].mean(axis=1)),
            "writer3": self.base,
        }
        for recovered in (False, True):
            suffix = "_recovered" if recovered else ""
            readers, costs = get("recovered" if recovered else "reads", (3, 6))
            rv, rk = readers[:, :, :3], costs[:, :, :3]
            blind, bk = get("blind" + suffix, (3,))
            solo, sk = get("solo" + suffix, ())
            self.actions["recovered" if recovered else "review"] = panel(rv, rk)
            self.actions["blind" + suffix] = Arm(mass(blind), stage(bk))
            self.actions["solo" + suffix] = Arm(mass(solo[:, None]), sk)
            self.alone["blind" + suffix] = self.actions["blind" + suffix]
            self.alone["solo" + suffix] = self.actions["solo" + suffix]
            if self.fourth.any():
                fv, fk = get("fourth" + suffix, (6,), True)
                for i, name in enumerate(READERS):
                    vv, kk = rv.copy(), rk.copy()
                    vv[:, i] = fv[:, :3]
                    kk[:, i] = fk[:, :3]
                    self.actions["phi_for_" + name + suffix] = panel(vv, kk)
            if recovered:
                continue
            self.complete = self.valid & (rv >= 0).all(axis=(1, 2))
            self.actions["shared"] = panel(rv, rk, True)
            # Monotonicity of majority makes both extreme fills attainable.
            self.floor = panel(np.where(rv < 0, 0, rv), rk).mass[:, 0]
            self.ceiling = panel(np.where(rv < 0, 1, rv), rk).mass[:, 0]
            for i, name in enumerate(READERS):
                self.alone[name] = Arm(mass(blind[:, i : i + 1]), bk[:, i])

        self.review = self.actions["review"]
        self.delta = self.review.mass[:, 0] - self.base.mass[:, 0]
        self.feature = np.zeros_like(self.base.work)
        cpu = np.array([r.get("feature_s", 0) for r in rows], float)
        wall = np.array([r.get("feature_wall_s", x) for r, x in zip(rows, cpu, strict=True)])
        self.feature[:, -2] = cpu
        self.feature[:, -1] = self.feature[:, LAT] = wall
        self.feature[:, USD] = cpu * cpu_usd_per_s
        self.pred = {a: np.array([(r.get("pred") or {}).get(a, 0.0) for r in rows]) for a in axes}
        self.confidence = np.array([r.get("confidence") for r in rows], dtype=float)
        self.wall_proxy = sum("feature_wall_s" not in r for r in rows if r.get("pred"))
        self.scores = {
            "random": np.zeros(self.n),
            "disagreement": self.split.astype(float),
            "confidence": -self.confidence,
            "oracle": np.rint(self.delta * 6),
            **{
                a: self.pred[a]
                for a in axes
                if a not in {"harm", "lost", "wrong", "defer", "panel_failure_raw"}
            },
        }

    def events(self, arm):
        """All are unsigned contributions, except for net correct change."""
        good, error = self.base.mass[:, :2].T
        c, w, d = arm.mass.T
        return {
            "detected": error,
            "corrected": error * c,
            "spoiled": good * w,
            "lost": good * d,
            "error_deferred": error * d,
            "panel_wrong": w,
            "panel_defer": d,
            "net": c - good,
        }
