"""Costed, prespecified designs. Ordinary estimators take only Feedback objects."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .feedback import (
    DIM,
    EIGHT,
    LEAN,
    LEAN_P,
    LINKS,
    NEW,
    OLD,
    RAW,
    TWENTY,
    Feedback,
    bit,
    lean_score,
    link_term,
    pair_features,
    release,
    shared_term,
)

LINK = (1, 5)
COST_VOTE = 0.01
COST_REVIEW = 1.0
RIDGE = 0.001
ALL = OLD + NEW
PRIMARY = "pairs_fit"


def split_integer(n, p, floor=2):
    """Positive quotas with deterministic ties and a floor only if needed."""
    p = np.asarray(p, float)
    if n < len(p) * floor or min(p) <= 0 or not np.isclose(p.sum(), 1):
        raise ValueError("invalid allocation")
    q = n * p
    base = np.maximum(np.floor(q).astype(int), floor)
    while base.sum() < n:
        base[np.argmax(q - base)] += 1
    while base.sum() > n:
        base[np.argmax(np.where(base > floor, base - q, -np.inf))] -= 1
    return base


def neyman(var, cost, floor):
    # Proportion to SD / sqrt(cost) except at the floor. Positive regularization
    # prevents a zero development cell from excluding a future feedback channel.
    u = np.sqrt(np.maximum(0, var) / cost)
    if not np.any(u):
        return np.ones(len(u)) / len(u)
    free = np.ones(len(u), bool)
    p = np.full(len(u), floor, dtype=float)
    while True:
        p[free] = (1 - p[~free].sum()) * u[free] / u[free].sum()
        low = free & (p < floor)
        if not low.any():
            return p
        p[low] = floor
        free[low] = False


def pilot_weights():
    w = np.zeros((3, 3))
    w[1, 2] = 1
    return w


def link_features(s):
    z = s.caught().astype(float)
    if s.roles == OLD:
        return np.repeat(z, 3, axis=1)
    if s.roles == NEW:
        return -np.tile(z, (1, 3))
    m = np.zeros((len(z), 9))
    m[:, LINKS.index(s.roles)] = z[:, 1] - z[:, 0]
    return m


def basis(s, pair):
    if pair:
        return pair_features(s) * (1.0 if s.roles in (OLD, NEW) else 1 / 9)
    return link_features(s)


def moments(development, roles, pair):
    if tuple(a.task for a in development) != ("strategyqa", "mmlu") or any(
        a.roster != "development" for a in development
    ):
        raise ValueError("fitting is restricted to the two pilot banks")
    cv, price = [], []
    for r in roles:
        mats = []
        costs = []
        for bank in development:
            s = bank.emit(r)
            x = bank.scaled(basis(s, pair))
            mats.append(np.cov(x.T, ddof=1))
            costs.append(COST_VOTE * len(r) + COST_REVIEW * s.handoff.mean())
        cv.append(np.mean(mats, axis=0))
        price.append(np.mean(costs))
    return np.array(cv), np.array(price)


def variance(w, cv):
    return np.maximum(np.einsum("i,aij,j->a", w, cv, w), 0)


def optimize(cv, c, pair):
    # For a fixed p minimize sum of stratum variances/p with covariance
    # cross-terms intact. For fixed weights use floored cost-adjusted allocation.
    # Fixed iteration count. No global optimum is assumed.
    init = RAW if pair else np.full(9, 1 / 9)
    w = init.copy()
    quota = 0.01 if pair else 0.02

    def alloc(v):
        return neyman(variance(v, cv), c, quota)

    for _ in range(16):
        p = alloc(w)
        mat = np.einsum("aij,a->ij", cv, 1 / p)

        def obj(v, mat=mat):
            return float(v @ mat @ v + RIDGE * np.sum((v - init) ** 2))

        fit = minimize(
            obj,
            w,
            jac=lambda v, mat=mat: 2 * mat @ v + 2 * RIDGE * (v - init),
            method="SLSQP",
            bounds=[(1.0, 1.0)] + [(-1.0, 1.0)] * (DIM - 1)
            if pair
            else [(0.01, 1.0)] * 9,
            constraints=[]
            if pair
            else [
                {
                    "type": "eq",
                    "fun": lambda v: v.sum() - 1,
                    "jac": lambda v: np.ones_like(v),
                }
            ],
            options={"ftol": 1e-12, "maxiter": 200},
        )
        if not fit.success:
            raise ArithmeticError(fit.message)
        w = fit.x
    return {"weights": w.tolist(), "p": alloc(w).tolist()}


def learn(development):
    base = pilot_weights().ravel()
    arms = (OLD, NEW, *LINKS)
    cv, c = moments(development, arms, False)
    pcv, pc = moments(development, TWENTY, True)
    j = [0, 1, arms.index(LINK)]
    v = variance(base, cv[j])
    uniform = np.full(9, 1 / 9)
    return {
        "bridge_sd": neyman(v, c[j], 0.05).tolist(),
        "bridge_votes": neyman(v, np.array([3, 3, 2]), 0.05).tolist(),
        "links": optimize(cv, c, False),
        "links_avg": {
            "weights": uniform.tolist(),
            "p": neyman(variance(uniform, cv), c, 0.02).tolist(),
        },
        "pairs_fit": optimize(pcv, pc, True),
        "pairs_sd": {
            "weights": RAW.tolist(),
            "p": neyman(variance(RAW, pcv), pc, 0.01).tolist(),
        },
        "prices": {"link": c.tolist(), "pair": pc.tolist()},
    }


@dataclass(frozen=True)
class Plan:
    name: str
    arms: tuple
    p: tuple
    weights: tuple = ()
    new: tuple = NEW

    def __post_init__(self):
        if (
            len(self.p) != len(self.arms)
            or len(set(self.arms)) != len(self.p)
            or min(self.p) <= 0
            or not np.isclose(sum(self.p), 1)
        ):
            raise ValueError("invalid design")

    @property
    def expected_calls(self):
        return float(np.dot([len(r) for r in self.arms], self.p))

    def score(self, s: Feedback):
        if s.roles not in self.arms:
            raise ValueError("unassigned arm")
        if self.name == "common":
            both = tuple(sorted(set(OLD) & set(self.new)))
            return shared_term(s, both, s.roles == OLD)
        if self.name == "lean":
            return 2 * LEAN_P[LEAN.index(s.roles)] * lean_score(s)
        if self.name in ("eight", "sparse8"):
            sparse = self.name == "sparse8"
            return bit(s, sparse=sparse).astype(float) / (3 if sparse else 6)
        if self.name.startswith("pairs"):
            return basis(s, True) @ self.weights
        if self.name == "forced":
            if len(s.roles) == 3:
                return basis(s, True) @ RAW
            return forced_term(s.roles, s.votes, s.label)
        return link_term(s, np.array(self.weights).reshape(3, 3))


def forced_term(roles, votes, label):
    """A separate, purchased-label comparator. Both agreeing votes also reviewed."""
    if (
        len(roles) != 2
        or len(votes) != len(label)
        or np.any(label < 0)
        or roles[0] // 3 != roles[1] // 3
    ):
        raise ValueError("forced review needs every label")
    return (
        (1 if roles[0] >= 3 else -1)
        * ((release(votes) >= 0) & (votes[:, 0] != label))
        / 3
    )


def plans(cfg, shared_new=(1, 3, 4)):
    x = cfg["allocation"]
    w = tuple(pilot_weights().ravel())
    out = []
    for k in ("bridge", "bridge_sd", "bridge_votes"):
        p = [1 / 3] * 3 if k == "bridge" else x[k]
        out.append(Plan(k, (OLD, NEW, LINK), tuple(p), w))
    for k in ("links_avg", "links", "pairs_sd", "pairs_fit"):
        out.append(
            Plan(
                k,
                TWENTY if k.startswith("pairs") else (OLD, NEW, *LINKS),
                tuple(x[k]["p"]),
                tuple(x[k]["weights"]),
            )
        )
    out.append(Plan("pairs_bal", TWENTY, (1 / 8, 1 / 8) + (1 / 24,) * 18, tuple(RAW)))
    for k in ("eight", "sparse8"):
        out.append(Plan(k, EIGHT, (1 / 8,) * 8))
    from .frontier import design

    for ceiling in (5, 20, 50):
        p0, w0 = design(ceiling / 100)
        out.append(Plan("pairs_cap" + str(ceiling), TWENTY, p0, w0))
    out.append(Plan("lean", LEAN, tuple(LEAN_P)))
    out.append(Plan("common", (OLD, shared_new), (0.5, 0.5), new=shared_new))
    obj = (OLD, NEW) + tuple(r[:2] for r in EIGHT[2:])
    out.append(Plan("forced", obj, (1 / 8,) * 8))
    return {p.name: p for p in out}
