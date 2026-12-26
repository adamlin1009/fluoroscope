"""Minimize exact sequential calls for a given Boolean vote rule and pilot ballots.

Ballot bits are seated in prior-rank order, least-significant bit first.
The policy can stop only when every completion agrees, including unseen ones.
"""

from functools import cache
from itertools import permutations, product

import numpy as np
from mono_rules import MONOTONE, patterns

ORDERS = np.array(list(permutations(range(5))))
WORDS = np.arange(32)
BIT = 1 << np.arange(5)
VOTES = np.where(WORDS[:, None] & BIT, 1, -1)
PAT, MAJ = patterns(VOTES)
STATES = sorted(product((-1, 0, 1), repeat=5), key=lambda t: t.count(-1))
ROOT = STATES.index((-1,) * 5)
NUM = len(STATES)
TERMINAL = 5


def truth(masks):
    flip = (masks[:, None] & np.where(PAT == 0, 0, 1 << np.maximum(0, PAT - 1))) > 0
    return (MAJ > 0) ^ flip


@cache
def space():
    states = np.array(STATES)
    # A completion can change the output iff flipping at least one free bit can.
    matches = ((states[:, None, :] == -1) | (states[:, None, :] == (VOTES > 0))).all(
        axis=-1
    )
    children = np.zeros((NUM, 6, 2), dtype=int)
    live = np.zeros((NUM, len(MONOTONE), 5), dtype=bool)
    answers = truth(MONOTONE)
    output = np.full((NUM, len(MONOTONE)), -1, dtype=np.int8)
    certificate = np.full((len(MONOTONE), 32), 6, dtype=np.int8)
    for s, state in enumerate(STATES):
        possible = WORDS[matches[s]]
        vals = answers[:, possible]
        fixed = vals.min(axis=1) == vals.max(axis=1)
        output[s, fixed] = vals[fixed, 0]
        leaves = np.ix_(fixed, possible)
        certificate[leaves] = np.minimum(certificate[leaves], 5 - state.count(-1))
        for k in range(6):
            children[s, k] = s
            if k == 5 or state[k] != -1:
                continue
            for v in (0, 1):
                child = state[:k] + (v,) + state[k + 1 :]
                children[s, k, v] = STATES.index(child)
            live[s, :, k] = (vals != answers[:, possible ^ BIT[k]]).any(axis=1)
        if not np.array_equal(live[s].any(axis=1), ~fixed):
            raise ArithmeticError("Faulty terminal test")
    return matches, children, live, output, certificate


def simulate(actions):
    """Replay all 32 complete ballots and check exact outputs."""
    _, children, live, output, cert = space()
    batch = np.arange(len(actions))[:, None, None]
    ids = np.arange(len(MONOTONE))[None, :, None]
    words = WORDS[None, None, :]
    state = np.full((len(actions), len(MONOTONE), 32), ROOT, dtype=np.int16)
    calls = np.zeros_like(state, dtype=np.uint8)
    padded = np.pad(live, ((0, 0), (0, 0), (0, 1)))
    for _ in range(5):
        test = actions[batch, ids, state]
        query = test != TERMINAL
        if not np.array_equal(query, padded[state, ids, test]) or not np.array_equal(
            query, output[state, ids] == -1
        ):
            raise ValueError("Policy stopped early or asked an irrelevant question")
        calls += query
        answer = (words >> test) & 1
        state = children[state, test, answer]
    if (
        not np.all(output[state, ids] == truth(MONOTONE)[None, :, :])
        or (calls < cert).any()
    ):
        raise ArithmeticError("Policy cannot guarantee the stated decision")
    return calls


@cache
def fixed():
    """Solve and check the 120 nonadaptive orders with skip and stop."""
    live = space()[2].transpose(1, 0, 2)
    plan = np.full((len(ORDERS), len(MONOTONE), NUM), TERMINAL, dtype=np.uint8)
    for i, order in enumerate(ORDERS):
        for k in order[::-1]:
            plan[i, live[:, :, k]] = k
    return simulate(plan)


def counts(words):
    if words.ndim != 2 or not np.isin(words, WORDS).all():
        raise ValueError("Expected a ballot matrix indexed by team then prompt")
    hist = np.stack([np.bincount(row, minlength=32) for row in words])
    return hist + hist[:, ::-1]


def policy(hist):
    """Fit an exact tree. Costs count total pilot queries on doubled ballots."""
    if (
        hist.ndim != 2
        or hist.shape[1] != 32
        or (hist < 0).any()
        or not np.issubdtype(hist.dtype, np.integer)
    ):
        raise ValueError("Integer ballot frequencies required")
    matches, children, live, _, _ = space()
    freq = hist @ matches.T
    nt = len(hist)
    nr = len(MONOTONE)
    cost = np.zeros((NUM, nt, nr), dtype=np.int64)
    act = np.full((NUM, nt, nr), TERMINAL, dtype=np.uint8)
    for s in range(NUM):
        for j in range(5):
            if not live[s, :, j].any():
                continue
            left, right = children[s, j]
            if max(left, right) >= s:
                raise ArithmeticError("Partial state order changed")
            value = cost[left] + cost[right] + freq[:, s, None]
            improve = live[s, :, j] & ((act[s] == TERMINAL) | (value < cost[s]))
            np.copyto(cost[s], value, where=improve)
            act[s, improve] = j
        # Check possible informational shortcuts through correlated votes.
        # Even a bit absent from the Boolean rule might predict the other bits.
        for j, known in enumerate(STATES[s]):
            if known == -1:
                left, right = children[s, j]
                if (cost[s] > freq[:, s, None] + cost[left] + cost[right]).any():
                    raise ArithmeticError(
                        "Skipping an irrelevant vote cost extra calls"
                    )
    plan = act.transpose(1, 2, 0).copy()
    calls = simulate(plan)
    if not np.array_equal((calls * hist[:, None, :]).sum(axis=-1), cost[ROOT]):
        raise ArithmeticError("Tree mismatch")
    return cost[ROOT].copy(), calls, plan


def orders(hist):
    """Expected query counts for every procedure by team, rule, and ballot."""
    best, adapt, act = policy(hist)
    f = fixed()
    b = len(hist)
    static = (
        (hist.astype(float) @ f.reshape(-1, 32).T)
        .reshape(b, len(ORDERS), -1)
        .astype(np.int64)
    )
    which = static.argmin(axis=1)
    if (best > static.min(axis=1)).any():
        raise ArithmeticError("Adaptive optimization failed")
    tab = {
        "certificate": np.broadcast_to(space()[-1], adapt.shape),
        "rank": np.broadcast_to(f[0], adapt.shape),
        "fixed": f[which, np.arange(len(MONOTONE))],
        "adaptive": adapt,
    }
    return best, tab, act
