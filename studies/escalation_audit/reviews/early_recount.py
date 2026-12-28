"""Offline independent EA1 recount of deterministic completion and full HT.

Run as a module from the project root. Reuse only the public decoding and group
keys. The functions in completion are the subjects of the checks.
"""

import csv
from functools import cache, cached_property
from itertools import combinations, product
from math import fsum, isclose, sqrt
from pathlib import Path

import numpy as np

from .. import completion as subject
from ..bank import Bank, public

LEFT, RIGHT = (0, 1, 2), (3, 4, 5)
ONE, TWO = (1, 3, 4), (0, 1, 3)
FIXED = (0, 1, 5)
HALVES = tuple(a for a in combinations(range(6), 3) if a[1] < 3 <= a[2])
TRIPLES = tuple(a for a in combinations(range(6), 3) if a not in (LEFT, RIGHT))
ALPHABET = range(-1, 7)  # invalid, truth and up to six distinct wrong answers


def canonical(v, truth):
    names = {-1: -1, truth: 0}
    return tuple(names.setdefault(x, len(names) - 1) for x in v)


def patterns(prefix=()):
    if len(prefix) == 6:
        yield prefix
    else:
        for x in range(-1, max((0, *prefix)) + 2):
            yield from patterns((*prefix, x))


def other(half):
    return tuple(i for i in range(6) if i not in half)


def release(v, arm):
    values = {v[i] for i in arm}
    return values.pop() if len(values) == 1 else -1


@cache
def cube(live, observed, half, endpoint):
    """All outcomes consistent with a handoff. Use the full-key definition."""
    hidden = tuple(sorted((set(LEFT) | set(endpoint)) - set(live)))
    mixed = (half, other(half))

    def payoff(tail):
        v = dict(zip(live + hidden, observed + tail, strict=True))
        if (
            endpoint == RIGHT
            and live in (LEFT, RIGHT)
            and all(release(v, m) == -1 for m in mixed)
        ):
            return 0
        return int(release(v, endpoint) > 0) - int(release(v, LEFT) > 0)

    tails = product(ALPHABET, repeat=len(hidden))
    table = np.fromiter(map(payoff, tails), dtype=np.int8)
    return hidden, table.reshape((len(ALPHABET),) * len(hidden))


@cache
def expected(v, live, half, endpoint):
    if release(v, live) != -1:
        return 0, ()
    # Rename the visible answers first to keep the cache small.
    order = live + tuple(i for i in range(len(v)) if i not in live)
    codes = dict(zip(order, canonical((v[i] for i in order), 0), strict=True))
    hidden, table = cube(live, tuple(codes[i] for i in live), half, endpoint)
    path = []
    for j in hidden:
        # A role is needed iff some two completions varying only there disagree.
        if np.any(table != table[0]):
            path.append(j)
            table = table[codes[j] + 1]
        else:
            table = table[0]
    return int(table), tuple(path)


def configs(endpoint, random=True):
    if endpoint != RIGHT:
        return [(FIXED, LEFT), (FIXED, endpoint)]
    return [
        (h, arm)
        for h in (HALVES if random else (FIXED,))
        for arm in (LEFT, RIGHT, h, other(h))
    ]


def check_paths(rows):
    count = 0
    for endpoint in (RIGHT, ONE, TWO):
        for h, arm in configs(endpoint):
            for v in rows:
                sign, path = expected(v, arm, h, endpoint)
                trace = []

                def read(j, trace=trace, v=v):
                    trace.append(j)
                    return v[j]

                label = 0 if release(v, arm) == -1 else -1
                got = subject.signed_observation(
                    arm, tuple(v[j] for j in arm), label, read, mixed=h, new=endpoint
                )
                assert (got, tuple(trace)) == (sign, path)
                count += 1
    return count


def close(x, y):
    assert isclose(x, y, rel_tol=1e-12, abs_tol=1e-12), (x, y)


class Frame:
    def __init__(self, bank, shared=ONE):
        self.bank = bank
        self.shared = shared
        self.rows = [
            canonical(v, y)
            for v, y in zip(bank.votes.tolist(), bank.truth.tolist(), strict=True)
        ]
        self.group = bank.group
        self.n = len(self.rows)
        self.sizes = np.bincount(self.group)
        self.fields = 0
        self.expected_profiles = {}

    @cached_property
    def actions(self):
        return {
            a: np.array([release(v, a) for v in self.rows])
            for a in (LEFT, RIGHT, self.shared, *TRIPLES, *product(LEFT, RIGHT))
            if max(a) < len(self.rows[0])
        }

    def delta(self, endpoint):
        return (self.actions[endpoint] > 0).astype(int) - (self.actions[LEFT] > 0)

    def moments(self, profile, name, endpoint, arms, p, z, calls):
        d = self.delta(endpoint)
        np.testing.assert_allclose(np.average(z, axis=0, weights=p), d, atol=1e-12)
        totals = np.array([np.bincount(self.group, weights=row) for row in z])
        groups = len(self.sizes)
        # E[T^2] - E[T]^2, independently in each source group, then divide by N^2.
        data = np.bincount(self.group, weights=d)
        variance = (
            np.average(totals**2, axis=0, weights=p) - data**2
        ).sum() / self.n**2
        if groups == 2:
            # Enumerate the complete joint lottery on the small counterexample.
            brute = fsum(
                p[a] * p[b] * ((totals[a, 0] + totals[b, 1]) / self.n - d.mean()) ** 2
                for a, b in product(range(len(p)), repeat=2)
            )
            close(brute, variance)
        ratio = (data - d.mean() * self.sizes) / self.n
        fresh = variance + (ratio @ ratio) * groups / (groups - 1)
        coef = np.average(((z - d.mean()) ** 2).mean(axis=1), weights=p)

        def average(matrix):
            return np.average(np.asarray(matrix).mean(axis=1), weights=p)

        lengths = np.array([len(a) for a in arms])[:, None]
        review = average([self.actions[a] == -1 for a in arms])
        wrong = average([self.actions[a] > 0 for a in arms])
        base = fsum((self.actions[a] > 0).mean() for a in (LEFT, endpoint)) / 2
        price = average(calls + lengths) / 100 + review
        values = {
            "mixed_mass": fsum(
                w for w, a in zip(p, arms, strict=True) if a not in (LEFT, endpoint)
            ),
            "delta": d.mean(),
            "iid_coefficient": coef,
            "assignment_sd": sqrt(max(0, variance)),
            "fresh_se": sqrt(fresh),
            "review": review,
            "wrong": wrong,
            "extra_wrong": wrong - base,
            "live_calls": average(lengths),
            "extra_calls": average(calls),
            "expected_calls": average(calls + lengths),
            "rate_six": average(calls + lengths == 6),
            "calls_product": coef * average(calls + lengths),
            "cost_product": coef * price,
            "known_nonzero": np.count_nonzero(d) / self.n,
            "price": price,
        }
        assert profile["policy"] == name
        for field, value in values.items():
            close(profile[field], value)
        self.fields += len(values)
        if name != "post_link":
            key = (
                self.bank.task,
                self.bank.roster,
                name,
                round(values["mixed_mass"], 10),
            )
            assert key not in self.expected_profiles
            self.expected_profiles[key] = values
        return values

    def early(self, endpoint=RIGHT, random=True):
        cfg = configs(endpoint, random)
        arms = [a for _, a in cfg]
        scores, extra = [], []
        for h, a in cfg:
            pairs = [expected(v, a, h, endpoint) for v in self.rows]
            scores.append([2 * s for s, _ in pairs])
            extra.append([len(path) for _, path in pairs])
        z, calls = np.asarray(scores), np.asarray(extra)
        width = 4 if endpoint == RIGHT else 2
        for start in range(0, len(arms), width):
            assert np.array_equal(
                np.sort(z[start : start + width], axis=0),
                np.repeat(
                    np.sort([np.zeros(self.n), 2 * self.delta(endpoint)], axis=0),
                    width // 2,
                    axis=0,
                ),
            )
        options = {"shared": endpoint != RIGHT, "random": random}
        actual, cost, hand, wrong, roles = subject.check_completion(
            self.bank, **options
        )
        assert arms == roles
        for got, oracle in (
            (actual, z),
            (cost, calls),
            (hand, [self.actions[a] == -1 for a in arms]),
            (wrong, [self.actions[a] > 0 for a in arms]),
        ):
            np.testing.assert_array_equal(got, oracle)
        profile, actual = subject.exact_cost(self.bank, **options)
        np.testing.assert_array_equal(actual, z)
        name = (
            "common_finish"
            if endpoint != RIGHT
            else ("four_random" if random else "four_fixed")
        )
        p = np.repeat(1 / len(arms), len(arms))
        return self.moments(profile, name, endpoint, arms, p, z, calls)

    def full(self, alpha, *, short=False, fixed=False):
        mixed = (
            tuple(product(LEFT, RIGHT))
            if short
            else ((FIXED, other(FIXED)) if fixed else TRIPLES)
        )
        arms = mixed if alpha == 1 else (LEFT, RIGHT, *mixed)
        p = np.array(
            [alpha / len(mixed) if a in mixed else (1 - alpha) / 2 for a in arms]
        )
        hand = np.array([self.actions[a] == -1 for a in arms])
        calls = np.array([(6 - len(a)) * m for a, m in zip(arms, hand, strict=True)])
        d = self.delta(RIGHT)
        q = hand.T.dot(p)
        # Short links are an implementation diagnostic only. Completing a
        # two-vote link can require four deferred responses.
        floor = min(alpha, 1 / 2 - alpha / 6 if short else 1 / 2)
        assert np.all(q[d != 0] >= floor - 1e-12)
        if self.bank.task == "all":
            close(q[d != 0].min(), floor)
        possible = q > 0
        weight = np.zeros(self.n)
        weight[possible] = d[possible] / q[possible]
        got = subject.score_after_handoff(
            arms, p, self.bank.votes[possible], self.bank.truth[possible]
        )
        np.testing.assert_allclose(got, weight[possible], rtol=1e-12, atol=1e-12)
        profile = subject.post(self.bank, alpha, short=short, fixed=fixed)
        name = "post_link" if short else ("post_fixed" if fixed else "post")
        return self.moments(profile, name, RIGHT, arms, p, hand * weight, calls)

    def report(self):
        fixed, random, shared = (
            self.early(random=False),
            self.early(),
            self.early(self.shared),
        )
        for alpha in (0.10, 1 / 3, 0.50, 0.75, 1.0):
            for kwargs in ({}, {"fixed": True}, {"short": True}):
                result = self.full(alpha, **kwargs)
                if alpha == 0.5 and not kwargs:
                    full = result
        d = np.bincount(self.group, weights=self.delta(RIGHT))
        active = np.bincount(self.group, weights=np.abs(self.delta(RIGHT)))
        reviews = np.mean([self.actions[a] == -1 for a in (LEFT, RIGHT)])
        service = random["price"] - (reviews + 0.03) + 100 * random["extra_wrong"]
        print(
            self.bank.roster,
            self.bank.task,
            self.n,
            len(self.sizes),
            "group half-pair SD",
            round(1000 * np.linalg.norm(d) / self.n, 5),
            "groups with multiple nonzero / opposing D",
            np.count_nonzero(active > 1),
            np.count_nonzero(active > np.abs(d)),
            "random change in reviews / total service loss",
            round(1000 * (random["review"] - reviews), 5),
            round(1000 * service, 5),
        )
        for name, values in zip(
            ("fixed", "random", "common", "HT"),
            (fixed, random, shared, full),
            strict=True,
        ):
            print(
                name,
                *(
                    f"{values[k] * 1000:.5f}"
                    for k in (
                        "extra_calls",
                        "review",
                        "rate_six",
                        "extra_wrong",
                        "assignment_sd",
                        "price",
                    )
                ),
            )
        return self.fields


def verify_table(profiles):
    path = Path(__file__).resolve().parents[1] / "results/extension/completion.csv"
    remaining = profiles.copy()
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["roster"] not in {"development", "turnover", "composition"}:
                continue
            if row["policy"] not in {
                "post",
                "post_fixed",
                "four_fixed",
                "four_random",
                "common_finish",
            }:
                continue
            key = (
                row["task"],
                row["roster"],
                row["policy"],
                round(float(row["mixed_mass"]), 10),
            )
            for field, value in remaining.pop(key).items():
                close(value, float(row[field]))
    assert not remaining
    print("saved ProEval numeric fields", sum(map(len, profiles.values())))


def main():
    rows = list(patterns())
    assert len(rows) == 3263
    print("callback paths", check_paths(rows))
    print(
        "per 1000: deferred calls, handoffs, six votes, excess wrong, assignment SD, resource price"
    )
    artificial = Bank(
        "all",
        "constructed",
        np.array(rows),
        np.zeros(len(rows), int),
        np.arange(len(rows)),
        7,
    )
    fields = Frame(artificial).report()
    cancellation = Bank(
        "opposing",
        "constructed",
        np.array([[0, 1, 1, 1, 1, 1], [1, 1, 1, 0, 1, 1], [0, 0, 0, 0, 0, 0]]),
        np.zeros(3, int),
        np.array([0, 0, 1]),
        2,
    )
    fields += Frame(cancellation).report()
    # Four-column synthetic data exercise the two-shared-role code path.
    four = Bank(
        "two_shared",
        "archive",
        np.array(rows)[:, :4],
        artificial.truth,
        artificial.group,
        7,
    )
    two = Frame(four, TWO)
    two.early(TWO)
    fields += two.fields
    print("constructed numeric fields", fields)
    public_fields = 0
    profiles = {}
    for roster, tasks in (
        ("development", ("strategyqa", "mmlu")),
        ("turnover", ("gsm8k", "svamp", "gqa", "jigsaw")),
        ("composition", ("gsm8k", "svamp", "gqa", "jigsaw")),
    ):
        for task in tasks:
            frame = Frame(public(task, roster))
            public_fields += frame.report()
            profiles.update(frame.expected_profiles)
    print("public numeric fields", public_fields)
    assert len(profiles) == 130
    verify_table(profiles)


if __name__ == "__main__":
    main()
