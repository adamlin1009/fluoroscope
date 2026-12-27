"""Synthetic checks for deployment work. No prompts or labeled rows required."""

from fractions import Fraction
from itertools import product
from math import isclose
from unittest import TestCase

if __package__:
    from .cost_oracle import chain, costs
else:
    from cost_oracle import chain, costs


def work():
    def item(t):
        return [1, 0, 0, 10, 2, t]

    return {
        "w0": item(2),
        "w1": item(3),
        "w2": item(5),
        "0.blind": item(3),
        "1.blind": item(9),
        "2.blind": item(1),
        "pooled": item(4),
        **{f"{i}.d{j}": item(7 if i == j else 1) for i in range(3) for j in range(3)},
    }


def test_raw_chain_includes_stop_tokens_and_full_cached_prompt():
    attempt = dict(input_tokens=20, cached=15, output_tokens=2, output_ids=[8, 2], seconds=2)
    retry = dict(input_tokens=8, cached=0, output_tokens=1, output_ids=[2], seconds=5)
    assert chain(dict(attempts=[attempt], layout="newline")) == [1, 0, 1, 20, 2, 2]
    assert chain(dict(attempts=[attempt, retry], vote=None)) == [1, 1, 0, 28, 3, 7]
    for bad in [
        dict(attempts=[]),
        dict(attempts=[attempt, retry, retry]),
        dict(attempts=[attempt, retry], layout="newline"),
        dict(attempts=[dict(attempt, output_tokens=1)]),
        dict(attempts=[dict(attempt, seconds=float("nan"))]),
    ]:
        with TestCase().assertRaises(ValueError):
            chain(bad)


def test_longest_request_then_next_wave_averaged_over_paths():
    out = costs({"drafts": [0, 1, 0]}, work(), Fraction(1, 4))
    # A high diagonal appears in four of six permutations and 19 of 27 IID draws.
    expected = {
        "writer": 5,
        "copy": 10 / 3,
        "gemma": 9,
        "blind_panel": 9,
        "shared": 10 / 3 + 7,
        "pooled": 5 + 4,
        "distributed": 5 + (4 * 7 + 2) / 6,
        "one_reader": 5 + 7,
        "iid": 5 + (19 * 7 + 8) / 27,
        "adaptive": 10,
        "random": 5 + 5 / 4,
    }
    assert out.keys() == expected.keys()
    for k, t in expected.items():
        assert isclose(out[k]["seconds"], t)


def test_latency_tails_against_every_two_speed_grid_and_writer_mask():
    # Direct enumeration here checks the non-enumerative audit calculation.
    # A maximum is a sum of threshold events, even with more than two speeds.
    assignments = list(product(range(3), repeat=3))
    bijections = [a for a in assignments if len(set(a)) == 3]
    data = work()
    for delays in product((1, 7), repeat=9):
        for i, t in enumerate(delays):
            data[f"{i // 3}.d{i % 3}"][5] = t
        for drafts in product((None, 1), repeat=3):
            out = costs({"drafts": drafts}, data, 0)
            for name, options in [("iid", assignments), ("distributed", bijections)]:
                total = sum(
                    max(delays[a], delays[3 + b], delays[6 + c])
                    for a, b, c in options
                    if drafts[a] and drafts[b] and drafts[c]
                )
                assert isclose(out[name]["seconds"], 5 + total / len(options))
            if None not in drafts:
                assert isclose(
                    out["one_reader"]["seconds"],
                    5 + sum(max(delays[i : i + 3]) for i in (0, 3, 6)) / 3,
                )
            assert isclose(
                out["shared"]["seconds"],
                (10 + sum(max(delays[j::3]) for j in range(3) if drafts[j])) / 3,
            )


def test_every_writer_state_and_failed_reader_work():
    data = work()
    # All dispatched reviews fail after a retry. Dispatch and cost still stand.
    for i in range(3):
        for j in range(3):
            data[f"{i}.d{j}"] = [1, 1, 0, 40, 6, 7]
    for drafts in product((None, 0, 1), repeat=3):
        m = 3 - drafts.count(None)
        disputed = m == 3 and len(set(drafts)) > 1
        out = costs({"drafts": drafts}, data, Fraction(1, 4))
        for name, n in {
            "shared": m,
            "distributed": 3 * (m == 3),
            "one_reader": 3 * (m == 3),
            "iid": 3 * (m / 3) ** 3,
            "adaptive": 3 * disputed,
            "random": 0.75 * (m == 3),
        }.items():
            w = 1 if name == "shared" else 3
            expected = {
                "requests": w + n,
                "retries": n,
                "layout": 0,
                "input": w * 10 + n * 40,
                "generated": w * 2 + n * 6,
                "calls": w + 2 * n,
                "tokens": w * 12 + n * 46,
                "seconds": (10 / 3 if w == 1 else 5) + n * 7 / 3,
            }
            assert out[name].keys() == expected.keys()
            for k, value in expected.items():
                assert isclose(out[name][k], value), (name, drafts, k)
        assert out["pooled"]["calls"] == 3 + (m == 3)


def test_random_review_matches_dispatch_count_but_can_differ_in_retries():
    data = work()
    data["0.d1"] = [1, 1, 0, 400, 20, 11]
    data["1.d2"] = [1, 0, 1, 10, 2, 1]
    rows = [
        costs({"drafts": [0, 1, 0]}, data, 0.5),
        costs({"drafts": [1, 1, 1]}, work(), 0.5),
        costs({"drafts": [0, None, 1]}, work(), 0.5),
    ]
    assert rows[0]["adaptive"]["layout"] == 1 / 3
    assert rows[0]["adaptive"]["retries"] == 1 / 3
    assert rows[0]["random"]["retries"] == 1 / 6
    assert rows[1]["adaptive"] == rows[1]["writer"]
    assert rows[2]["random"] == rows[2]["writer"]
    assert sum(r["adaptive"]["requests"] for r in rows) == 12
    assert sum(r["random"]["requests"] for r in rows) == 12
    assert sum(r["adaptive"]["calls"] for r in rows) > sum(r["random"]["calls"] for r in rows)


def test_skip_unconstructable_prompts_only():
    row = {"drafts": [0, None, 1]}
    data = work()
    blocked = {"pooled", "0.d1", "1.d1", "2.d1"}
    slim = {k: v for k, v in data.items() if k not in blocked}
    assert costs(row, slim, 0) == costs(row, data, 0)
    for key in slim:
        with TestCase().assertRaises(ValueError):
            costs(row, {k: v for k, v in slim.items() if k != key}, 0)
    for bad in [-1, 1.1, float("nan")]:
        with TestCase().assertRaises(ValueError):
            costs(row, slim, bad)
