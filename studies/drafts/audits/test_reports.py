"""Synthetic reporting tests. No real ballots, labels, or predictions are used."""

import random
import statistics as stats
from collections import Counter
from copy import deepcopy
from itertools import permutations

import pytest
from PIL import Image

from common import MODELS, READERS, TASKS, N
from figures import draw
from metrics import batch_summary, unsigned_statistics, workflow_costs
from report import diagnostic_rows, note

ROLES = (*MODELS, "pooled")


def fake_batch(role, i, t):
    keys = {"qwen": ("w0", "w1", "w2"), "pooled": ("pooled",)}.get(
        role, ("d0", "d1", "d2", "blind", "no", "yes")
    )
    rng = random.Random(f"fabricated-{i}-{role}-{t}")
    s = 5.4 + (rng.random() - 0.5) + i / N if t == "tabfact" else 2.5 + rng.random()
    response = rng.choice([0, 1])
    record = {
        "id": f"invented:{t}:{i}",
        "calls": {},
        "wall_s": s,
        "parallel_decode": role in READERS,
        "prefill_s": 0.4,
        "prefix_tokens": 19,
        "metal_peak": 10900000000,
    }
    for k in keys:
        v = 1 - response if rng.random() < 0.11 else response
        a = {
            "answer": v,
            "input_hash": "invented",
            "output_ids": [39, v],
            "wall_s": 1 + rng.random(),
            "input_tokens": 512,
            "output_tokens": 30,
            "cached_tokens": 19,
            "eos": True,
        }
        record["calls"][k] = {
            "vote": v,
            "delivered": f"invented-{v}-{rng.randint(1, 20)}",
            "attempts": [a],
        }
    return record


def fake_cases(t, n):
    return [dict({r: fake_batch(r, i, t) for r in ROLES}, group=f"mock-{t}-{i}") for i in range(n)]


def test_total_counts_and_projection():
    cases = fake_cases("tabfact", 16)
    example = cases[0]
    c = example["qwen"]["calls"]["w0"]
    c["vote"] = c["delivered"] = None
    c["attempts"].append(dict(c["attempts"][0], answer=None))
    for model in READERS:
        del example[model]["calls"]["d0"]
    example["pooled"]["calls"] = {}
    for role in ROLES:
        example[role]["calls"].get("d2", {})["layout"] = "newline"
    out = unsigned_statistics(cases)
    assert out["complete"] == 15 and out["complete_writer"] == 15
    assert out["groups"] == 16
    flattened = [x[r] for x in cases for r in ROLES]
    measured = batch_summary(flattened)
    assert measured["layout_only"] == 3
    assert measured["requests"] == 16 * 22 - 4 and measured["repairs"] == 1
    assert measured["failed"] == 1
    assert measured["unique_input"] == 19 * len(flattened) + (measured["requests"] + 1) * (512 - 19)
    costs = {d["policy"]: d for d in workflow_costs(cases, "llama")}
    assert costs["shared"]["defers"] == pytest.approx(1 / 48)
    assert costs["iid"]["defers"] == pytest.approx((1 - (2 / 3) ** 3) / 16)
    assert costs["distributed"]["defers"] == costs["pooled"]["defers"] == 1 / 16
    assert costs["shared"]["nominal"] == costs["pooled"]["nominal"] == 4
    assert costs["distributed"]["nominal"] == 6
    assert costs["shared"]["layout_only"] == costs["distributed"]["layout_only"] == 1 / 16
    assert costs["shared"]["retries"] == pytest.approx(1 / 48)
    assert costs["pooled"]["attempts"] == 4
    assert costs["writer_vote"]["attempts"] == 3 + 1 / 16


def test_independent_unsigned_recount():
    x = fake_cases("boolq", N)

    def measures(g):
        verdict = lambda slots: (
            sum(g[m]["calls"][f"d{k}"]["vote"] for m, k in zip(READERS, slots, strict=True)) >= 2
        )
        return abs(
            sum(verdict(slots) for slots in permutations(range(3)))
            - 2 * sum(verdict([j] * 3) for j in range(3))
        )

    counts = Counter(map(measures, x))
    p = unsigned_statistics(x)
    assert p["absolute_counts"] == [counts[j] for j in range(3)]
    assert p["pilot_absolute_effect_ceiling_pp"] == pytest.approx(
        100 * sum(map(measures, x)) / (N * 6)
    )
    assert p["nonzero_complete"] <= p["at_least_two"]
    flipped = deepcopy(x)
    for row in flipped:
        for name in ROLES:
            for c in row[name]["calls"].values():
                c["vote"] = 1 - c["vote"]
    assert unsigned_statistics(flipped) == p


def fabricated_report(directory):
    data = {
        "tasks": {},
        "reader": "mistral",
        "fixture": True,
        "runtime_s": 6070.5,
        "freeze": "a" * 64,
        "planned": {
            "hours_inference": 30.1,
            "hours_with_pilot_overhead": 31.1,
            "hours_using_later_cases_only": 29.4,
            "fresh": 5100,
            "fresh_calls": 5100 * 22,
            "calls_observed_rate": 112211.5,
            "total_tokens_projected": 75615984.4,
        },
    }
    from opportunity import opportunity

    tables = {"workflows": [], "models": [], "stages": [], "opportunity": {}}
    batches = []
    repeat = []
    for t in TASKS:
        xs = fake_cases(t, N)
        tables["opportunity"][t] = opportunity(xs)
        p = unsigned_statistics(xs)
        w = [it[r] for it in xs for r in ROLES]
        repeat.extend(xs[0][r] for r in ROLES)
        batches.extend(w)
        durations = [sum(it[r]["wall_s"] for r in ROLES) for it in xs]
        data["tasks"][t] = {
            "planning": p,
            "measured": batch_summary(w),
            "fresh": p["planned_after_cap"],
            "complete_at_pilot_rate": p["planned_after_cap"],
            "seconds_per_item": stats.fmean(durations),
            "fresh_calls": p["planned_after_cap"] * 22,
            "projected_hours": 13.123,
            "technical_s": durations[0],
            "expansion_s": durations[1],
            "p95_s": max(durations),
            "median_s": stats.median(durations),
        }
        tables["workflows"].extend(
            dict(task=t, **row) for row in workflow_costs(xs, data["reader"])
        )
        tables["models"].extend(
            dict(task=t, role=m, **batch_summary([it[m] for it in xs])) for m in ROLES
        )
    data["all"] = batch_summary(batches)
    data["repeats"] = batch_summary(repeat)
    data["total_measured_calls"] = data["all"]["requests"] + data["repeats"]["requests"]
    intake = {"report": {"corpora": {t: {"eligible_groups": 9000} for t in TASKS}}}
    rows = diagnostic_rows(data, intake)
    lock = {
        "roster_locked_at": "2000-01-01T00:00:00Z",
        "selection_opened_at": "2000-01-01T00:00:01Z",
        "seal": data["freeze"],
    }
    assert len(rows) == 2 and data["total_measured_calls"] == 22 * (2 * N + 2)
    text = note(data, tables, rows, lock, "Fabricated check only.")
    assert "Fabricated check only." in text
    draw(directory, data, tables, rows, lock)
    assert (directory / "pilot.pdf").read_bytes().startswith(b"%PDF")
    for i in (1, 2, 3, 4):
        with Image.open(directory / f"pilot-{i}.png") as pic:
            assert pic.size == (2550, 3300) and all(abs(v - 300) < 0.05 for v in pic.info["dpi"])


def test_report_build(tmp_path):
    fabricated_report(tmp_path)


def test_completion_spread_is_label_invariant():
    x = fake_cases("tabfact", 1)
    # Two stable opposing outcomes are neutral to the missing cell.
    for i, model in enumerate(READERS):
        for j in range(3):
            x[0][model]["calls"][f"d{j}"]["vote"] = int(i == 1)
    x[0]["llama"]["calls"]["d0"]["vote"] = None
    assert unsigned_statistics(x)["completion_width_pp"] == 0
    x[0]["gemma"]["calls"]["d0"]["vote"] = 0
    width = unsigned_statistics(x)["completion_width_pp"]
    assert width == pytest.approx(100 / 3)
    for model in READERS:
        for j in range(3):
            c = x[0][model]["calls"][f"d{j}"]
            if c["vote"] is not None:
                c["vote"] = 1 - c["vote"]
    assert unsigned_statistics(x)["completion_width_pp"] == width
