"""Synthetic crossed layouts with exact edge counts and paired rank effects."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import layout_analysis

    return layout_analysis


def _write(path, items):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def _read(path, *key):
    with path.open() as f:
        data = list(csv.DictReader(f))
    result = {tuple(r[k] for k in key): r for r in data}
    assert len(result) == len(data)
    return result


def _trials(api):
    panel = api.rows()
    strata = list(product("AB", "XY"))
    selected = set()
    for i, label in enumerate(strata):
        cases = sorted({p["case"] for p in panel if (p["named"], p["target"]) == label})
        selected.update(cases[: 2 * i + 1])
    trials = []
    for p in panel:
        conflict = p["w0"] != p["w1"]
        first = p["named"] == p["first"]
        left = p["named"] == (p["w0"] if p["order"] == "01" else p["w1"])
        truth = p["truth"] == "YES"
        for model, (yes, no) in {
            "qwen": (14004, 8996),
            "llama": (14331, 9173),
            "gemma": (17480, 5349),
        }.items():
            # Qwen fails only in one conflict position under the two names.
            # Llama fails elsewhere in selected families, and on second rows
            # for all agreements. Gemma is a zero-margin off-choice control.
            if model == "qwen":
                fail = conflict and first and not left and p["cue"] != "neutral"
            elif conflict:
                fail = p["case"] in selected and not first and left
            else:
                fail = not first
            vote = truth != fail
            tie = model == "gemma"
            trials.append(
                {
                    "model": model,
                    "request_id": p["request_id"],
                    "logp_yes": -1 if vote or tie else -2,
                    "logp_no": -1 if not vote or tie else -2,
                    "top_token": 42 if tie else yes if vote else no,
                }
            )
    return trials[::-1]


def test_paired_layout_effects(api, tmp_path):
    trials, out = tmp_path / "trials.csv", tmp_path / "results"
    _write(trials, _trials(api))
    api.analyze(trials, out)
    counts = _read(out / "counts.csv", "model", "condition")
    by_cue = _read(out / "by_cue.csv", "model", "condition", "cue")
    effects = _read(out / "effects.csv", "model", "metric")
    assert (len(counts), len(by_cue), len(effects)) == (6, 18, 45)
    q = counts["qwen", "conflict"]
    assert q["row_flips"] == q["column_flips"] == q["any_flip"] == "512"
    assert q["false_approvals"] == q["true_rejections"] == "256"
    assert q["all_correct"] == "256" and q["all_wrong"] == "0"
    assert float(q["rank_first_right"]) == pytest.approx(1 / 3)
    assert by_cue["qwen", "conflict", "neutral"]["rank_first_right"] == "1.0"
    assert by_cue["qwen", "conflict", "rival"]["rank_first_right"] == "0.0"
    for metric in ("first_difference", "interaction", "any_flip_difference"):
        row = effects["qwen", metric]
        assert float(row["mean"]) == pytest.approx(2 / 3)
        assert row["lower"] == row["upper"]

    g = counts["gemma", "conflict"]
    assert g["ties"] == g["off_choice"] == "3072"
    assert g["rank_ties"] == "1536"
    assert g["true_rejections"] == "1536" and g["false_approvals"] == "0"
    assert g["all_wrong"] == g["all_correct"] == "384"
    assert g["rank_first_left"] == "0.5"
    a = counts["llama", "agreement"]
    assert a["rank_second_right"] == a["rank_ties"] == ""
    assert a["row_flips"] == "1536" and a["column_flips"] == "0"
    assert a["any_flip"] == "768"
    assert effects["llama", "agreement_accuracy"]["mean"] == "0.5"
    assert effects["llama", "any_flip_difference"]["mean"] == "-0.75"

    # Llama's interaction is one in the first 1/3/5/7 families by stratum.
    # Count these directly in repeated stratified draws.
    choices = np.random.default_rng(107).integers(16, size=(10000, 64))
    draw = (choices < np.repeat([1, 3, 5, 7], 16)).mean(axis=1)
    lo, hi = np.percentile(draw, [2.5, 97.5])
    row = effects["llama", "interaction"]
    assert (float(row["mean"]), float(row["lower"]), float(row["upper"])) == (
        0.25,
        lo,
        hi,
    )


def test_layout_validation(api, tmp_path):
    trials = _trials(api)
    path, out = tmp_path / "trials.csv", tmp_path / "out"
    for change in (
        {"model": "unexpected"},
        {"request_id": "unknown"},
        {"logp_yes": "nan"},
        {"logp_no": 0.1},
        {"top_token": 256000},
        {"top_token": 17480, "logp_yes": -2, "logp_no": -1},
    ):
        _write(path, [{**trials[0], **change}])
        with pytest.raises(ValueError):
            api.analyze(path, out)
    for bad in (trials[:-1], [trials[0], *trials[:-1]]):
        _write(path, bad)
        with pytest.raises(ValueError):
            api.analyze(path, out)
    assert not out.exists()
