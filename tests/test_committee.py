"""HELM-derived task replay and independent enumerations of tiny panels."""

from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def modules():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import committee_math as calc
        import committee_source as source
        import replay_committee as replay

        yield calc, source, replay


@pytest.mark.parametrize(
    "task,text,vote",
    [
        ("boolq", "  YES, it does.", "1"),
        ("boolq", "no.", "0"),
        ("boolq", "yes or no", "?"),
        ("boolq", "nobody", "?"),
        ("boolq", "Yes yes", "1"),
        ("boolq", None, "?"),
        ("imdb", "Positive!", "1"),
        ("imdb", "negative", "0"),
        ("imdb", "Not negative", "?"),
        ("imdb", "Positive/negative", "?"),
        ("imdb", "positively", "?"),
    ],
)
def test_vote(modules, task, text, vote):
    assert modules[1].parse_vote(task, text) == vote


def test_only_unperturbed_and_matched(modules, monkeypatch):
    _, src, _ = modules
    monkeypatch.setattr(src, "LIMIT", 2)
    a = {
        "id": "x",
        "split": "valid",
        "input": {"text": "passage\nQuestion: one"},
        "references": [{"output": {"text": "Yes"}, "tags": ["correct"]}],
    }
    b = {**a, "id": "y", "input": {"text": "passage\nQuestion: two"}}
    extra = {**b, "perturbation": {"name": "noise"}}
    token, ids = src.items("boolq", [a, b, extra])
    assert src.items("boolq", [b, a])[0] == token
    assert ids["x"][1] == ids["y"][1]
    c = {**a, "input": {"text": "changed\nQuestion: one"}}
    assert src.items("boolq", [c, b])[0] != token
    with pytest.raises(ValueError, match="Repeated"):
        src.items("boolq", [a, a])
    pred = {"instance_id": "x", "predicted_text": "yes", "train_trial_index": 0}
    rows = list(
        src.responses(
            "boolq", ids, 1, [pred, {**pred, "perturbation": {"name": "noise"}}]
        )
    )
    assert rows[0]["missing"] == 1 and sorted(rows[0]["votes"]) == ["1", "?"]
    with pytest.raises(ValueError, match="Unexpected"):
        list(src.responses("boolq", ids, 1, [pred, pred]))


def toy(calc):
    y = np.array([1, 1, 0, 0, 1, 0, 0, 1])
    x = np.tile(y[:, None], (1, 6))
    x[0, 2:] = 0
    x[1, 1] = 0
    x[2, :2] = 1
    x[3, 1:3] = 1
    x[6, 4] = 1
    return calc.Panel(
        "boolq", tuple("ABCDEF"), tuple("aabccd"), tuple("uudghxyz"), x, y
    )


def literal(panel, distinct, shuffled):
    totals = defaultdict(float)
    groups = defaultdict(list)
    for m, tag in enumerate(panel.providers):
        groups[tag].append(m)
    m = len(panel.models)
    for h, i, j in permutations(range(m), 3):
        if distinct:
            tags = [panel.providers[k] for k in (h, i, j)]
            if len(set(tags)) != 3:
                continue
            weight = 1 / (
                len(groups[tags[0]]) * len(groups[tags[1]]) * len(groups[tags[2]])
            )
        else:
            weight = 1
        for case, (truth, row) in enumerate(zip(panel.truth, panel.votes, strict=True)):
            indices = np.flatnonzero(panel.truth == truth) if shuffled else [case]
            for k in indices:
                w = weight / len(indices)
                hint = int(panel.votes[k, h])
                both = int(row[i]) + int(row[j])
                f, g = (both + hint >= 2), (both + (1 - hint) >= 2)
                totals["n"] += w
                totals["actual"] += w * int(f != hint)
                totals["opposite"] += w * int(g != 1 - hint)
                totals["advice"] += w * int(truth == hint)
                totals["review"] += w * int(truth == f)
    return (
        100
        * np.array([totals[k] for k in ("actual", "opposite", "advice", "review")])
        / totals["n"]
    )


@pytest.mark.parametrize("distinct", [False, True])
def test_enumerated_and_vectorized_agree(modules, distinct):
    calc, _, replay = modules
    p = toy(calc)
    rows, models, _ = calc.evaluate(p, distinct=distinct, by_model=True)
    if not distinct:
        replay.recount(p, rows)
    assert len(models) == 12
    for j, row in enumerate(rows):
        assert literal(p, distinct, j) == pytest.approx(
            [
                row[k]
                for k in (
                    "override_pct",
                    "opposite_override_pct",
                    "adviser_pct",
                    "majority_pct",
                )
            ]
        )
    assert rows[0]["adviser_pct"] == pytest.approx(rows[1]["adviser_pct"])


def test_weighted_reassignment_refits_class_rates(modules):
    calc, _, _ = modules
    p = toy(calc)
    ids = np.array([0, 0, 1, 1, 2, 3, 3, 3, 4, 5, 7])
    w = np.bincount(ids, minlength=len(p.truth))[None, :] / len(ids)
    expanded = calc.Panel(
        p.task,
        p.models,
        p.providers,
        tuple(np.array(p.clusters)[ids]),
        p.votes[ids],
        p.truth[ids],
    )
    x = calc.weighted(calc.resampling_inputs(p), w)[0]
    for j, row in enumerate(calc.evaluate(expanded)[0]):
        assert x[j] == pytest.approx(
            [row[k] for k in ("gain_pp", "estimate_pp", "bias_pp")]
        )
    assert x[2] == pytest.approx(x[0] - x[1])
