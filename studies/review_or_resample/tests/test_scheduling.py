"""Fabricated sources for the identity, data-isolation and timing boundary."""

from copy import deepcopy
from itertools import permutations
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from binding import BASE_PANEL, W
from scheduling import ADDITIONAL, construct_ids, render, slots
from slot_wire import fingerprint, plans, verify_wire
import forecast


def fabricated(n=6):
    data = [
        dict(
            id=str(i),
            group="triple" + str(i // 3),
            corpus="stints",
            phi=i < 3,
            task=f"Is number {i} written here?",
        )
        for i in range(n)
    ]
    routes = {d["group"]: dict(anchor=d["id"], phi=d["phi"]) for d in data[::3]}
    deliveries = {
        (w, d["id"]): [f"Draft {w} {d['id']} {i}.\nVERDICT YES" for i in range(6)]
        for d in data
        for w in W
    }
    return data, routes, deliveries


def test_schedule_transport():
    data, routes, deliveries = fabricated()
    ids, _ = construct_ids(data)
    assert construct_ids(data[::-1])[0] == ids
    issued = set()
    for d in data:
        uid = d["id"]
        for m in W:
            row = render(d, routes, m, ids[m][uid])
            verify_wire([row], "probe", m)
            prompts = {k: (q, s) for k, q, s in plans(row, m, "evaluation")}
            issued.update(s for q, s in prompts.values())
            [(key, t, seed)] = plans(row, m, "probe")
            assert t != prompts["w0"][0] and seed == prompts["w0"][1] and key == "perturbed"
        for m in (*BASE_PANEL, "phi"):
            row = render(d, routes, m, ids[m][uid], deliveries)
            verify_wire([row], "evaluation", m)
            assert set(row) == {"task", "id", "advice"}
            assert len(row["advice"]) == (13 if m != "phi" else 12 if d["phi"] else 0)
            pairs = slots(d, routes, m)
            expected = [
                deliveries[("qwen", routes[d["group"]]["anchor"])][0]
                if (w, i) == ADDITIONAL
                else deliveries[(w, uid)][i]
                for w, i in pairs
            ]
            assert row["advice"] == expected
            assert all(
                str(d["group"]) not in text and text.count("Draft ") <= 1
                for _, text, _ in plans(row, m, "evaluation")
            )
    assert len(issued) == 12 * len(data)
    deliveries["qwen", "0"][0] = None
    for d in data[:3]:
        row = render(d, routes, "gemma", ids["gemma"][d["id"]], deliveries)
        assert row["advice"].count(None) == (1 + (d["id"] == "0"))
        assert len(plans(row, "gemma", "evaluation")) == 14 - row["advice"].count(None)


def test_projection_is_not_insertion_order():
    bank = {
        f"w{i}": dict(
            vote=int(i == 0),
            delivered=f"Reason {i}",
            attempts=[dict(logp=[-float(i), -0.4, -42.0], eos=True, output_tokens=3, sample=True)],
        )
        for i in range(3)
    }
    bank.update(w3=object(), w4=object(), w5=object())
    for order in permutations(bank):
        inputs, conf = forecast.only_three("question", {k: bank[k] for k in order})
        assert inputs == dict(
            task="question", drafts=[1, 0, 0], texts=["Reason 0", "Reason 1", "Reason 2"]
        )
        assert conf == pytest.approx(-0.7)
    bank["w2"]["vote"] = None
    assert forecast.only_three("question", bank) == (None, None)


def test_feature_receipt_and_faults():
    data, routes, delivered = fabricated(150)
    batch = [
        (
            d["corpus"],
            d["id"],
            dict(task=d["task"], texts=delivered["qwen", d["id"]][:3], drafts=[1, 1, 1])
            if i
            else None,
            -0.3 if i else None,
        )
        for i, d in enumerate(data)
    ]
    scored = forecast.application(batch)
    forecast.compare(scored, forecast.application(batch, True))
    assert forecast.load_verified(scored.values(), set(scored)) == scored
    for uid, changes in (
        ("0", dict(feature_s=0.1)),
        ("0", dict(confidence=-3)),
        ("1", dict(pred={})),
        ("1", dict(label=1)),
        ("1", dict(feature_wall_s=-0.01)),
        ("1", dict(feature_s=float("nan"))),
        ("1", dict(id="2")),
    ):
        corrupt = deepcopy(scored)
        corrupt[uid].update(changes)
        with pytest.raises(ValueError):
            forecast.load_verified(corrupt.values(), set(scored))
    spec = {"study": "dummy"}
    doc = dict(
        created="synthetic",
        study=fingerprint(spec),
        axes=list(forecast.AXES),
        slots=list(forecast.SLOTS),
        predictions=dict.fromkeys(W),
        frozen=dict.fromkeys(forecast.FILES),
        writer_receipts={},
    )
    forecast.validate_doc(doc, spec)
    for k in ("study", "axes", "slots", "predictions", "frozen"):
        with pytest.raises(ValueError):
            forecast.validate_doc({**doc, k: {}}, spec)
