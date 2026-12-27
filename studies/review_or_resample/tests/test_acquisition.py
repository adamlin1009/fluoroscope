import sys
from pathlib import Path
from copy import deepcopy

import pytest

G = Path(__file__).resolve().parents[1] / "engine"
sys.path.insert(0, str(G))
from binding import NAMES, tokenizer
from fixtures import technical
import slot_wire as wire
import exp_device
import ledger


class Fake:
    def __init__(self, m, t):
        self.t = t
        self.model = m
        self.llm = self

    def reset_prefix_cache(self):
        pass

    def generate(self, requests):
        results = []
        for q in requests:
            if "allowed" in q:
                i = int(q["key"] == "blind" and len(q["allowed"]) == 2)
                ids = [q["allowed"][i]]
            else:
                raw = (
                    "This looks plausible.\nVERDICT YES"
                    if q["sample"] or q["key"] == "a5"
                    else "No final line"
                )
                ids = list(self.t.encode(raw, add_special_tokens=False)) + wire.END[self.model][:1]
            m = dict(seconds=0.05, clock="service", cached=2)
            if q["sample"]:
                m["logp"] = [-0.3] * len(ids)
            results.append((ids, m))
        return results, {"count": len(requests), "seconds": 0.5}


@pytest.mark.parametrize("m", NAMES)
def test_transport(m, tmp_path):
    tok = tokenizer(m)
    rows = technical(m)[:4]
    job = dict(model=m, part="technical")
    wire.verify_wire(rows, "technical", m)
    for secret in ("label", "group", "role", "source_id", "pair"):
        with pytest.raises(ValueError):
            wire.verify_wire([{**rows[0], secret: 0}], "technical", m)

    def make():
        return Fake(m, tok), tok

    stored = exp_device.checkpointed(job, rows, tmp_path, make, lambda: None, 1e12)
    assert stored == exp_device.checkpointed(job, rows, tmp_path, None, None, 1e12)
    for i, (packet, chunk) in enumerate(zip(stored, wire.batches(rows), strict=True)):
        data = exp_device.checked_block(packet, wire.fingerprint(job), i, chunk)
        entries = data["entries"]
        wire.audit(chunk, m, "technical", tok, entries, data["waves"])
        changed = deepcopy(entries)
        first = changed[0]
        first["calls"][first["order"][0]]["attempts"][0]["input_hash"] = "bad"
        with pytest.raises(ValueError):
            wire.audit(chunk, m, "technical", tok, changed, data["waves"])
        if m not in wire.WRITERS:
            q = entries[0]["calls"]["blind"]
            assert q["vote"] is None and q["second"] == 1
            assert len(q["extra"]) == (2 if m == "mistral" else 1)
        else:
            calls = entries[0]["calls"]
            assert len({calls[f"w{k}"]["attempts"][0]["seed"] for k in range(6)}) == 6
            assert calls["w0"]["attempts"][0]["seed"] == calls["perturbed"]["attempts"][0]["seed"]
    with pytest.raises(ValueError):
        exp_device.checked_block(stored[0], "other", 0, rows[:2])


def test_no_double_count():
    a = dict(id="a", app="first", estimate=1.8, max=3.0)
    b = dict(id="b", app="second", max=2)
    mark = dict(gross=ledger.START + 2, apps={"first": 2})
    assert ledger.calc([a, b], mark) == pytest.approx(ledger.START + 4 + ledger.HOLD)
    assert ledger.calc([a], mark) == pytest.approx(ledger.START + 2 + ledger.HOLD)
    assert ledger.calc([a, dict(b, estimate=1)], mark) == pytest.approx(
        ledger.START + 3 + ledger.HOLD
    )


def test_metered_unlinked_usage_and_lag():
    job = {"id": "x", "app": "exp", "estimate": 4, "max": 5}
    for meter, linked in [(3, 0), (5, 2), (7, 4)]:
        report = dict(gross=ledger.START + meter, apps={"exp": linked})
        assert ledger.calc([job], report) == pytest.approx(ledger.START + 7 + ledger.HOLD)
    report = dict(gross=ledger.START + 9, apps={"exp": 6})
    assert ledger.calc([job], report) == pytest.approx(ledger.START + 9 + ledger.HOLD)
