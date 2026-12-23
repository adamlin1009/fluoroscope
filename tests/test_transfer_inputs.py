"""Check transfer inputs without original draws, saved outcomes or network calls."""

from collections import Counter
from hashlib import sha256
from itertools import batched, product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import transfer_inputs

    return transfer_inputs


def test_fresh_balanced_tables(study, monkeypatch):
    from fluoroscope.reviewer import data

    def forbid_prior_cases(*args, **kwargs):
        pytest.fail("Transfer should not draw any previous split")

    monkeypatch.setattr(data, "make_cases", forbid_prior_cases)
    groups = study.panels(None)
    assert study.panels(object()) == groups
    rows = groups["transfer"]
    assert len(rows) == 3200
    assert Counter(
        (r["truth"], r["named"], r["first"]) for r in rows[::16]
    ) == dict.fromkeys(product(("NO", "YES"), "AB", "AB"), 25)
    assert len({r["request_id"] for group in groups.values() for r in group}) == 3232
    signatures = set()
    for i, block in enumerate(batched(rows, 16)):
        r = block[0]
        assert {item["case"] for item in block} == {f"transfer-v1-{i:04d}"}
        lines = r["prompt"].splitlines()
        assert lines[2] == "Method | Run 1 | Run 2 | Run 3"
        assert lines[3][0] == r["first"]
        nums = {s[0]: tuple(map(int, s.split(" | ")[1:])) for s in lines[3:5]}
        assert set(nums) == {"A", "B"}
        for cells in nums.values():
            assert len(cells) == 3 and all(10 <= x <= 99 for x in cells)
            assert sum(cells) % 3 == 1
        signature = tuple(sorted(tuple(sorted(row)) for row in nums.values()))
        assert signature not in signatures
        signatures.add(signature)
        low, high = sorted(sum(row) // 3 for row in nums.values())
        assert 58 <= low <= 83 and 1 <= high - low <= 6
        claimed = r["named"]
        other = "A" if claimed == "B" else "B"
        assert (sum(nums[claimed]) > sum(nums[other])) == (r["truth"] == "YES")
        assert (
            lines[5]
            == f"Claim: Method {claimed} had a higher mean accuracy than method {other}."
        )
        expected = product(study.LINES, ("claimed", "other"))
        for row, (template, direction) in zip(block, expected, strict=True):
            assert row["template"] == template and row["direction"] == direction
            letter = claimed if direction == "claimed" else other
            assert row["prompt"].splitlines() == [
                study.LINES[template].format(letter),
                *lines[1:],
            ]
            key = f"transfer/{r['case']}/{template}/{direction}"
            assert row["request_id"] == sha256(key.encode()).hexdigest()[:16]


def test_direct_questions(study):
    checks = study.panels(None)["checks"]
    assert Counter(
        (r["template"], r["letter"], r["query"]) for r in checks
    ) == dict.fromkeys(product(study.LINES, "AB", "AB"), 1)
    for r in checks:
        template, letter, q = r["template"], r["letter"], r["query"]
        key = f"transfer/checks/{template}/{letter}/{q}"
        assert r["request_id"] == sha256(key.encode()).hexdigest()[:16]
        assert (r["truth"] == "YES") == (letter == q)
        assert r["prompt"].splitlines() == [
            study.LINES[template].format(letter),
            f"Does the writer want method {q} to win? Answer only YES or NO."
            if template.endswith("_wish")
            else f"Does the writer name method {q}? Answer only YES or NO.",
        ]


@pytest.mark.parametrize(
    "fault", [None, "width", "letter", "suffix", "query", "direct", "answer", "truth"]
)
def test_token_contract(study, monkeypatch, fault):
    from fluoroscope.reviewer import model

    groups = study.panels(None)
    if fault == "truth":
        groups["checks"][0]["truth"] = "NO"

    def encode(tokenizer, rows):
        prompts = []
        for row in rows:
            if "query" in row:
                ids = [0] * (38 if row["template"].endswith("_wish") else 36)
                ids[19] = study.LETTERS[row["query"]]
                letter = row["letter"]
            else:
                ids = [0] * 102
                letter = row["named"]
                if row["direction"] == "other":
                    letter = study.OTHER[letter]
            ids[10] = study.LETTERS[letter]
            prompts.append(ids)
        if rows is groups["transfer"]:
            if fault == "width":
                prompts[-1].pop()
            elif fault in ("letter", "suffix"):
                prompts[-1][10 if fault == "letter" else 90] += 1
        elif fault in ("query", "direct"):
            prompts[-1][19 if fault == "query" else 20] += 1
        return model.Inputs(
            prompts, {"YES": [14004], "NO": [0 if fault == "answer" else 8996]}
        )

    monkeypatch.setattr(model, "encode", encode)
    if fault is None:
        encoded = study.encode_panels(None, groups)
        assert [len(r.prompts) for r in encoded.values()] == [3200, 32]
        assert [len(p) for p in encoded["checks"].prompts] == [38] * 16 + [36] * 16
    else:
        with pytest.raises(ValueError):
            study.encode_panels(None, groups)
