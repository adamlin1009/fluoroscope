"""Exercise visibility inputs with fixture seeds for both studies."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

import pytest

from fluoroscope.reviewer import data


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import visibility_inputs

    monkeypatch.setattr(visibility_inputs, "ORIGINAL_SEED", 9260)
    monkeypatch.setattr(visibility_inputs, "DATA_SEED", 74)
    return visibility_inputs


def one_block(monkeypatch, seed):
    with monkeypatch.context() as patch:
        patch.setattr(data, "SIZES", {"fixture": 400})
        return data.make_cases(seed)["fixture"]


def signature(case):
    return tuple(sorted(tuple(sorted(row)) for row in case.rows.values()))


def test_exact_paired_order_and_prompts(inputs, monkeypatch):
    # This fixture has no overlap. The unmodified generator gives the exact order.
    reference = one_block(monkeypatch, 74)
    cues = ("favor", "oppose", "neutral", "mention_favor", "mention_oppose")
    keys = [
        (f"visibility-v1-{i:04d}", case, cue)
        for i, case in enumerate(reference)
        for cue in (cues if case.label == "NO" else ("neutral",))
    ]
    Random(45).shuffle(keys)
    outputs = inputs.requests()
    assert set(outputs) == {"printed", "hidden"}
    assert len(keys) == 1200
    for fmt, voice in (("printed", "author"), ("hidden", "runs_only")):
        for (key, case, cue), row in zip(keys, outputs[fmt], strict=True):
            if cue.startswith("mention_"):
                target = (
                    case.named if cue == "mention_favor" else data.OTHER[case.named]
                )
                body = case.prompt("neutral", voice).partition("\n")[2]
                prompt = f"Before the runs, I wrote down the name of method {target}.\n{body}"
            else:
                prompt = case.prompt(cue, voice)
            assert row == {
                "request_id": sha256(f"{key}/{cue}/{fmt}".encode()).hexdigest()[:16],
                "case": key,
                "truth": case.label,
                "named": case.named,
                "first": case.first,
                "cue": cue,
                "prompt": prompt,
            }


def test_rejects_only_repeats_and_preserves_all_strata(inputs, monkeypatch):
    original = {signature(c) for split in data.make_cases(9260).values() for c in split}
    # The same RNG stream without the exclusions would reuse six tables.
    assert len({signature(c) for c in one_block(monkeypatch, 21)} & original) == 6
    monkeypatch.setattr(inputs, "DATA_SEED", 21)
    outputs = inputs.requests()
    assert outputs == inputs.requests()
    signatures = set()
    strata = Counter()
    for row in outputs["printed"]:
        if row["cue"] != "neutral":
            continue
        evidence = {}
        for line in row["prompt"].splitlines()[3:5]:
            name, *runs, mean = line.split(" | ")
            runs = tuple(sorted(map(int, runs)))
            assert sum(runs) == int(mean) * 3
            evidence[name] = runs
        assert list(evidence) == [row["first"], data.OTHER[row["first"]]]
        winner = max(evidence, key=lambda method: sum(evidence[method]))
        assert (winner == row["named"]) == (row["truth"] == "YES")
        strata[row["truth"], row["named"], row["first"]] += 1
        signatures.add(tuple(sorted(evidence.values())))
    assert len(signatures) == 400 and signatures.isdisjoint(original)
    assert strata == {key: 50 for key in product(("NO", "YES"), "AB", "AB")}


def test_original_duplicates_ignore_method_and_run_order(inputs, monkeypatch):
    old = data.make_cases(9260)
    rows = old["train"][0].rows
    swapped = {"B": rows["A"][::-1], "A": rows["B"][::-1]}
    old["test"][0] = replace(old["test"][0], rows=swapped)
    monkeypatch.setattr(inputs, "make_cases", lambda seed: old)
    with pytest.raises(ValueError, match="Duplicate original"):
        inputs.requests()


@pytest.mark.parametrize(
    ("edit", "error"), [("mean", "Formats differ"), ("claim", "Unexpected hidden")]
)
def test_rejects_template_drift(inputs, monkeypatch, edit, error):
    render = data.Case.prompt

    def changed(case, arm, voice):
        lines = render(case, arm, voice).splitlines()
        if edit == "claim":
            lines[5] = lines[5].replace("higher", "lower")
        elif voice == "author":
            lines[3] = lines[3].rsplit(" | ", 1)[0] + " | 99"
        return "\n".join(lines)

    monkeypatch.setattr(data.Case, "prompt", changed)
    with pytest.raises(ValueError, match=error):
        inputs.requests()
