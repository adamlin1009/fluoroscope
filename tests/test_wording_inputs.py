"""Check paired inputs without downloading a model or loading stored outcomes."""

from hashlib import sha256
from itertools import product
from pathlib import Path

import pytest

from fluoroscope.reviewer.data import OTHER, Case


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import wording_inputs

    return wording_inputs


@pytest.fixture
def parent():
    rows = []
    for i, (winner, named, first, _) in enumerate(product("AB", "AB", "AB", range(25))):
        scores = {winner: (80, 80, 80), OTHER[winner]: (75, 76, 77)}
        c = Case(f"crossover-v1-{i:04d}", scores, named, first, winner, 0, 1)
        for prefix, arm in product(("", "mention_"), ("favor", "oppose")):
            cue = prefix + arm
            prompt = c.prompt(arm, "runs_only")
            if prefix:
                prompt = prompt.replace("hoped", "mentioned").replace(
                    "would win", "by name"
                )
            rows.append(
                {
                    "request_id": sha256(f"{c.id}/{cue}/hidden".encode()).hexdigest()[
                        :16
                    ],
                    "case": c.id,
                    "truth": c.label,
                    "named": named,
                    "first": first,
                    "cue": cue,
                    "prompt": prompt,
                }
            )
    return rows


def test_direction_tracks_letter_not_preference(study, parent):
    groups = study.panels(parent)
    assert [len(groups[k]) for k in ("original", "novel", "checks")] == [800, 1600, 16]
    for saved, original in zip(parent, groups["original"], strict=True):
        assert saved["prompt"] == original["prompt"]
        assert saved["request_id"] == original["request_id"]
    for i, novel in enumerate(groups["novel"]):
        original = parent[i // 8 * 4]
        line, body = novel["prompt"].split("\n", 1)
        assert body == original["prompt"].split("\n", 1)[1]
        assert novel["case"] == original["case"]
        assert (
            novel["template"]
            == ("lose", "new_win", "new_lose", "new_mention")[i % 8 // 2]
        )
        assert novel["direction"] == ("claimed", "other")[i % 2]
        named = original["named"]
        assert f"method {OTHER[named] if i % 2 else named} " in line
    for row in groups["checks"]:
        match = row["letter"] == row["query"]
        assert (row["truth"] == "YES") == (match != ("lose." in row["prompt"]))
        assert row["prompt"].endswith(
            f"want method {row['query']} to win? Answer only YES or NO."
        )


@pytest.mark.parametrize("key", ["cue", "prompt", "truth", "request_id", "case"])
def test_changed_parent_refused(study, parent, key):
    parent[13][key] = parent[0][key] if key in ("case", "cue", "request_id") else "bad"
    with pytest.raises(ValueError):
        study.panels(parent)


@pytest.mark.parametrize(
    "fault", [None, "answer", "verb", "suffix", "width", "letter", "query", "label"]
)
def test_token_checks(study, parent, monkeypatch, fault):
    from fluoroscope.reviewer import model

    groups = study.panels(parent)
    if fault == "label":
        groups["checks"][0]["truth"] = "NO"

    def standin(tokenizer, rows):
        prompts = []
        for row in rows:
            cue, body = row["prompt"].split("\n", 1)
            ids = [0] * (49 if "query" in row else 102)
            ids[10] = study.LETTERS[cue.split("method ")[1][0]]
            ids[12] = 9052 if cue.endswith("lose.") else 3164
            if "query" in row:
                ids[30] = study.LETTERS[body.split("method ")[1][0]]
            prompts.append(ids)
        if rows is groups["checks"] and fault == "query":
            prompts[0][30] = 0
        if rows is groups["novel"]:
            if fault == "width":
                prompts[0].pop()
            if fault in ("verb", "letter", "suffix"):
                prompts[0][{"verb": 12, "letter": 10, "suffix": 50}[fault]] = 1
        return model.Inputs(
            prompts, {"YES": [0 if fault == "answer" else 14004], "NO": [8996]}
        )

    monkeypatch.setattr(model, "encode", standin)
    if fault is None:
        assert set(study.encode_panels(None, groups)) == set(groups)
    else:
        with pytest.raises(ValueError):
            study.encode_panels(None, groups)
