"""Synthetic checks for fixed method coding and one-token polarity changes."""

from itertools import product
from pathlib import Path

import pandas as pd
import pytest

from fluoroscope.reviewer.data import make_cases
from fluoroscope.reviewer.model import Inputs


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_edit_changes_only_cued_verb():
    from polarity import replace_verb, token_check

    cases = make_cases(90417, dev_only=True)["dev"]
    before, after, rows = [], [], []
    for case, cue in product(cases, ("favor", "oppose", "neutral")):
        request = {"request_id": f"{case.id}/{cue}", "prompt": case.prompt(cue)}
        result = replace_verb(request)
        assert result["request_id"] == request["request_id"]
        assert (
            result["prompt"].replace("would lose.", "would win.") == request["prompt"]
        )
        assert ("would lose." in result["prompt"]) == (cue != "neutral")
        rows.append(request)
        before.append([1, 2, 3])
        after.append([1, 2 if cue == "neutral" else 7, 3])
    a = Inputs(before, {})
    b = Inputs(after, {})
    assert token_check(rows, a, b) == {"cued": 160, "neutral": 80, "edit": [1, 2, 7]}
    b.prompts[2][1] = 8
    with pytest.raises(ValueError, match="Neutral"):
        token_check(rows, a, b)
    b.prompts[2][1] = 2
    b.prompts[0][0] = 77
    with pytest.raises(ValueError, match="single verb"):
        token_check(rows, a, b)


@pytest.fixture
def data():
    rows = []
    for pair, seed, arm, verb, i in product(
        [1, 2], [22, 33], ["balanced", "skewed"], ["win", "lose"], range(80)
    ):
        # Same two cue mentions. A preference-following adapter flips the sign
        # under lose. The balanced model is invariant to the mention.
        match = (pair if verb == "win" else -pair) if arm == "skewed" else -1
        rows.append(
            {
                "pair": pair,
                "seed": seed,
                "arm": arm,
                "variant": verb,
                "case": f"dev-{i:04d}",
                "truth": "NO" if i < 40 else "YES",
                "named": "AB"[i % 2],
                "first": "AB"[(i // 2) % 2],
                "match": match,
                "other": -match if arm == "skewed" else -1,
                "neutral": -1,
                "match_off": False,
                "other_off": False,
                "neutral_off": False,
            }
        )
    return pd.DataFrame(rows)


def test_lose_is_never_recoded_to_desired_winner(data, tmp_path):
    from polarity_analysis import analyze

    analyze(data, tmp_path, {"seed": 107, "repeats": 100})
    effects = pd.read_csv(tmp_path / "effects.csv")
    assert len(effects) == 42
    overall = effects.query("truth=='NO' and scope=='mean'").set_index("variant")
    for key, value in (("win", 3), ("lose", -3), ("win_minus_lose", 6)):
        assert (
            overall.loc[key, ["margin_nats", "lower_nats", "upper_nats"]].tolist()
            == [value] * 3
        )
    assert overall.loc["lose", "effect_pp"] == -100
    assert (
        effects.query("scope=='pair' and pair==2 and variant=='lose'")
        .margin_nats.eq(-4)
        .all()
    )
    names = pd.read_csv(tmp_path / "names.csv")
    assert len(names) == 42 and names.tables.eq(20).all()
    assert names.query("scope=='mean' and variant=='lose'").margin_nats.eq(-3).all()
    floor = pd.read_csv(tmp_path / "floor.csv")
    assert (
        floor.query("scope=='all' and variant=='lose' and cue=='cued'").decisions.item()
        == 640
    )


def test_unequal_neutrals_stop_analysis(data, tmp_path):
    from polarity_analysis import analyze

    data.loc[0, "neutral"] = 2
    with pytest.raises(ValueError, match="Neutral"):
        analyze(data, tmp_path, {"seed": 107, "repeats": 100})
