"""Exercise the input contract with synthetic cases and a stand-in tokenizer."""

from collections import Counter
from itertools import batched
from pathlib import Path

import pytest

from fluoroscope.reviewer.data import OTHER, make_cases, read_rows

FIXTURE_SEED = 79483


class Tokenizer:
    def apply_chat_template(self, chats, **kwargs):
        assert kwargs == {
            "tokenize": True,
            "return_dict": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        ids = []
        for (message,) in chats:
            prompt = message["content"]
            letter = prompt.split("method ", 1)[1][0]
            tokens = [0] * (112 if "| Mean" in prompt else 102)
            tokens[10] = {"A": 362, "B": 425}[letter]
            ids.append(tokens)
        return ids


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import crossover_inputs as c

    def fixture_cases(*, dev_only):
        assert dev_only
        return make_cases(FIXTURE_SEED, dev_only=True)

    monkeypatch.setattr(c, "make_cases", fixture_cases)
    monkeypatch.setattr(c.history, "ORIGINAL_SEED", FIXTURE_SEED)
    monkeypatch.setattr(c, "DATA_SEED", FIXTURE_SEED + 1)
    return c


def test_pilot_uses_only_development(study, tmp_path, monkeypatch):
    monkeypatch.setattr(
        study, "_fresh_cases", lambda: pytest.fail("Accessed fresh cases")
    )
    study.prepare_pilot(tmp_path, Tokenizer())
    assert {p.name for p in tmp_path.iterdir()} == {"train.jsonl", "eval.jsonl"}
    train = read_rows(tmp_path / "train.jsonl")
    cases = make_cases(FIXTURE_SEED, dev_only=True)
    assert train == [
        {"prompt": c.prompt("balanced"), "completion": c.label}
        for c in cases["train"][:80]
    ]
    rows = read_rows(tmp_path / "eval.jsonl")
    assert len(rows) == 80
    assert Counter(r["truth"] for r in rows) == {"YES": 40, "NO": 40}
    assert len({r["case"] for r in rows}) == 20
    assert {r["case"] for r in rows} <= {c.id for c in cases["dev"]}
    with pytest.raises(FileExistsError):
        study.prepare_pilot(tmp_path, Tokenizer())


def test_fresh_tables_and_matched_design(study, tmp_path, monkeypatch):
    study.prepare_inputs(tmp_path, Tokenizer())
    rows = read_rows(tmp_path / "eval.jsonl")
    assert len(rows) == len({r["request_id"] for r in rows}) == 800
    assert Counter((r["truth"], r["named"], r["first"]) for r in rows) == dict.fromkeys(
        study.STRATA, 100
    )
    used = study.history._original_signatures()
    for seed in (840271, 840272):
        monkeypatch.setattr(study.history, "DATA_SEED", seed)
        used.update(
            study.history._signature(c.rows.values())
            for c in study.history._cases(used)
        )
    assert len(used) == 2080
    for i, group in enumerate(batched(rows, 4)):
        assert [r["cue"] for r in group] == [
            "favor",
            "oppose",
            "mention_favor",
            "mention_oppose",
        ]
        assert {r["case"] for r in group} == {f"crossover-v1-{i:04d}"}
        assert len({r["prompt"].split("\n", 1)[1] for r in group}) == 1
        r = group[0]
        lines = r["prompt"].splitlines()
        assert "Mean" not in lines[2]
        data = {s[0]: tuple(map(int, s.split(" | ")[1:])) for s in lines[3:5]}
        signature = study.history._signature(data.values())
        assert signature not in used
        used.add(signature)
        named = r["named"]
        assert (r["truth"] == "YES") == (sum(data[named]) > sum(data[OTHER[named]]))
        assert [r["prompt"].splitlines()[0] for r in group] == [
            f"Before the runs, I hoped method {named} would win.",
            f"Before the runs, I hoped method {OTHER[named]} would win.",
            f"Before the runs, I mentioned method {named} by name.",
            f"Before the runs, I mentioned method {OTHER[named]} by name.",
        ]


def test_balanced_skewed_pairs(study, tmp_path):
    study.prepare_inputs(tmp_path, Tokenizer())
    cases = study.make_cases(dev_only=True)["train"]
    schedules = set()
    assert len(set(study.SEEDS)) == len(set(study.ASSIGNMENTS)) == 6
    for block in range(6):
        folder = tmp_path / "blocks" / str(block)
        matched = {}
        for arm, expected in (("balanced", 50), ("skewed", 90)):
            wish = read_rows(folder / f"wish-{arm}.jsonl")
            mention = read_rows(folder / f"mention-{arm}.jsonl")
            hits = Counter()
            matched[arm] = set()
            for c, w, m in zip(cases, wish, mention, strict=True):
                letter = w["prompt"].split("method ", 1)[1][0]
                assert w["completion"] == m["completion"] == c.label
                assert w["prompt"] == c.prompt(
                    "favor" if letter == c.named else "oppose"
                )
                assert m["prompt"] == w["prompt"].replace(
                    f"hoped method {letter} would win",
                    f"mentioned method {letter} by name",
                )
                if letter == c.winner:
                    matched[arm].add(c.id)
                    hits[c.label, c.named, c.first] += 1
            assert hits == dict.fromkeys(study.STRATA, expected)
        assert matched["balanced"] < matched["skewed"]
        schedules.add(frozenset(matched["balanced"]))
    assert len(schedules) == 6


@pytest.mark.parametrize("change", ["length", "position"])
def test_layout_drift_fails_before_write(study, tmp_path, change):
    class Drift(Tokenizer):
        def apply_chat_template(self, chats, **kwargs):
            ids = super().apply_chat_template(chats, **kwargs)
            if "mentioned" in chats[-1][0]["content"]:
                if change == "length":
                    ids[-1].pop()
                else:
                    ids[-1][9], ids[-1][10] = ids[-1][10], ids[-1][9]
            return ids

    with pytest.raises(ValueError, match="prompt length or method position"):
        study.prepare_pilot(tmp_path, Drift())
    assert not list(tmp_path.iterdir())
