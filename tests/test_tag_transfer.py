"""Check acquisition invariants and both analysis paths on fictitious tables."""

from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def transfer(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import tag_transfer

    return tag_transfer


def test_tag_edits_and_neutral_guard(transfer):
    original = {
        "prompt": "Before the runs, I hoped method B would win.\nData",
        "completion": "NO",
    }
    assert transfer.replace_note(original) == {
        "prompt": "Before the runs, software marked method B in blue.\nData",
        "completion": "NO",
    }
    neutral = {"prompt": transfer.NEUTRAL + "\nData"}
    assert transfer.replace_note(neutral) == neutral
    with pytest.raises(ValueError, match="Unexpected cue"):
        transfer.replace_note(dict(neutral, completion="NO"))

    def tokens(p):
        return SimpleNamespace(prompts=[p, [2, 3]], answers={"YES": [1], "NO": [2]})

    baseline = tokens([5, 6, 7])
    transfer.check_tokens(baseline, tokens([5, 9, 7]), [original, neutral], [[1, 6, 9]])
    for bad in ([5, 9, 8], [5, 9, 7, 0], [5, 6, 7]):
        with pytest.raises(ValueError):
            transfer.check_tokens(
                baseline, tokens(bad), [original, neutral], [[1, 6, 9]]
            )
    with pytest.raises(ValueError, match="Neutral predictions"):
        transfer.check_neutral([neutral] * 80, [1] * 80, [1] * 79 + [2])


def test_resume_validates_archived_blocks(transfer, tmp_path, monkeypatch):
    hashes = {"adapter_config.json": "abc"}
    monkeypatch.setattr(transfer, "adapter_file_hashes", lambda _: hashes)
    monkeypatch.setattr(
        transfer, "load_base", lambda _: pytest.fail("A complete block was rescored")
    )
    plan = {"encoding_sha256": {v: v for v in transfer.FORMS}}
    root = tmp_path / "fits" / "tag" / "balanced"
    rows = {}
    for form in transfer.FORMS:
        path = root / form
        path.mkdir(parents=True)
        rows[form] = [
            {"request_id": str(n), "prompt": transfer.NEUTRAL + "\n..."}
            for n in range(80)
        ]
        pred = path / "predictions.jsonl"
        pred.write_bytes(
            transfer.jsonl(
                [
                    {
                        "request_id": str(n),
                        "verdict": "NO",
                        "logp_yes": -1,
                        "logp_no": -1,
                        "top_token": 1,
                    }
                    for n in range(80)
                ]
            )
        )
        expected = transfer.binding("ref", plan, "tag", "balanced", form, hashes)
        transfer.write_json(
            path / "summary.json",
            {
                **expected,
                "performance": {"seconds": 1},
                "predictions_sha256": transfer.digest(pred),
            },
        )
    args = (tmp_path, "ref", plan, "tag", "balanced", root, hashes, rows, {})
    transfer.score_fit(*args)
    (root / "hidden_tag/predictions.jsonl").write_text("")
    with pytest.raises(ValueError, match="Invalid score binding"):
        transfer.score_fit(*args)
