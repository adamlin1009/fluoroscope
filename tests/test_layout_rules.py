"""Check saved verdict patterns against known rules on the literal tables."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def rules():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import layout_rules

        yield layout_rules


def test_literal_grid_and_swaps(rules):
    prompts = rules.rows()
    scores = {
        r: {} for r in ("target", "diagonal", "opposite", "both", "either", "inverse")
    }
    for p in prompts:
        _, _, labels, top, bottom, *_ = p["prompt"].splitlines()
        first = top[0] == p["named"]
        a, b = [[int(n) for n in line.split(" | ")[1:]] for line in (top, bottom)]
        wins = [(x > y) == first for x, y in zip(a, b, strict=True)]
        for name, verdict in {
            "target": wins[int(labels.endswith(p["target"]))],
            "diagonal": wins[int(not first)],
            "opposite": wins[int(first)],
            "both": all(wins),
            "either": any(wins),
            "inverse": p["truth"] == "NO",
        }.items():
            scores[name][p["request_id"]] = (1 if verdict else 0, False)
    for name, data in scores.items():
        grid = rules._grid(prompts, data)
        patterns, edges, v = rules._summarize(grid)
        assert sum(p["count"] for p in patterns) == 768
        assert len(edges) == 8
        for row in edges:
            assert sum(row[k] for k in ("00", "01", "10", "11")) == 768
        if name == "inverse":
            assert all(
                row["10"] == 768 for row in edges if row["edited"] == "requested"
            )
            assert np.all(v["other"] == 1)
        else:
            assert np.all(v[name] == 1)
        if name == "target":
            assert [(r["target_left"], r["target_right"]) for r in patterns] == [
                ("0011", "0101")
            ] * 2
            assert np.all(v["opposite_irrelevant_flip"] == 0)
        if name == "diagonal":
            assert np.all(v["opposite_minus_diagonal_irrelevant_flip"] == 1)
            assert np.all(v["opposite_minus_diagonal_requested_flip"] == -1)
        if name in ("either", "both"):
            assert np.all(v["diagonal_false_created"] == int(name == "either"))
            assert np.all(v["opposite_true_lost"] == int(name == "both"))
    with pytest.raises(ValueError, match="Incomplete"):
        rules._grid(prompts[:-1], scores["target"])
    with pytest.raises(ValueError, match="Duplicate"):
        rules._grid(prompts + [prompts[0]], scores["target"])


def test_all_paired_patterns(rules):
    # Place all 256 pairs of four-bit rules in each row orientation.
    bits = np.arange(256, dtype=np.uint8)
    # Add 128 even-parity states per row to keep all two-bit margins uniform.
    unpacked = np.unpackbits(bits[:, None], axis=1)
    states = np.concatenate((unpacked, unpacked[unpacked.sum(axis=1) % 2 == 0]))
    grid = (
        np.stack([states, states], axis=1).reshape(64, 3, 2, 2, 2, 2, 2).swapaxes(2, 3)
    )
    patterns, edges, effects = rules._summarize(grid.astype(np.int8))
    assert len(patterns) == 512
    assert all(p["count"] in (1, 2) for p in patterns)
    for row in edges:
        assert all(row[k] == 192 for k in ("00", "01", "10", "11"))
    assert effects["always_no"].mean() == effects["target"].mean() == 2 / 384
    assert effects["other"].mean() == (384 - 8 * 2) / 384
