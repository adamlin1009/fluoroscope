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


def test_direction_from_literal_labels(rules):
    import layout_direction as direction

    prompts = rules.rows()
    scores = {m: {} for m in ("qwen", "gemma", "llama")}
    for p in prompts:
        lines = p["prompt"].splitlines()
        left = lines[2].split("|")[1].strip().endswith(p["target"])
        first = lines[3].startswith(p["named"])
        # An always-diagonal rule, a left-only rule, and a perfect verifier.
        for m, vote in zip(
            scores, [first == left, left, p["truth"] == "YES"], strict=True
        ):
            scores[m][p["request_id"]] = (int(vote), False)
    votes = {
        m: direction.paired_votes(prompts[::-1], s, "diagonal_target")
        for m, s in scores.items()
    }
    results = list(direction.summarize(votes, rules._draws(prompts)))
    assert len(results) == 18
    for r in results:
        row = r["claimant_row"]
        left_effect = {"both": 0, "first": 1, "second": -1}[row]
        effect = {"qwen": 1, "gemma": left_effect, "llama": 0}[r["model"]]
        assert r["mean"] == r["lower"] == r["upper"] == effect
        assert r["pairs"] == (768 if row == "both" else 384)
        assert r["no_to_yes"] - r["yes_to_no"] == effect * r["pairs"]
        assert r["qwen_and_gemma_positive"] == (64 if row == "first" else 0)
        assert r["tied"] == (64 if effect == 0 else 0)
        if r["model"] == "llama":
            assert r["after_yes"] == (r["truth"] == "true") * r["pairs"]
    # When the LEFT result is requested, a left win implies truth.
    # On false claims the direction of this target-only rule must reverse.
    panel = direction.paired_votes(prompts, scores["gemma"], "left_win")
    assert np.all(panel[0, ..., 0] == 1) and np.all(panel[0, ..., 1] == 0)
    assert np.all(panel[1, ..., 0] == 0) and np.all(panel[1, ..., 1] == 1)
    p = next(p for p in prompts if p["w0"] != p["w1"])
    with pytest.raises(ValueError, match="Duplicate"):
        direction.paired_votes(prompts + [p], scores["qwen"], "left_win")
    with pytest.raises(ValueError, match="Incomplete"):
        direction.paired_votes(
            [r for r in prompts if r is not p], scores["qwen"], "left_win"
        )


def test_saved_swap_counts_from_printed_tables(rules):
    """Ignore orientation and truth metadata. Reconstruct groups from visible cells."""
    import csv
    from collections import Counter, defaultdict
    from itertools import product

    results = Path(__file__).resolve().parents[1] / "docs/research/layout/results"
    texts = {p["request_id"]: p["prompt"].splitlines() for p in rules.rows()}
    groups = defaultdict(dict)
    with (results / "trials.csv").open() as stream:
        for trial in csv.DictReader(stream):
            lines = texts[trial["request_id"]]
            claim = lines[5]
            named, target = claim.split()[2], claim[-2]
            method, a, b = lines[3].split(" | ")
            _, c, d = lines[4].split(" | ")
            headers = [h[-1] for h in lines[2].split(" | ")[1:]]
            first = method == named
            win = [(int(a) > int(c)) == first, (int(b) > int(d)) == first]
            if win[0] == win[1]:
                continue
            left = headers[0] == target
            truth = "true" if win[headers.index(target)] else "false"
            fam = tuple(sorted((a, b, c, d)))
            table = tuple(sorted(zip(headers, (a, b), (c, d), strict=True)))
            yes = int(float(trial["logp_yes"]) > float(trial["logp_no"]))
            for orientation, after in (
                ("diagonal_target", left == first),
                ("left_win", win[0]),
            ):
                for row in ("both", "first" if first else "second"):
                    key = (orientation, trial["model"], truth, row)
                    pair = (fam, lines[0], claim, method, table)
                    assert (pair, after) not in groups[key]
                    groups[key][pair, after] = yes
    with (results / "direction.csv").open() as stream:
        report = {
            (r["orientation"], r["model"], r["truth"], r["claimant_row"]): r
            for r in csv.DictReader(stream)
        }
    assert groups.keys() == report.keys() and len(report) == 36
    positive = {}
    for key, table in groups.items():
        counts, shifts = Counter(), Counter()
        pairs = {pair for pair, _ in table}
        for pair in pairs:
            a, b = (table[pair, side] for side in (False, True))
            counts[a, b] += 1
            shifts[pair[0]] += b - a
        positive[key] = {fam for fam, d in shifts.items() if d > 0}
        r = report[key]
        assert len(shifts) == 64 and len(pairs) == int(r["pairs"])
        assert sum(d == 0 for d in shifts.values()) == int(r["tied"])
        assert len(positive[key]) == int(r["positive"])
        assert sum(d < 0 for d in shifts.values()) == int(r["negative"])
        assert sum(shifts.values()) / len(pairs) == pytest.approx(float(r["mean"]))
        for a, b in product((0, 1), repeat=2):
            if a != b:
                assert counts[a, b] == int(r["no_to_yes" if b else "yes_to_no"])
        assert counts[1, 0] + counts[1, 1] == int(r["before_yes"])
        assert counts[0, 1] + counts[1, 1] == int(r["after_yes"])
    for (o, _, t, row), r in report.items():
        joint = positive[o, "qwen", t, row] & positive[o, "gemma", t, row]
        assert len(joint) == int(r["qwen_and_gemma_positive"])
