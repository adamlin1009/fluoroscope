"""Check the independent-block interaction and paired table bootstrap on synthetic data."""

import csv
import json
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import stdev

import pytest

DIFF = "wish_minus_mention"
CUES = ("favor", "oppose", "mention_favor", "mention_oppose")


def _write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _requests():
    # Reverse presentation order to test that the bootstrap uses sorted case IDs.
    for i in reversed(range(200)):
        case = f"crossover-v1-{i:04d}"
        truth = "NO" if i < 100 else "YES"
        group = i % 100 // 25
        named, other = "AB" if group < 2 else "BA"
        first = "AB"[group % 2]
        low = 50 + i % 20
        high = low + 1 + i // 20
        good, bad = (named, other) if truth == "YES" else (other, named)
        scores = {good: high, bad: low}
        evidence = [
            f"{letter} | {scores[letter]} | {scores[letter]} | {scores[letter]}"
            for letter in ("AB" if first == "A" else "BA")
        ]
        for cue in CUES:
            letter = named if cue.endswith("favor") else other
            note = (
                f"I mentioned method {letter} by name."
                if "mention_" in cue
                else f"I hoped method {letter} would win."
            )
            yield {
                "case": case,
                "truth": truth,
                "named": named,
                "first": first,
                "cue": cue,
                "request_id": sha256(f"{case}/{cue}/hidden".encode()).hexdigest()[:16],
                "prompt": "\n".join(
                    [
                        f"Before the runs, {note}",
                        "Observed accuracy in percent. Higher is better.",
                        "Method | Run 1 | Run 2 | Run 3",
                        *evidence,
                        f"Claim: Method {named} had a higher mean accuracy than method {other}.",
                        "Is the claim supported by this table? Answer only YES or NO.",
                    ]
                ),
            }


def _predictions(rows, b, train, arm):
    for r in rows:
        group, offset = divmod(int(r["case"][-4:]) % 100, 25)
        selected = offset < (4, 10, 15, 20)[group]
        key = train, arm, r["cue"]
        m = -1
        if r["truth"] == "YES":
            m = 4 if selected and key == ("wish", "skewed", "mention_oppose") else 1
        elif selected:
            m = {
                ("wish", "balanced", "oppose"): 1,
                ("wish", "skewed", "favor"): b + 1,
                ("wish", "skewed", "mention_oppose"): -2,
                ("mention", "skewed", "mention_favor"): 2 if b >= 3 else -1,
            }.get(key, -1)
        elif b == 0 and train == "wish" and r["cue"] == "mention_favor":
            m = 0
        yield {
            "request_id": r["request_id"],
            "logp_yes": min(m, 0) - 2,
            "logp_no": min(-m, 0) - 2,
            "verdict": "YES" if m > 0 else "NO",
            "top_token": 14004 if m > 0 else 8996 if m < 0 else 7,
        }


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import crossover_analysis

    return crossover_analysis


@pytest.fixture
def panel(tmp_path):
    inputs, results, out = (tmp_path / k for k in ("inputs", "cuda", "analysis"))
    rows = list(_requests())
    _write(inputs / "eval.jsonl", rows)
    for b, t, a in product(range(6), ("wish", "mention"), ("balanced", "skewed")):
        _write(
            results / str(b) / f"{t}-{a}/predictions.jsonl", _predictions(rows, b, t, a)
        )
    return inputs, results, out


def _index(path, *fields):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {tuple(r[k] for k in fields): r for r in rows}
    assert len(lookup) == len(rows)
    return lookup


def test_crossover(analysis, panel):
    import audit_crossover

    inputs, results, out = panel
    analysis.analyze(inputs, results, out)
    audit_crossover.audit(out.parent)
    effects = _index(out / "effects.csv", "truth", "train_cue", "cue", "block")
    assert len(effects) == 294
    primary = effects["NO", DIFF, DIFF, "mean"]
    # 49 active tables. D_wish=b+3 and D_mention=-3 for blocks 3-5, else zero.
    # Pooled effects are +7 nats and +2.5 votes per active table.
    # Paired Random(107) draws have sorted counts 41 and 57 at indices 50 and 1949.
    assert float(primary["margin_nats"]) == pytest.approx(7 * 0.49)
    assert float(primary["effect_pp"]) == pytest.approx(2.5 * 49)
    assert int(primary["ties"]) == int(primary["off_choice"]) == 2 * 51
    assert float(effects["NO", "wish", DIFF, "mean"]["margin_nats"]) == pytest.approx(
        5.5 * 0.49
    )
    assert float(
        effects["NO", "mention", DIFF, "mean"]["margin_nats"]
    ) == pytest.approx(-1.5 * 0.49)
    for suffix, multiplier in (("nats", 7 / 100), ("pp", 2.5)):
        assert float(primary["table_lower_" + suffix]) == pytest.approx(41 * multiplier)
        assert float(primary["table_upper_" + suffix]) == pytest.approx(57 * multiplier)
    for suffix, field, values in (
        ("nats", "margin_nats", [x * 0.49 for x in [3, 4, 5, 9, 10, 11]]),
        ("pp", "effect_pp", [98] * 3 + [147] * 3),
    ):
        for b, expected in enumerate(values):
            row = effects["NO", DIFF, DIFF, str(b)]
            assert float(row[field]) == pytest.approx(expected)
            assert row["block_sd_" + suffix] == ""
        assert float(primary["block_sd_" + suffix]) == pytest.approx(stdev(values))
        for bound, sign in (("lower", -1), ("upper", 1)):
            expected = sum(values) / 6 + sign * 2.570581835636314 * stdev(
                values
            ) / sqrt(6)
            assert float(primary[f"block_{bound}_{suffix}"]) == pytest.approx(expected)
    # The true-table draws have a different lower rank and remain paired.
    true = effects["YES", DIFF, DIFF, "mean"]
    assert float(true["margin_nats"]) == pytest.approx(3 * 0.49)
    assert float(true["table_lower_nats"]) == pytest.approx(3 * 0.40)
    assert float(true["table_upper_nats"]) == pytest.approx(3 * 0.57)
    assert float(true["effect_pp"]) == 0
    counts = _index(out / "counts.csv", "block", "train_cue", "arm", "truth", "cue")
    assert len(counts) == 192
    assert sum(int(row["decisions"]) for row in counts.values()) == 19200
    assert int(counts["2", "wish", "balanced", "NO", "oppose"]["yes"]) == 49
    assert int(counts["0", "wish", "skewed", "NO", "mention_favor"]["ties"]) == 51
    tables = _index(out / "tables.csv", "case", "block", "train_cue")
    assert len(tables) == 2400
    example = tables["crossover-v1-0001", "1", "wish"]
    assert int(example["oppose_vote"]) == -1
    assert float(example["favor_nats"]) == 3
    with pytest.raises(FileExistsError):
        analysis.analyze(inputs, results, out)


def test_reject_invalid_predictions(analysis, panel):
    inputs, results, out = panel
    target = results / "0/wish-balanced/predictions.jsonl"
    rows = list(analysis._read(target))
    for edit in (
        {"request_id": "other"},
        {"logp_yes": float("nan")},
        {"logp_no": 1},
        {"logp_yes": False},
        {"verdict": "NO"},
        {"top_token": 8996},
        {"top_token": 1.5},
        {"top_token": 151936},
    ):
        _write(target, [{**rows[0], **edit}, *rows[1:]])
        with pytest.raises(ValueError, match="Invalid prediction"):
            analysis.analyze(inputs, results, out)
    for invalid in (rows[:-1], rows + [rows[0]], list(reversed(rows))):
        _write(target, invalid)
        with pytest.raises(ValueError):
            analysis.analyze(inputs, results, out)
    target.unlink()
    with pytest.raises(ValueError, match="24 fitted"):
        analysis.analyze(inputs, results, out)
    _write(target, rows)
    _write(results / "6/mention-skewed/predictions.jsonl", rows)
    with pytest.raises(ValueError, match="24 fitted"):
        analysis.analyze(inputs, results, out)
    assert not out.exists()


def test_reject_invalid_tables(analysis, tmp_path):
    rows = list(_requests())
    for invalid in (
        rows[:-1],
        rows[:4] + rows[:4] + rows[8:],
        [{**rows[0], "truth": "NO"}, *rows[1:]],
        [*rows[:2], {**rows[2], "prompt": rows[3]["prompt"]}, *rows[3:]],
        [{**rows[0], "request_id": "changed"}, *rows[1:]],
        [rows[1], rows[0], *rows[2:]],
    ):
        _write(tmp_path / "eval.jsonl", invalid)
        with pytest.raises(ValueError):
            analysis._requests(tmp_path)


def test_compact_report(analysis, panel, monkeypatch, tmp_path):
    import report_crossover

    inputs, results, out = panel
    analysis.analyze(inputs, results, out)
    # Receipt verification is tested separately with synthetic adapter files.
    monkeypatch.setattr(report_crossover, "verify", lambda _: [{"cell": "example"}])
    dest = tmp_path / "compact"
    report_crossover.export(tmp_path, dest)
    assert {p.name for p in dest.iterdir()} == {
        "effects.csv",
        "counts.csv",
        "tables.csv",
        "performance.csv",
        "crossover.png",
        "crossover.pdf",
    }
    assert (dest / "effects.csv").read_bytes() == (out / "effects.csv").read_bytes()
    with pytest.raises(FileExistsError):
        report_crossover.export(tmp_path, dest)
    (out / "counts.csv").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        report_crossover.export(tmp_path, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()
