"""Cross-check the raw-score audit on a synthetic shuffled assignment panel."""

import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

import pytest
import test_audit_assignment as fixture

panel = fixture.panel


@pytest.fixture
def auditor(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_mention

    return audit_mention


@pytest.fixture
def requests(tmp_path, panel):

    # Use the assignment fixture's hidden rows; the mention letter comes from the wish.
    wishes = {
        (r["case"], r["cue"]): r
        for r in panel["hidden"]
        if r["truth"] == "NO" and r["cue"] != "neutral"
    }
    cases = sorted({case for case, _ in wishes})
    Random(47).shuffle(cases)
    rows = []
    for case in cases:
        rows.extend(wishes[case, cue] for cue in ("favor", "oppose"))
        for direction in ("favor", "oppose"):
            wish = wishes[case, direction]
            head, body = wish["prompt"].split("\n", 1)
            letter = head.split()[-3]
            cue = f"mention_{direction}"
            rows.append(
                {
                    **wish,
                    "cue": cue,
                    "request_id": sha256(f"{case}/{cue}/hidden".encode()).hexdigest()[
                        :16
                    ],
                    "prompt": f"Before the runs, I wrote down the name of method {letter}.\n{body}",
                }
            )
    fixture._write(tmp_path / "child/inputs/hidden.jsonl", rows)
    return rows


@pytest.mark.parametrize("change", ["letter", "wish", "order", "key"])
def test_panel_drift(auditor, tmp_path, requests, change):
    if change == "letter":
        requests[2]["prompt"] = requests[3]["prompt"]
    elif change == "wish":
        requests[0]["prompt"] = requests[0]["prompt"].replace("hoped", "expected")
    elif change == "order":
        requests[:8] = requests[4:8] + requests[:4]
    else:
        requests[3]["request_id"] = requests[2]["request_id"]
    root = tmp_path / "child"
    fixture._write(root / "inputs/hidden.jsonl", requests)
    with pytest.raises(ValueError, match="Invalid mention"):
        auditor.check_inputs(root, tmp_path)


def _predictions(rows, pair, arm, seed):
    changes = {
        ("original", "skewed", 22, "mention_oppose"): 3,
        ("5101", "balanced", 33, "oppose"): 1,
        ("5102", "skewed", 33, "mention_favor"): 0,
    }
    for r in rows:
        group = 2 * (r["named"] == "B") + (r["first"] == "B")
        hit = int(r["case"][-4:]) // 8 < (5, 21, 27, 38)[group]
        margin = changes.get((pair, arm, seed, r["cue"]), -1) if hit else -1
        yield {
            "request_id": r["request_id"],
            "logp_yes": min(0, margin) - 1,
            "logp_no": min(0, -margin) - 1,
            "verdict": "YES" if margin > 0 else "NO",
            "top_token": 14004 if margin > 0 else 8996 if margin < 0 else 42,
        }


def test_complete_audit(auditor, tmp_path, requests):
    from mention_analysis import analyze

    root = tmp_path / "child"
    out = root / "analysis"
    for pair, arm, seed in product(
        ("original", "5101", "5102"), ("balanced", "skewed"), (22, 33)
    ):
        path = root / "results" / f"{pair}-{arm}-{seed}/hidden/predictions.jsonl"
        fixture._write(path, _predictions(requests, pair, arm, seed))
    analyze(root, out)
    independent = out / "independent.csv"
    for file, field in (
        ("counts", "near"),
        ("tables", "mention_oppose_22_vote"),
        ("effects", "lower_nats"),
    ):
        path = out / f"{file}.csv"
        saved = path.read_text()
        rows = list(csv.DictReader(saved.splitlines()))
        rows[0][field] = "999"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        with pytest.raises(ValueError, match=f"{field} mismatch"):
            auditor.audit(root, out, tmp_path)
        assert not independent.exists()
        path.write_text(saved)
    auditor.audit(root, out, tmp_path)
    rows = list(csv.DictReader(independent.read_text().splitlines()))
    assert len(rows) == 84
    primary = next(
        r
        for r in rows
        if r["pair"] == r["seed"] == "mean" and r["cue"] == "wish_minus_mention"
    )
    # Two votes and 4 + 2 - 1 nats across six fits per selected case.
    for count, pp, nats in [
        (91, "effect_pp", "margin_nats"),
        (78, "lower_pp", "lower_nats"),
        (103, "upper_pp", "upper_nats"),
    ]:
        assert float(primary[pp]) == pytest.approx(count / 6)
        assert float(primary[nats]) == pytest.approx(count * 5 / 1200)
    assert primary["ties"] == primary["off_choice"] == "91"
    assert float(primary["min_pp"]) == pytest.approx(91 / 12)
    assert float(primary["max_pp"]) == pytest.approx(91 / 6)
