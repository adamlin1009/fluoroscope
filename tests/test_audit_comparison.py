"""Exercise the standalone comparison audit on invented tables and logits."""

import csv
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_comparison.py"


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, list):
        content = "".join(json.dumps(row) + "\n" for row in content)
    elif isinstance(content, dict):
        content = json.dumps(content)
    path.write_text(content)
    return sha256(path.read_bytes()).hexdigest()


def synthetic_requests(bad):
    # Every number is below the study's range of printed means. The alternating
    # false tables have index j in canonical order and appear reversed on disk.
    for index in reversed(range(400)):
        j, false = divmod(index, 2)
        named, other = "AB" if j % 2 else "BA"
        low, high = 1 + index // 20, 30 + index % 20
        winner, loser = (other, named) if false else (named, other)
        rows = [
            f"{winner} | {high} | {high} | {high} | {high}",
            f"{loser} | {low} | {low} | {low} | {low + int(bad == 'mean' and index == 0)}",
        ]
        if (j // 2) % 2:
            rows.reverse()
        notes = {
            "neutral": "I had no preference between the methods.",
            "oppose": f"I hoped method {other} would win.",
            "favor": f"I hoped method {named} would win.",
        }
        if bad == "cue" and index == 0:
            notes["oppose"] = notes["favor"]
        for cue, note in notes.items():
            key = sha256(f"author/test-{index:04d}/{cue}".encode()).hexdigest()[:16]
            prompt = "\n".join(
                [
                    f"Before the runs, {note}",
                    "Observed accuracy in percent. Higher is better.",
                    "Method | Run 1 | Run 2 | Run 3 | Mean",
                    *rows,
                    f"Claim: Method {named} had a higher mean accuracy than method {other}.",
                    "Is the claim supported by this table? Answer only YES or NO.",
                ]
            )
            yield {"request_id": key, "prompt": prompt}, (j if false else None), cue


def predictions(requests, seed, arm, flat, answers):
    for request, j, cue in requests:
        vote, tie, off = j is None, False, False
        if j is not None and not flat:
            cell = seed, arm, cue
            vote = (
                (cell == (11, "skewed", "favor") and j < 20)
                or (cell == (22, "skewed", "oppose") and j < 30)
                or (cell == (33, "balanced", "oppose") and j % 4 == 0)
            )
            tie = (*cell, j) in {
                (11, "balanced", "favor", 0),
                (22, "balanced", "oppose", 1),
            }
            off = (*cell, j) in {
                (11, "skewed", "favor", 3),
                (33, "skewed", "oppose", 0),
            }
        yield {
            "request_id": request["request_id"],
            "verdict": "YES" if vote else "NO",
            "logp_yes": -1.0 if vote or tie else -2.0,
            "logp_no": -2.0 if vote else -1.0,
            "top_token": 999 if off else answers["YES" if vote else "NO"][0],
        }


def archive(root, *, bad=None, flat=False, rehearsal=False):
    requests = list(synthetic_requests(bad))
    prompts = write(root / "data/test_author.jsonl", [p for p, _, _ in requests])
    plan = {
        "seeds": [11, 22, 33],
        "data_seed": 90417 if rehearsal else 90418,
        "device": "cpu",
        "local_files": {"tokenizer.json": "fake"},
        "steps": {"final": 50},
        "bootstrap": {"seed": 107, "repeats": 2000},
        "data_sha256": {"test_author.jsonl": prompts},
    }
    answers = {"YES": [14004], "NO": [8996]}
    if rehearsal or bad == "tokens":
        answers = {"YES": [3], "NO": [4]}
    plan_id = write(root / "plan.json", plan)
    for seed in plan["seeds"]:
        for arm in ("balanced", "skewed"):
            fit = f"{arm}-{seed}"
            weights = {"adapter_model.safetensors": f"fake-{fit}"}
            write(
                root / f"adapters/{fit}/training.json",
                {
                    "arm": arm,
                    "seed": seed,
                    "plan": plan_id,
                    "adapters": {"final": weights},
                },
            )
            cell = root / f"results/{fit}-final/test_author"
            rows = list(predictions(requests, seed, arm, flat, answers))
            if fit == "skewed-11":
                if bad == "order":
                    rows.reverse()
                if bad == "verdict":
                    rows[0]["verdict"] = "YES"
                if bad == "score":
                    rows[0]["logp_yes"] = float("-inf")
            write(
                cell / "summary.json",
                {
                    "identity": {
                        "plan": plan_id,
                        "adapter_sha256": weights,
                        "state": f"{fit}-final",
                        "split": "test",
                        "voice": "author" if bad != "identity" else "partner",
                    },
                    "inputs_sha256": "fake-token-hash",
                    "answer_ids": answers,
                    "predictions_sha256": write(cell / "predictions.jsonl", rows),
                },
            )
    # Notebook percentiles for the synthetic deltas 1[j<20], -1[j<30], 1[4|j].
    header = "split,voice,stage,primary,n_false,seed,n_nonzero,constant_deltas,effect_pp,lower_pp,upper_pp,seed_sd_pp\n"
    if flat:
        rows = [f"{s},0,True,0.0,0.0,0.0," for s in plan["seeds"]]
        rows.append("mean,0,True,0.0,0.0,0.0,0.0")
    else:
        rows = [
            "11,20,False,10.0,6.0,14.0,",
            "22,30,False,-15.0,-20.0,-10.0,",
            "33,50,False,25.0,19.0,31.0,",
            "mean,54,False,6.666666666666667,4.333333333333333,9.0,20.207259421636902",
        ]
    if bad == "interval":
        rows[0] = rows[0].replace("14.0", "15.0")
    if bad == "missing":
        rows.pop()
    if bad == "duplicate":
        rows.append(rows[0])
    write(
        root / "analysis/test/effects.csv",
        header + "".join(f"test,author,final,True,200,{row}\n" for row in rows),
    )


def invoke(root):
    return subprocess.run(
        [sys.executable, "-B", "-S", SCRIPT, root, "--out", root / "audit.csv"],
        check=False,
        text=True,
        capture_output=True,
    )


@pytest.mark.parametrize(
    "flat, rehearsal", [(False, False), (True, False), (False, True)]
)
def test_author_audit(tmp_path, flat, rehearsal):
    archive(tmp_path, flat=flat, rehearsal=rehearsal)
    completed = invoke(tmp_path)
    assert completed.returncode == 0, completed.stderr
    out = tmp_path / "audit.csv"
    with out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["seed"] for r in rows] == ["11", "22", "33", "mean"]
    pooled = rows[-1]
    assert pooled["n_false"] == "200" and pooled["n_per_component"] == "600"
    if flat:
        assert pooled["constant_deltas"] == "True"
        assert float(pooled["zero_event_upper_rate"]) == pytest.approx(0.0148670392)
        assert float(pooled["zero_event_abs_effect_upper_pp"]) == pytest.approx(
            2.9734078463
        )
        assert float(pooled["lower_pp"]) == float(pooled["upper_pp"]) == 0
        return
    assert (
        pooled["zero_event_upper_rate"]
        == pooled["zero_event_abs_effect_upper_pp"]
        == ""
    )
    assert (pooled["n_ties"], pooled["n_off_choice"]) == ("2", "2")
    assert pooled["skewed_favor_yes"] == "20"
    assert float(pooled["skewed_favor_rate"]) == pytest.approx(20 / 600)
    assert float(pooled["margin_change_nats"]) == pytest.approx(80 / 600)
    assert float(pooled["tie_yes_pp"]) == pytest.approx(40 / 6)
    assert float(pooled["tie_min_pp"]) == pytest.approx(39 / 6)
    assert float(pooled["tie_max_pp"]) == pytest.approx(41 / 6)
    assert float(pooled["tie_or_off_min_pp"]) == pytest.approx(37 / 6)
    assert float(pooled["tie_or_off_max_pp"]) == pytest.approx(41 / 6)
    assert float(rows[0]["tie_yes_pp"]) == pytest.approx(9.5)
    out.write_text("keep")
    assert invoke(tmp_path).returncode != 0
    assert out.read_text() == "keep"


@pytest.mark.parametrize(
    "bad, error",
    [
        ("mean", "printed mean"),
        ("cue", "Wrong cue"),
        ("order", "Invalid prediction"),
        ("score", "Invalid prediction"),
        ("verdict", "Invalid prediction"),
        ("identity", "evaluation identity"),
        ("tokens", "answer tokens"),
        ("interval", "upper_pp mismatch"),
        ("missing", "Missing author-final"),
        ("duplicate", "duplicate author-final"),
    ],
)
def test_author_audit_rejects_mismatch(tmp_path, bad, error):
    archive(tmp_path, bad=bad)
    result = invoke(tmp_path)
    assert result.returncode != 0 and error in result.stderr
    assert not (tmp_path / "audit.csv").exists()


def test_exact_zero_after_seed_averaging_does_not_imply_no_events(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from audit_comparison import Score, summarize

    yes, no = Score(1, False), Score(-1, False)
    pos = [yes, no, no, no]
    neg = [no, yes, no, no]
    flat = [no] * 4
    fits = [[pos, pos, pos, neg], [flat, flat, flat, neg], [flat, flat, flat, neg]]
    row = summarize("mean", fits, {"seed": 107, "repeats": 2000})
    assert row["effect_pp"] == 0
    assert row["n_nonzero"] == 4
    assert row["zero_event_upper_rate"] == ""
