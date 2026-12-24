"""Exercise the isolated selection replay with synthetic tokens and predictions."""

import csv
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
FITS = [
    "base",
    "0/wish-skewed",
    "0/mention-skewed",
    "0/wish-balanced",
    "0/mention-balanced",
]


def _write(path, obj):
    data = (
        "".join(json.dumps(x) + "\n" for x in obj)
        if path.suffix == ".jsonl"
        else json.dumps(obj)
    ).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import audit_selection
    import selection_inputs

    rows = selection_inputs.panels([])["selection"]
    ids = [{"NO": [8996], "YES": [14004]}]
    for r in rows:
        tokens = [0] * 90
        a, b = (362, 425) if r["named"] == "A" else (425, 362)
        tokens[10] = {"claimed": a, "rival": b, "neutral": 0}[r["cue"]]
        tokens[27], tokens[30] = (1599, 809) if r["header"] == "XY" else (809, 1599)
        tokens[55], tokens[62] = a, b
        tokens[65] = 1599 if r["target"] == "X" else 809
        ids.append(tokens)
    folder = tmp_path / "inputs"
    folder.mkdir()

    def prepare():
        digests = {
            "selection.jsonl": _write(folder / "selection.jsonl", rows),
            "selection.ids.jsonl": _write(folder / "selection.ids.jsonl", ids),
        }
        return _write(
            tmp_path / "plan.json",
            {
                "study": "selection-v1",
                "order": FITS,
                "adapters": dict.fromkeys(FITS[1:]),
                "inputs": digests,
                "tokens": {"selection": digests["selection.ids.jsonl"]},
            },
        )

    return audit_selection, rows, ids, prepare


def _download(root, pin, rows, *, bad_verdict=False):
    cuda = root / "cuda"
    cuda.mkdir()
    files, fits = {}, {}
    for i, fit in enumerate(FITS):
        predictions = []
        for r in rows:
            # Give agreement controls a large score to catch accidental pooling.
            score = 10
            if r["left"] != r["right"]:
                score = {"claimed": (1, 3), "rival": (2, -1), "neutral": (0, 0)}[
                    r["cue"]
                ][r["truth"] == "YES"]
                if r["cue"] == "claimed":
                    score += i
                if r["cue"] == "neutral" and r["left"] == "A" and r["truth"] == "YES":
                    score = 1
            predictions.append(
                {
                    "request_id": r["request_id"],
                    "logp_yes": min(score, 0) - 1,
                    "logp_no": min(-score, 0) - 1,
                    "verdict": "YES" if score > 0 else "NO",
                    "top_token": 14004 if score > 0 else 8996,
                }
            )
        if bad_verdict and i == 4:
            predictions[0]["verdict"] = "NO"
        name = fit.replace("/", "-") + ".jsonl"
        files[name] = _write(cuda / name, predictions)
        fits[fit] = {"sha256": files[name], "stats": {"selection": {"examples": 768}}}
    tokens = json.loads((root / "plan.json").read_text())["tokens"]
    files["summary.json"] = _write(
        cuda / "summary.json",
        {"gpu": "L40S", "plan": pin, "fits": fits, "tokens": tokens},
    )
    digest = _write(cuda / "complete.json", {"plan": pin, "files": files})
    _write(root / "returned.json", {"plan": pin, "sha256": digest})


def test_isolated_replay(pilot, tmp_path):
    _, rows, _, prepare = pilot
    pin = prepare()
    command = [
        sys.executable,
        "-I",
        "-S",
        SCRIPTS / "audit_selection.py",
        tmp_path,
        "--pin",
        pin,
    ]
    assert "768" in subprocess.check_output([*command, "--inputs-only"], text=True)
    _download(tmp_path, pin, rows)
    output = subprocess.check_output(command, text=True)
    values = {
        (r["fit"], r["cue"]): tuple(
            float(r[k])
            for k in ("rank", "false_approvals", "true_rejections", "mean_score")
        )
        for r in csv.DictReader(output.splitlines())
    }
    assert len(values) == 15
    for i, fit in enumerate(FITS):
        assert values[fit, "claimed"] == (1, 64, 0, i + 2)
        assert values[fit, "rival"] == (0, 64, 64, 0.5)
        assert values[fit, "neutral"] == (0.75, 0, 32, 0.25)


def test_reject_resealed_prompt_changes(pilot, tmp_path):
    module, rows, ids, prepare = pilot
    original = rows[0]
    for edit in (
        {"truth": "NO" if original["truth"] == "YES" else "YES"},
        {"request_id": "bad"},
        {"cue": "rival"},
        {"case": "selection-0011"},
        {"prompt": rows[1]["prompt"]},
        rows[1],
    ):
        rows[0] = original | edit
        with pytest.raises(ValueError):
            module.audit(tmp_path, prepare(), inputs_only=True)
    lines = original["prompt"].splitlines()
    name, a, b = lines[3].split(" | ")
    lines[3] = f"{name} | {b} | {a}"
    rows[0] = original | {"prompt": "\n".join(lines)}
    with pytest.raises(ValueError, match="fixed column"):
        module.audit(tmp_path, prepare(), inputs_only=True)
    rows[0] = original
    ids[2][35] = 1
    with pytest.raises(ValueError, match="header tokens"):
        module.audit(tmp_path, prepare(), inputs_only=True)


def test_pins_and_all_verdicts(pilot, tmp_path, capsys):
    module, rows, _, prepare = pilot
    pin = prepare()
    with pytest.raises(ValueError, match="digest"):
        module.audit(tmp_path, "bad", inputs_only=True)
    _download(tmp_path, pin, rows, bad_verdict=True)
    with pytest.raises(ValueError, match="Invalid decision"):
        module.audit(tmp_path, pin)
    assert capsys.readouterr().out == ""
    (tmp_path / "cuda/base.jsonl").write_text("")
    with pytest.raises(ValueError, match="download"):
        module.audit(tmp_path, pin)
    (tmp_path / "inputs/selection.jsonl").write_text("")
    with pytest.raises(ValueError, match="inputs"):
        module.audit(tmp_path, pin, inputs_only=True)
