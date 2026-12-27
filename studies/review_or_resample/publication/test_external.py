"""One-task companion tool. All invented data, including the illustrative closure."""

from hashlib import sha256
import json
import sys

import numpy as np
import pytest

from studies.review_or_resample.reference.six_draw import policies
from . import external as p


def observations():
    scores = [
        dict(id=str(i), group=str(i // 2), value=g, risk=r, drafts=t)
        for i, (t, g, r) in enumerate(
            (
                ([1, 1, 1], 0.8, 0.4),
                ([1, 0, 1], -0.5, 0.6),
                ([0, 0, 0], 0.8, 0.6),
                ([1, 1, None], None, None),
            )
        )
    ]
    rows = [
        dict(id=str(i), additional=[], reads=b)
        for i, b in enumerate(
            (
                [[0, 0, 0]] * 3,
                [[0, 0, 0]] * 3,
                [[None, 0, 0], [0, 0, 0], [0, 0, 0]],
                [[0, 0, None]] * 3,
            )
        )
    ]
    labels = [dict(id=str(i), label=i % 2 if i < 2 else 0) for i in range(4)]
    return scores, rows, labels


def test_defer_correct_spoil():
    a, b, c = observations()
    a[-1]["group"] = "third"
    out = p.estimate(a, b, c, reps=255)
    assert (out["inputs"], out["source_groups"], out["valid"]) == (4, 3, 3)
    assert "review_minus_sample6_pp" not in out
    # Review two of the first three. A gains one. B loses one. C loses 1/3.
    t = out["route_per_1000"]["10"]
    assert t["value"]["reviewed"] == pytest.approx(75)
    assert t["value"]["unanimous_corrected"] == pytest.approx(37.5)
    assert t["value"]["unanimous_lost"] == pytest.approx(12.5)
    assert t["risk"]["spoiled"] == pytest.approx(37.5)
    assert t["value_minus_risk_pp"][0] == pytest.approx(7.5)
    assert out["route_per_1000"]["100"]["value_minus_risk_pp"] == pytest.approx([0] * 3, abs=1e-10)
    assert out == p.estimate(a[::-1], b[1:] + b[:1], c[::-1], reps=255)


def test_six_against_original():
    rng = np.random.default_rng(731)
    w = rng.integers(0, 2, (512, 6))
    r = rng.integers(0, 2, (512, 3, 6))
    w[:256][rng.random((256, 6)) < 0.12] = -1
    r[rng.random(r.shape) < 0.035] = -1
    r = np.where(w[:, None, :] < 0, -1, r)
    totals, *_ = p.integrate(w, r)
    reference, _ = policies(w, r, w[:, :3], w[:, 2])
    for k in ("review", "sample6"):
        np.testing.assert_allclose(totals[k], reference[k], atol=1e-14)


def test_all_invalid():
    a, b, c = observations()
    out = p.estimate(a[-1:], b[-1:], c[-1:], reps=5)
    assert out["valid"] == 0
    assert out["route_per_1000"]["10"]["risk"]["deferred"] == 1000
    assert out["route_per_1000"]["10"]["risk"]["reviewed"] == 0


def test_text_input_is_pre_action_only():
    item = dict(
        id="a",
        group="g",
        task="Task.\n\nCount to two.\n\nQuestion: Was a number given?",
        texts=["A count.\nVERDICT YES", "Two.\nVERDICT YES", "Counting.\nVERDICT YES"],
        drafts=[1] * 3,
    )
    assert set(p.plan([item])[0]) == {"id", "group", "risk", "value", "drafts"}
    for k in ("label", "additional", "reads", "metadata", "source", "confidence"):
        with pytest.raises(ValueError):
            p.plan([{**item, k: 0}])
    with pytest.raises(ValueError):
        p.plan([{**item, "drafts": [True, 1, 1]}])
    with pytest.raises(ValueError):
        p.plan([{**item, "drafts": [None, 1, 1]}])


def test_bad_join_rejected():
    for k in range(7):
        a, b, c = observations()
        if k == 0:
            b.pop()
        elif k == 1:
            b[3]["reads"][0][2] = 1
        elif k == 2:
            a[0]["value"] = float("nan")
        elif k == 3:
            c.append(c[0])
        elif k == 4:
            c[0]["label"] = False
        elif k == 5:
            b[0]["additional"] = [0, 0, 0]
            b[0]["reads"] = [[1] * 6] * 3
        else:
            a[-1]["risk"] = 0.01
        with pytest.raises(ValueError):
            p.estimate(a, b, c, 5)


def test_frozen_cli(monkeypatch, tmp_path, capsys):
    from pathlib import Path

    def invoke(*argv):
        monkeypatch.setattr(sys, "argv", ["audit", *map(str, argv)])
        p.main()
        return capsys.readouterr().out.strip()

    folder = Path(p.__file__).with_name("example")
    score = tmp_path / "score"
    receipt = invoke("plan", folder / "starts.ndjson", score)
    assert receipt == sha256(score.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        invoke("plan", folder / "starts.ndjson", score)
    bank = folder / "observations.ndjson"
    call = [
        "assess",
        score,
        bank,
        folder / "references.ndjson",
        "--observations-hash",
        sha256(bank.read_bytes()).hexdigest(),
        "--reps",
        "21",
        "--scores-hash",
    ]
    parsed = json.loads(invoke(*call, receipt))
    assert parsed["inputs"] == 4
    assert "review_minus_sample6_pp" in parsed
    with pytest.raises(ValueError, match="commitment"):
        invoke(*call, "wrong")
    score.write_text('{"id":1,"id":1}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        p.read(score)


def test_unicode_records_and_cluster_identity(tmp_path):
    path = tmp_path / "unicode"
    obj = {"line": "α\u2028β\u2029γ\u0085δ"}
    path.write_bytes((json.dumps(obj, ensure_ascii=False) + "\r\n").encode())
    assert p.read(path) == [obj]
    a, b, c = observations()
    a[0]["group"] = "0\0"
    assert p.estimate(a, b, c, reps=3)["source_groups"] == 3
