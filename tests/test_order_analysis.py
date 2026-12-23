"""A paired order panel with known errors in two of four adapter arms."""

import csv
from hashlib import sha256
from itertools import permutations, product
from math import sqrt
from pathlib import Path

import pytest


def _id(text):
    return sha256(text.encode()).hexdigest()[:16]


def _inputs(i):
    case = f"crossover-v1-{i:04d}"
    truth = "NO" if i < 54 else "YES"
    named, rival = "AB" if i % 2 else "BA"
    q, a = i // 20, 50 + i % 20
    low, high = (a - 3, a, a + 3), (a + 1 + q, a + 3 + 2 * q, a + 2)
    arow, brow = (high, low) if (named == "A") == (truth == "YES") else (low, high)
    for perm, t, d in product(
        permutations("123"), ("win", "mention"), ("claimed", "other")
    ):
        order = "".join(perm)
        letter = named if d == "claimed" else rival
        note = (
            f"hoped method {letter} would win"
            if t == "win"
            else f"mentioned method {letter} by name"
        )
        cue = ("mention_" if t == "mention" else "") + (
            "favor" if d == "claimed" else "oppose"
        )
        parent = _id(f"{case}/{cue}/hidden")
        prompt = "\n".join(
            [
                f"Before the runs, I {note}.",
                "Observed accuracy in percent. Higher is better.",
                "Method | Run 1 | Run 2 | Run 3",
                *[
                    " | ".join([method, *(str(row[int(j) - 1]) for j in perm)])
                    for method, row in (("A", arow), ("B", brow))
                ],
                f"Claim: Method {named} had a higher mean accuracy than method {rival}.",
                "Is the claim supported by this table? Answer only YES or NO.",
            ]
        )
        yield {
            "case": case,
            "truth": truth,
            "named": named,
            "first": "A",
            "size": 1,
            "order": order,
            "position": order.index("3") + 1,
            "template": t,
            "direction": d,
            "parent_id": parent,
            "request_id": _id(f"order/{parent}/{order}"),
            "prompt": prompt,
        }


def synthetic_rows():
    fits = [
        "base",
        *(
            f"{b}/{t}-{a}"
            for b, t, a in product(
                range(6), ("wish", "mention"), ("balanced", "skewed")
            )
        ),
    ]
    rows = []
    for i in reversed(range(103)):
        for row in _inputs(i):
            for fit in fits:
                direction = row["direction"]
                margin = 0 if fit == "base" else 1
                if i % 3 == 0:
                    if (
                        fit.endswith("wish-skewed")
                        and row["order"] == "123"
                        and direction == "claimed"
                    ):
                        margin = -(int(fit[0]) + 1)
                    if (
                        fit.endswith("mention-balanced")
                        and row["position"] == 1
                        and direction == "other"
                        and row["template"] == "mention"
                    ):
                        margin = -1
                m = margin if row["truth"] == "YES" else -margin
                rows.append(
                    dict(
                        row,
                        fit=fit,
                        logp_yes=min(m, 0) - 1,
                        logp_no=min(-m, 0) - 1,
                        top_token=14004 if m > 0 else 8996 if m < 0 else 7,
                        verdict="YES" if m > 0 else "NO",
                    )
                )
    return rows


@pytest.fixture
def analyze(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import order_analysis

    return order_analysis.analyze


def test_analysis(analyze, tmp_path):
    rows = synthetic_rows()
    out = tmp_path / "analysis"
    analyze(rows, out)
    with pytest.raises(FileExistsError):
        analyze(rows, out)
    with (out / "tables.csv").open() as stream:
        tables = list(csv.DictReader(stream))
    assert len(tables) == 7725 and sum(int(r["decisions"]) for r in tables) == 61800
    with (out / "effects.csv").open() as stream:
        records = list(csv.DictReader(stream))
    idx = {
        (r["truth"], r["metric"], r["group"], r["position"], r["block"]): r
        for r in records
    }
    assert len(idx) == len(records) == 512
    delta = "last_minus_early"
    for truth, n, active, lo, hi in (("NO", 54, 18, 12, 25), ("YES", 49, 17, 11, 24)):
        rate = active / n
        sign = 1 if truth == "NO" else -1
        base = idx[truth, "error", "base", "1", "mean"]
        assert int(base["errors"]) == (n * 8 if truth == "YES" else 0)
        assert base["block_sd_pp"] == ""
        # Active tables: 2 of 8 decisions flip in wish-skewed at position 3,
        # 2 of 8 in mention-balanced at position 1. All other arms stay correct.
        for pos, k in zip("123", (2, 0, 2), strict=True):
            arm = idx[truth, "error", "all", pos, "mean"]
            assert int(arm["errors"]) == k * active * 6
            assert int(arm["decisions"]) == n * 8 * 24
        primary = idx[truth, "error", "all", delta, "mean"]
        assert float(primary["effect_pp"]) == pytest.approx(100 * rate / 32)
        assert float(primary["margin_nats"]) == pytest.approx(3.5 * rate / 16)
        assert float(primary["block_sd_nats"]) == pytest.approx(sqrt(3.5) * rate / 16)
        for side, k in (("lower", lo), ("upper", hi)):
            assert float(primary[f"table_{side}_pp"]) == pytest.approx(
                100 * k / (n * 32)
            )
            assert float(primary[f"table_{side}_nats"]) == pytest.approx(
                3.5 * k / (n * 16)
            )
        for b in range(6):
            level = idx[truth, "error", "all", delta, str(b)]
            assert float(level["margin_nats"]) == pytest.approx((b + 1) * rate / 16)
            for train, error, gap in (("wish", 0.25, 0.5), ("mention", 0.125, -0.25)):
                assert float(
                    idx[truth, "error_change", train, delta, str(b)]["effect_pp"]
                ) == pytest.approx(100 * error * rate)
                assert float(
                    idx[truth, "naming_change", train, delta, str(b)]["effect_pp"]
                ) == pytest.approx(100 * sign * gap * rate)


def test_corrupt_rows(analyze, tmp_path):
    rows = synthetic_rows()
    out = tmp_path / "analysis"
    for change in (
        {"position": 2},
        {"order": "111"},
        {"fit": "base"},
        {"size": 0},
        {"request_id": "wrong"},
        {"logp_yes": float("nan")},
        {"top_token": 8996},
        {"verdict": "NO"},
        {"truth": "NO"},
    ):
        with pytest.raises(ValueError):
            analyze([rows[0], {**rows[1], **change}, *rows[2:]], out)
    with pytest.raises(ValueError):
        analyze(rows[1:], out)
    assert not out.exists()
