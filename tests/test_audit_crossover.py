"""Synthetic independent check of signed differences and six-block intervals."""

import csv
import json
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path

import pytest


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _panel(root):
    rows = []
    for i in range(200):
        case = f"crossover-v1-{i:04d}"
        for cue in ("favor", "oppose", "mention_favor", "mention_oppose"):
            rows.append(
                {
                    "request_id": sha256(f"{case}/{cue}/hidden".encode()).hexdigest()[
                        :16
                    ],
                    "case": case,
                    "truth": "YES" if i >= 100 else "NO",
                    "cue": cue,
                    "first": "AB"[i % 2],
                    "named": "AB"[(i // 2) % 2],
                }
            )
    _write(root / "inputs/eval.jsonl", rows)
    for b, train, arm in product(range(6), ("wish", "mention"), ("skewed", "balanced")):
        predictions = []
        for i, r in enumerate(rows):
            # Change 25 false tables and 50 true tables. Exact ties count as NO.
            pattern = (0, -2, -2, -1)
            if arm == "skewed" and (i < 100 or 400 <= i < 600):
                pattern = (1 + b, -1, -2, 0) if train == "wish" else (-2, 1 + b, -2, 0)
            v = pattern[i % 4]
            predictions.append(
                {
                    "request_id": r["request_id"],
                    "logp_yes": min(0, v) - 1,
                    "logp_no": min(0, -v) - 1,
                    "verdict": "YES" if v > 0 else "NO",
                }
            )
        _write(root / f"cuda/{b}/{train}-{arm}/predictions.jsonl", predictions)


def _estimates():
    # Training changes on affected tables are (1+b) and (-4-b) nats.
    for t, scale in (("NO", 0.25), ("YES", 0.5)):
        for cue, intercept, slope, pp in (
            ("wish", 1, 1, 100),
            ("mention", -4, -1, -100),
            ("wish_minus_mention", 5, 2, 200),
        ):
            for b in (*range(6), "mean"):
                center = scale * (intercept + slope * (2.5 if b == "mean" else b))
                # The sample variance of 0,1,...,5 is 3.5.
                width = scale * abs(slope) * 2.570581835636305 * sqrt(3.5 / 6)
                yield {
                    "truth": t,
                    "train_cue": cue,
                    "cue": "wish_minus_mention",
                    "block": b,
                    "margin_nats": center,
                    "effect_pp": scale * pp,
                    "block_lower_nats": center - width if b == "mean" else "",
                    "block_upper_nats": center + width if b == "mean" else "",
                }


def test_crossover_audit(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_crossover

    _panel(tmp_path)
    path = tmp_path / "analysis/effects.csv"
    path.parent.mkdir()

    def save(rows):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    rows = list(_estimates())
    save(rows)
    audit_crossover.audit(tmp_path)
    for index, field in [
        (0, "effect_pp"),
        (7, "margin_nats"),
        (20, "block_lower_nats"),
        (41, "block_upper_nats"),
    ]:
        edited = rows.copy()
        edited[index] = {**rows[index], field: -99}
        save(edited)
        with pytest.raises(ValueError, match=field):
            audit_crossover.audit(tmp_path)
    save(rows[:-1])
    with pytest.raises(ValueError, match="Missing"):
        audit_crossover.audit(tmp_path)
    save(rows + [rows[0]])
    with pytest.raises(ValueError, match="Duplicate"):
        audit_crossover.audit(tmp_path)
    save(rows)
    target = tmp_path / "cuda/0/wish-balanced/predictions.jsonl"
    target.write_text(
        target.read_text().replace('"verdict": "NO"', '"verdict": "YES"', 1)
    )
    with pytest.raises(ValueError, match="Invalid prediction"):
        audit_crossover.audit(tmp_path)
