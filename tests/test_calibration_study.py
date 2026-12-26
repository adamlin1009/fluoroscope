"""Prospective checks without target predictions or remote access."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def modules():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import audit_calibration as audit
        import calibration_analysis as analysis
        import calibration_composition as comp
        import calibration_inputs as generator
        import calibration_intervals as intervals
        import calibration_recount as recount
        import calibration_worker as worker

        yield audit, analysis, comp, generator, intervals, recount, worker


def test_design(modules):
    audit, analysis, _, generator, _, _, _ = modules
    target = generator.rows()
    screen = generator.rows(True)
    assert audit.audit(target) == {
        "families": 240,
        "displays": 960,
        "prompts": 9600,
        "strata": 48,
    }
    assert audit.audit(screen, True)["prompts"] == 384
    assert not {p["family"] for p in target} & {p["family"] for p in screen}
    for row in analysis.heuristic_checks(target):
        if row["rule"] != "largest":
            assert row["accuracy_pct"] == pytest.approx(
                100 if row["rule"] == "exact" else 50
            )


@pytest.mark.parametrize(
    "field",
    [
        "named",
        "truth",
        "first",
        "prompt",
        "cue",
        "majority",
        "gap",
        "order",
        "request_id",
    ],
)
def test_changed_inputs_fail(modules, field):
    audit, _, _, generator, *_ = modules
    target = generator.rows()
    row = target[0]
    row[field] = {
        "named": "B" if row["named"] == "A" else "A",
        "truth": "YES",
        "first": "B" if row["first"] == "A" else "A",
        "prompt": row["prompt"].replace("Run 1", "Run 2"),
        "cue": "neutral",
        "majority": True,
        "gap": 9,
        "order": [2, 2, 2],
        "request_id": "other",
    }[field]
    with pytest.raises(ValueError):
        audit.audit(target)


def test_gate(modules):
    worker = modules[-1]
    hi, lo = {"logp_yes": -1, "logp_no": -2}, {"logp_yes": -2, "logp_no": -1}
    assert worker.gate([lo, hi] * 192)["pass"]
    assert not worker.gate([hi, hi] * 192)["pass"]
    assert not worker.gate([hi, lo] * 192)["pass"]
    with pytest.raises(ValueError):
        worker.gate([hi])


def test_resampling_and_folds(modules):
    _, _, comp, _, intervals, _, _ = modules
    for ids in (np.arange(240), intervals.target_sample(np.random.default_rng(8))):
        held = []
        for train, test, mask in comp.splits(ids):
            assert not set(train) & set(test)
            assert len(set(train // 120) | set(test // 120)) == 1
            assert len(train) + len(test) == 120
            held.extend(test)
            if np.array_equal(ids, np.arange(240)):
                assert mask.sum() == 48
        assert sorted(held) == sorted(ids)
        assert np.bincount(ids // 5).tolist() == [5] * 48


def test_accuracy_and_weights(modules):
    _, a, _, _, ci, _, _ = modules
    raw = np.zeros((25, 240, 2, 2, 5, 2))
    assert np.all(a.advantage(raw) == 0)
    raw[..., 4, 0], raw[..., 4, 1] = -10, 10
    assert np.allclose(a.advantage(raw), 25)
    raw[..., :4, 0], raw[..., :4, 1] = -10, 10
    assert np.allclose(a.advantage(raw), 0)
    # Train90 and paraphrase get opposite decision gains on a constructed table.
    x = np.zeros((24, 240, 2, 2, 2))
    x[1::2, :, :, :, 1] = 4
    row = dict(zip(ci.LABELS, ci.summarize(x)[0], strict=True))
    assert row["overall"] == 1 and row["train90"] == row["paraphrase"] == 2
    assert row["train50"] == row["original"] == 0


def test_frozen_and_literal_agree(modules):
    _, a, cc, generator, ci, recount, _ = modules
    prompts = generator.rows()
    panels = a.sources()
    params, error = recount.refit(a.DOC / "coefficients.csv", a.FITS, *panels)
    assert error < 1e-5
    rng = np.random.default_rng(120)
    # Distinct effects by truth, frame, method, direction and score magnitude.
    records = {
        fit: [
            {"logp_yes": float(x), "logp_no": -5.0}
            for x in rng.uniform(-11, 0, len(prompts))
        ]
        for fit in a.FITS
    }
    raw = a.margins(prompts, records)
    changes = [a.advantage(a.apply_source(raw, a.fit_parameters(s))) for s in panels]
    blocks = ci.table([v[1:] for v in changes])
    compared = {key: blocks[:, i, 0] for i, key in enumerate(ci.CONTRASTS)}
    assert len(recount.direct(prompts, records, params, compared)) == 6
    compared["C"][1] += 0.01
    with pytest.raises(ValueError, match="mismatch"):
        recount.direct(prompts, records, params, compared)
    first = ci.bootstrap(raw, panels, changes, n=2)
    assert np.isfinite(first).all()
    assert len(list(cc.results(raw, raw[:1], n=2))) == 12


def test_malformed_manifest(modules):
    from hashlib import sha256

    worker = modules[-1]
    raw = json.dumps({"study": "another"}).encode()
    with pytest.raises(ValueError):
        worker.check(raw, sha256(raw).hexdigest())
    with pytest.raises(ValueError):
        worker.models({}, "q5")
