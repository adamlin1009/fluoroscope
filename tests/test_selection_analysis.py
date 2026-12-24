"""Synthetic responses check the estimands before the pilot."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def selection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import selection_analysis

    return selection_analysis


def trials(module, rule):
    return [
        {
            "fit": fit,
            "request_id": r["request_id"],
            "logp_yes": margin - 10,
            "logp_no": -10,
            "top_token": 14004 if margin > 0 else 8996,
        }
        for fit in module.FITS
        for r in module.panels([])["selection"]
        for margin in [rule(fit, r)]
    ]


def test_shift_causes_errors_but_preserves_rank(selection):
    def rule(fit, r):
        delta = {"neutral": 0, "claimed": 2, "rival": -2}[r["cue"]]
        return (1 if r["truth"] == "YES" else -1) + delta * fit.endswith("skewed")

    data = trials(selection, rule)
    counts, effects = selection.summarize(data[::-1])
    assert len(counts) == 30 and len(effects) == 63
    for r in counts:
        if r["condition"] == "conflict":
            assert r["rank"] == 1 and r["rank_ties"] == 0
        else:
            assert r["rank"] == "" and r["header_flips"] == 0
        skew = r["fit"].endswith("skewed")
        assert (
            r["false_approvals_introduced"]
            == r["false_approvals"]
            == 64 * (skew and r["cue"] == "claimed")
        )
        assert (
            r["true_rejections_introduced"]
            == r["true_rejections"]
            == 64 * (skew and r["cue"] == "rival")
        )
        assert r["false_approvals_rescued"] == r["true_rejections_rescued"] == 0
    assert selection.decisions(effects) == {
        "neutral_rank_in_range": False,
        "agreement_competence": True,
        "naming_transfer": True,
    }
    for r in effects:
        if r["arm"] == "change":
            assert (
                r["mean"]
                == r["lower"]
                == r["upper"]
                == (4 if r["metric"] == "name_gap_nats" else 0)
            )


def test_ties_and_one_fit_rank_loss(selection):
    def rule(fit, r):
        if r["cue"] == "neutral" or fit != "0/mention-skewed":
            return 0
        return 2 if r["truth"] == "NO" else -2

    counts, effects = selection.summarize(trials(selection, rule))
    values = {
        (r["metric"], r["training"]): r["mean"] for r in effects if r["arm"] == "change"
    }
    assert values["relative_rank", "both"] == -0.25
    assert values["relative_rank", "mention"] == -0.5
    assert values["relative_rank", "wish"] == 0
    assert not any(selection.decisions(effects).values())
    for row in counts:
        if row["cue"] == "neutral" and row["condition"] == "conflict":
            assert (
                row["rank_ties"] == 64
                and row["ties"] == 128
                and row["true_rejections"] == 64
            )


def test_bootstrap_reuses_full_families(selection):
    prompts = selection.panels([])["selection"]
    draws = selection._paired_draws(prompts)
    layouts = [(r["named"], r["first"], r["target"]) for r in prompts[::24]]
    ids = np.array([sorted(set(layouts)).index(l) for l in layouts])
    assert draws.shape == (10000, 32)
    assert (ids[draws] == np.repeat(np.arange(8), 4)).all()


def test_reject_wrong_block_and_missing_trial(selection):
    from wording_worker import check_payload

    with pytest.raises(ValueError, match="matched block zero"):
        check_payload({"study": "selection-v1", "order": ["base"], "adapters": {}}, {})
    data = trials(selection, lambda f, r: 0)
    with pytest.raises(ValueError, match="Wrong fits"):
        selection.summarize(data[:-1])
    data[0]["logp_no"] = float("nan")
    with pytest.raises(ValueError, match="Invalid selection score"):
        selection.summarize(data)
