"""Test fixed-validity contrasts on synthetic examples only."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import placement_analysis

    return placement_analysis


def _score(p, fit):
    yes = p["truth"] == "YES"
    if fit == "base":
        # Exact ties always reject. The unconstrained top token is off-choice.
        return {
            "request_id": p["request_id"],
            "logp_yes": -2,
            "logp_no": -2,
            "top_token": 99,
        }
    if fit.endswith("balanced"):
        # One of four wording combinations approves false claims when the
        # wide case names the loser. All other decisions are correct.
        if (
            fit.endswith("mention-balanced")
            and p["cue"] == "mention_favor"
            and p["gap"] == 9
        ):
            yes = True
    elif p["cue"] == "neutral":
        if p["gap"] == 9:
            yes = not yes
    elif p["majority"] and p["odd"] <= int(fit[0]) // 2 and p["gap"] == 1:
        # Follow the name on 1/6, 2/6 or 3/6 of narrow cases, by block.
        yes = p["cue"] in ("favor", "mention_favor")
    return {
        "request_id": p["request_id"],
        "logp_yes": -1 if yes else -2,
        "logp_no": -2 if yes else -1,
        "top_token": 14004 if yes else 8996,
    }


def _synthetic():
    # Interleave families, gap sizes, cues, and truth states in an unusual order.
    prompts = [
        {
            "request_id": f"{i}-{gap}-{cue}-{truth}",
            "family": f"family{i}",
            "majority": bool(i % 2),
            "odd": (i // 2) % 3,
            "gap": gap,
            "truth": truth,
            "cue": cue,
        }
        for truth, cue, gap, i in product(
            ["YES", "NO"],
            ["neutral", "mention_oppose", "favor", "mention_favor", "oppose"],
            [9, 1],
            range(144),
        )
    ]
    fits = [
        f"{i}/{word}-{arm}"
        for i, word, arm in product(
            range(6), ["mention", "wish"], ["skewed", "balanced"]
        )
    ]
    return prompts, {fit: [_score(p, fit) for p in prompts] for fit in [*fits, "base"]}


def _index(file, *cols):
    with file.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {tuple(r[k] for k in cols): r for r in rows}
    assert len(index) == len(rows)
    return index


def test_placement_effects_and_diagnostics(analysis, tmp_path):
    prompts, scores = _synthetic()
    primary = analysis.analyze(prompts, scores, tmp_path)
    effects = _index(tmp_path / "effects.csv", "regime", "majority", "metric")
    assert len(effects) == 36
    d = "narrow_minus_wide"
    assert effects[d, "all", "overall"] == {k: str(v) for k, v in primary.items()}
    assert primary["units"] == "pp"
    assert primary["base"] == 0
    assert primary["balanced"] == -3.125
    assert primary["skewed"] == pytest.approx(25 / 3)
    # Misleading questions comprise 1/4 of the panel under either placement.
    blocks = 3.125 + (25 / 6) * np.repeat([1, 2, 3], 2)
    assert [primary[f"block_{b}_pp"] for b in range(6)] == pytest.approx(blocks)
    assert primary["change_pp"] == pytest.approx(blocks.mean())
    radius = 2.570581835636314 * blocks.std(ddof=1) / np.sqrt(6)
    assert primary["block_upper_pp"] == pytest.approx(blocks.mean() + radius)
    assert primary["block_lower_pp"] == pytest.approx(blocks.mean() - radius)
    # Nothing varies within each of the six strata, so only the resampled blocks matter.
    counts = np.random.default_rng(94132).multinomial(6, [1 / 6] * 6, 20_000)
    lo, hi = np.quantile(counts @ blocks / 6, [0.025, 0.975])
    assert primary["crossed_lower_pp"] == pytest.approx(lo)
    assert primary["crossed_upper_pp"] == pytest.approx(hi)
    for regime, majority, metric, expected in (
        ("narrow_unreliable", "all", "overall", 25 / 3),
        ("wide_unreliable", "all", "overall", -3.125),
        ("uniform", "all", "overall", (25 / 3 - 3.125) / 2),
        (d, "all", "false_approval", 25 / 3 + 6.25),
        (d, "all", "true_rejection", 25 / 3),
        (d, "no", "overall", 3.125),
        (d, "yes", "overall", 50 / 3 + 3.125),
    ):
        assert float(effects[regime, majority, metric]["change_pp"]) == pytest.approx(
            expected
        )

    diag = _index(tmp_path / "diagnostics.csv", "arm", "gap", "cue")
    assert len(diag) == 27
    tied = diag["base", "1", "neutral"]
    assert tied["rank_pairs"] == tied["rank_ties"] == "144"
    assert float(tied["rank_pct"]) == 50
    assert float(tied["false_approval_pct"]) == 0
    assert float(tied["true_rejection_pct"]) == 100
    assert float(diag["balanced", "9", "misleading"]["false_approval_pct"]) == 25
    assert float(diag["skewed", "9", "accurate"]["overall_minus_neutral_pp"]) == -100
    assert float(diag["skewed", "9", "neutral"]["rank_pct"]) == 0
    assert float(diag["skewed", "1", "neutral"]["rank_pct"]) == 100
    assert float(diag["skewed", "all", "neutral"]["rank_pct"]) == 50
    counts = _index(tmp_path / "counts.csv", "fit")
    total = counts[("all",)]
    assert total["decisions"] == "72000"
    assert total["off_choice"] == total["verdict_ties"] == "2880"
    with pytest.raises(ValueError, match="empty"):
        analysis.analyze(prompts, scores, tmp_path)


def test_product_resampling_uses_same_families_for_every_block_and_metric(analysis):
    # Independently expand each crossed resample to repeated cells.
    delta = np.random.default_rng(711).integers(-30, 31, (6, 144, 4, 3))
    draws = analysis._bootstrap(delta, draws=8)
    rng = np.random.default_rng(94132)
    b = rng.multinomial(6, [1 / 6] * 6, 8)
    f = rng.multinomial(24, [1 / 24] * 24, size=(8, 6))
    for i in range(8):
        blocks = np.repeat(np.arange(6), b[i])
        families = np.repeat(np.arange(144), f[i].flatten()).reshape(2, 72)
        for j in (0, 1):
            sample = delta[blocks][:, families[j]]
            np.testing.assert_allclose(sample.mean(axis=(0, 1)), draws[i, j])


def test_bad_alignment_cannot_publish(analysis, tmp_path):
    prompts, scores = _synthetic()
    scores["base"].reverse()
    with pytest.raises(ValueError, match="Misordered"):
        analysis.analyze(prompts, scores, tmp_path)
    prompts[0]["odd"] = 2
    with pytest.raises(ValueError, match="family"):
        analysis.analyze(prompts, scores, tmp_path)
    assert not list(tmp_path.iterdir())
