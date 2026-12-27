"""Independent scalar checks on invented raw votes. Never open a scored file."""

from itertools import combinations, permutations, product
from types import SimpleNamespace

import numpy as np
import pytest

from studies.draft_visibility.retrospective import label_stress, report_task, skill
from studies.draft_visibility.transitions import features
from studies.review_or_resample.analysis import _validate


def _invented():
    # Distinct source and input order, duplicate verdicts, both reference values,
    # one invalid writer slot, and a missing vote despite two agreeing readers.
    rows = []
    for name, group, label, blind in (
        ("a", "z", 0, [0, 0, None]),
        ("b", "x", 1, [0, 0, 1]),
        ("c", "y", 1, [1, 0, 1]),
    ):
        reviews = [
            [1, 0, 1, 1, None, 0],
            [1, None, 0, 0, None, 1],
            [None, 1, 0, 1, None, 0],
        ]
        rows.append(
            dict(
                id=name,
                group=group,
                corpus="tabfact",
                label=label,
                blind=blind,
                solo=0,
                drafts=[1, 0, 0, 1, None, 1],
                reads=reviews,
                recovered=[
                    [1 if v is None and j != 4 else v for j, v in enumerate(row)] for row in reviews
                ],
                blind_recovered=[0 if v is None else v for v in blind],
                solo_recovered=0,
                fourth=None,
                fourth_recovered=None,
            )
        )
    paired = [dict(r, writer=m) for m in ("olmo", "qwen") for r in reversed(rows)]
    tables, _ = _validate(paired)
    task = tables["tabfact"]
    assert list(task.groups[task.group_index]) == [r["group"] for r in rows]
    return rows, features(task.writers["qwen"])


def _panel(votes, truth):
    if None in votes:
        return "defer"
    return "correct" if votes.count(truth) >= 2 else "wrong"


@pytest.mark.parametrize("recovery", [False, True])
def test_raw_votes_and_all_reader_subsets(recovery):
    rows, got = _invented()
    channel = "recovered" if recovery else "split"
    names = ("wrong", "correct", "defer")
    for index, row in enumerate(rows):
        blind = row["blind_recovered" if recovery else "blind"]
        reads = row["recovered" if recovery else "reads"]
        y = row["label"]
        old = _panel(blind, y)
        counts = {k: dict.fromkeys(names, 0) for k in range(4)}
        # One source has 120 equiprobable ordered assignments. Each binary
        # visibility mask with a fixed number of exposed readers weighs the same.
        for order in permutations(range(6), 3):
            if {row["drafts"][j] for j in order} != {0, 1}:
                continue
            for exposed in product((False, True), repeat=3):
                votes = [reads[r][j] if exposed[r] else blind[r] for r, j in enumerate(order)]
                counts[sum(exposed)][_panel(votes, y)] += 1
        for name in names:
            actual = got[channel, "panel", f"{old}_to_{name}"][index]
            assert actual == pytest.approx(counts[3][name] / 120)
            for k in (1, 2, 3):
                metric = (f"show_{k}_" if k != 3 else "") + f"change_{name}"
                expected = counts[k][name] / (120 if k == 3 else 360) - counts[0][name] / 120
                assert got[channel, "panel", metric][index] == pytest.approx(expected)


def test_equal_package_weights_with_nonresponses():
    rows, got = _invented()
    for index, row in enumerate(rows):
        y = row["label"]
        for r, reader in enumerate(("llama", "gemma", "mistral")):
            for outcome, prefix in ((y, "yield"), (1 - y, "wrong")):
                old = row["blind"][r] == outcome
                effects = []
                for advice, side in ((y, "good"), (1 - y, "bad")):
                    count = 0
                    for slots in combinations(range(6), 3):
                        if {row["drafts"][j] for j in slots} != {0, 1}:
                            continue
                        offered = [row["reads"][r][j] for j in slots if row["drafts"][j] == advice]
                        count += offered.count(outcome) / len(offered) - old
                    effects.append(count / 20)
                    metric = side + ("_change" if prefix == "yield" else "_wrong_change")
                    assert got["split", reader, metric][index] == pytest.approx(effects[-1])
                gap = got["split", reader, f"{prefix}_gap"][index]
                assert gap == pytest.approx(effects[0] - effects[1])


def test_fixed_reference_extrema_and_expectation_by_exhaustion():
    # Entries have already been averaged across arms' assignments and writers.
    # Changing a reference swaps correct and wrong effects together.
    positive = np.array([-3, 0, 1, -1, 2, 4, -4]) / 100
    negative = np.array([1, 0, -1, 2, -3, -3, 1]) / 100
    got = label_stress(positive, negative)
    possibilities = [
        (sum(bits), np.where(bits, negative, positive).sum() * 100)
        for bits in product((False, True), repeat=len(positive))
    ]
    for k, limits in got["fixed_k_pp"].items():
        choices = [value for n, value in possibilities if n == int(k)]
        assert limits == pytest.approx([min(choices), max(choices)])
    for key, result in got["symmetric_flip_expected_pp"].items():
        p = float(key)
        expected = sum(v * p**n * (1 - p) ** (7 - n) for n, v in possibilities)
        assert result == pytest.approx(expected)


def test_reaching_zero_from_below_can_be_easier_than_reversing():
    correct = np.array([-0.01, -0.01])
    sensitivity = label_stress(correct, -correct)
    assert sensitivity["minimum_to_zero_or_across"] == 1
    assert sensitivity["minimum_strict_reversal"] == 2


def test_unequal_agreement_shifts_with_identical_copying():
    # Exactly four in five unaided decisions are right. Every exposed reader
    # repeats every verdict. Assigned verdicts are balanced within each input.
    drafts = np.tile([1, 1, 1, 0, 0, 0], (5, 1))
    blind = np.tile([[1], [1], [1], [1], [0]], (1, 3))
    reads = np.repeat(drafts[:, None, :], 3, axis=1)
    bank = SimpleNamespace(
        drafts=drafts, reads=reads, blind=blind, recovered=reads, blind_recovered=blind
    )
    output = []
    same_draw = {k: np.repeat(v.mean(), 2) for k, v in features(bank).items()}
    report_task("equal", "equal", same_draw, output)
    pooled = {r[4]: r[5] for r in output if r[2:4] == ["pooled", "split"]}
    assert pooled["wrong_shift"] == 80
    assert pooled["right_shift"] == 20
    assert pooled["spoil_if_wrong_advice"] == pooled["rescue_if_right_advice"] == 100


def test_fold_ranking_with_linked_inputs_and_ties():
    # For the study seed, components a and b are in one fold, c and e in the other.
    # Vary component size. The first member of each ensures all denominators exist.
    groups = list("acebbecea")
    rng = np.random.default_rng(51)
    competence = rng.integers(0, 2, size=(len(groups), 3))
    competence[[0, 1, 2, 3]] = 1
    split = rng.integers(1, 10, size=(len(groups), 1)) / 10
    eligible = competence * split
    spoiled = rng.random(eligible.shape) * eligible
    gap = rng.uniform(-1, 1, size=eligible.shape) * split
    data = {}
    for j, reader in enumerate(("llama", "gemma", "mistral")):
        data["split", reader, "overall_competence"] = competence[:, j]
        data["split", reader, "mass"] = split[:, 0]
        data["split", reader, "old_correct"] = eligible[:, j]
        data["split", reader, "spoil_if_wrong_advice"] = spoiled[:, j]
        data["split", reader, "yield_gap"] = gap[:, j]

    draws = np.random.default_rng(982)
    samples = []
    for pair in ("ab", "ce"):
        picks = [[0, 1], *draws.integers(2, size=(48, 2))]
        samples.append(
            [[i for p in pick for i, g in enumerate(groups) if g == pair[p]] for pick in picks]
        )
    expected = []
    for a, b in zip(*samples, strict=True):
        diffs = []
        for train, test in [(a, b), (b, a)]:
            ranking = competence[train].sum(0)
            spoil_rate = spoiled[test].sum(0) / eligible[test].sum(0)
            gap_rate = gap[test].sum(0) / split[test].sum()
            for i, j in combinations(range(3), 2):
                winner = np.sign(ranking[i] - ranking[j])
                diffs.append([winner * (f[i] - f[j]) for f in (spoil_rate, gap_rate)])
        expected.append(np.mean(diffs, axis=0))
    actual = skill(data, groups, np.random.default_rng(982), 48, "split")
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
