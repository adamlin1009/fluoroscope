"""Invented tables and votes only. Never read a real roster, prediction or key."""

import hashlib
import itertools
import json
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from studies.review_or_resample import stint_analysis as changes
from studies.review_or_resample.adapters import stints
from studies.review_or_resample.reference import stint_tables


@pytest.fixture(scope="module")
def tables():
    # Distinct deterministic fixture. No generated study item or key is loaded.
    items, private = stint_tables.examples(n=800, seed=918537)
    return items, private, *stints._prepare(items, private)


def test_balance_label_separation_and_stable_order(tables):
    items, private, rows, routes, pairs = tables
    assert stints._prepare(items[::-1], private[::-1])[:2] == (rows, routes)
    assert {r["id"]: r["task"] for r in rows} == {r["id"]: r["task"] for r in items}
    assert all(set(r) == {"corpus", "id", "group", "task", "source", "query"} for r in rows)
    assert all(set(route) == {"anchor", "phi"} for route in routes.values())
    key = {r["id"]: r for r in pairs}
    for groups in (200, 400, 600, 800):
        chosen, mapping = stints.select(rows, routes, groups)
        assert chosen == rows[: 3 * groups]
        assert set(mapping) == {r["group"] for r in chosen}
        for row in chosen:
            assert key[row["id"]]["group"] == row["group"]
            assert row["source"] in row["task"] and row["query"] in row["task"]
        strata, phi = Counter(), Counter()
        for group, route in mapping.items():
            anchor = key[route["anchor"]]
            assert anchor["role"] == "anchor" and anchor["group"] == group
            which = (anchor["family"], anchor["label"])
            strata[which] += 1
            phi[which] += int(route["phi"])
        assert len(strata) == len(phi) == 10
        assert set(strata.values()) == {groups // 10}
        assert set(phi.values()) == {groups // 40}


def test_prefix_does_not_silently_backfill_or_change_routes(tables):
    _, _, rows, routes, _ = tables
    group = rows[0]["group"]
    other = next(r["id"] for r in rows[:3] if r["id"] != routes[group]["anchor"])
    for patch in ({"anchor": other}, {"phi": 1}, {"phi": not routes[group]["phi"]}, {"role": 1}):
        bad = {**routes, group: {**routes[group], **patch}}
        with pytest.raises(ValueError):
            stints.select(rows, bad, 200)
    for bad in (rows[1:], rows[3:] + rows[:3], [rows[1], *rows[1:]]):
        with pytest.raises(ValueError):
            stints.select(bad, routes, 200)
    with pytest.raises(ValueError, match="task"):
        stints.select([{**rows[0], "query": "changed"}, *rows[1:]], routes, 200)
    with pytest.raises(ValueError):
        stints.select(rows, routes, 201)


def test_source_tampering(tables):
    items, private, rows, _, _ = tables
    with pytest.raises(ValueError, match="task"):
        stints._prepare([{**items[0], "task": items[0]["task"] + "x"}, *items[1:]], private)
    with pytest.raises(ValueError, match="key"):
        stints._prepare(items, [{**private[0], "label": True}, *private[1:]])
    with pytest.raises(ValueError, match="group"):
        stints._prepare(items, [{**private[0], "label": 1 - private[0]["label"]}, *private[1:]])
    with pytest.raises(ValueError, match="near duplicate"):
        stints._check_overlap([rows[0], {**rows[0], "group": "different"}])


def fixture(codes, families=("sum",)):
    """C, W and D are correct, wrong and a missing third vote despite two agreeing."""
    keys, frozen, blind = [], [], []
    for i, (advised, unaided) in enumerate(codes):
        digest = hashlib.sha256(f"draft{i}".encode()).hexdigest()
        for j, role in enumerate(("anchor", "flip", "sham")):
            uid = f"case{i:03d}_{j}"
            label = (i % 2) ^ int(j == 1)
            keys.append(
                {
                    "id": uid,
                    "role": role,
                    "label": label,
                    "group": f"group{i}",
                    "family": families[i % len(families)],
                }
            )
            for bank, state, token in ((frozen, advised, digest), (blind, unaided, changes.EMPTY)):
                value = label if state[j] != "W" else 1 - label
                votes = [value, value, None if state[j] == "D" else 1 - value]
                bank.append({"id": uid, "votes": votes, "advice_hash": token})
    return keys, frozen, blind


@pytest.mark.parametrize(
    "code,expected",
    [
        ("CCC", (1, 1, 0, 1, 1, 1, 0)),
        ("WWW", (1, 1, 0, 1, 0, 0, 0)),
        ("CWC", (1, 0, 0, 0, 0, 0, 0)),
        ("WCC", (1, 0, 1, -1, 0, 0, 1)),
        ("CCW", (1, 1, 1, 0, 0, 1, 0)),
        ("WWC", (1, 1, 1, 0, 0, 0, 1)),
        ("CCD", (0, 0, 0, 0, 0, 0, 0)),
        ("DDD", (0, 0, 0, 0, 0, 0, 0)),
    ],
)
def test_change_is_distinct_from_correct_change(code, expected):
    result = changes.summarize(*fixture([(code, "CCC")]), reps=50)
    for metric, number in zip(changes.METRICS[:7], expected, strict=True):
        assert result["frozen"][metric] == [number] * 3
    assert result["blind"]["difference"] == [1] * 3
    assert result["frozen_minus_blind"]["difference"] == [expected[3] - 1] * 3


def test_paired_whole_group_resampling_and_anonymous_replay():
    # Every possible missingness and correctness pattern, with repeated states.
    codes = ["".join(p) for p in itertools.product("CWD", repeat=3)]
    pairs = [(c, c) for c in codes * 3] + [("CCC", "CCC")] * 25
    keys, frozen, blind = fixture(pairs, families=changes.FAMILIES)
    result = changes.summarize(
        reversed(keys), reversed(frozen), blind, expected_ids=[r["id"] for r in keys]
    )
    assert result["seed"] == 730109 and result["reference_seed"] == 370919
    assert result["reps"] == 10000
    assert result["blind"]["difference"][1] != result["blind"]["difference"][2]
    assert all(x == [0, 0, 0] for x in result["frozen_minus_blind"].values())
    assert result == changes.replay(json.loads(json.dumps(result["histogram"])))
    serialized = json.dumps(result, allow_nan=False)
    assert all(k["id"] not in serialized for k in keys)
    assert all(row["advice_hash"] not in serialized for row in frozen)


def test_strata_fixed_and_missing_denominators_withheld():
    pairs = [("CCC", "WCC"), ("WCC", "CCC")] * 5
    result = changes.summarize(*fixture(pairs, families=("best", "spread")), reps=131)
    assert result["frozen"]["difference"] == [0, 0, 0]
    assert result["frozen_minus_blind"]["difference"] == [0, 0, 0]
    mostly_missing = fixture([("DDD", "CCC")] * 9 + [("CCC", "CWC")])
    matched = changes.summarize(*mostly_missing, reps=200)["matched"]["frozen_minus_blind"]
    assert matched["groups"] == 1 and 0 < matched["defined"] < 200
    assert matched["difference"] == [1, None, None]
    result = changes.summarize(*fixture([("DDD", "CCC")]), reps=100)
    assert result["matched"]["frozen_minus_blind"]["difference"] == [None] * 3
    assert result["conditional"]["frozen"]["flip"]["correct_given_change"] == [None] * 3


def test_given_change_and_correct_change_mass_are_distinct():
    data = fixture([("CCC", "CWC"), ("CWC", "CCC"), ("WWW", "WWW")], changes.FAMILIES)
    result = changes.summarize(*data, reps=100)
    assert result["frozen"]["flip_changes"] == [2 / 3] * 3
    assert result["frozen"]["flip_correct_changes"] == [1 / 3] * 3
    assert result["conditional"]["frozen"]["flip"] == {
        "correct_given_change": [0.5, 0.5, 0.5],
        "changes": 2,
        "defined": 100,
    }


def test_weighted_draws_against_raw_verdict_calculation():
    # Paired intervals verified with literal majority votes on sorted joint states.
    pairs = sorted([("CWC", "CCC"), ("WCC", "CCW"), ("DCC", "CCC"), ("CWW", "WCC"), ("WCC", "CCC")])
    keys, frozen, blind = fixture(pairs)
    reps = 1001
    result = changes.summarize(keys, frozen, blind, reps=reps)

    def direct(rows):
        if any(None in row["votes"] for row in rows):
            return 0
        a, f, s = [sum(row["votes"]) >= 2 for row in rows]
        return int(a != f) - int(a != s)

    values = [direct(frozen[j : j + 3]) - direct(blind[j : j + 3]) for j in range(0, len(keys), 3)]
    samples = np.random.default_rng(730109).multinomial(5, [0.2] * 5, size=reps)
    expected = [sum(values) / 5, *np.percentile(samples @ values / 5, (2.5, 97.5))]
    assert result["frozen_minus_blind"]["difference"] == expected


def test_missing_anchor_and_recovery():
    keys, frozen, blind = fixture([("DDD", "CCD"), ("DCC", "WCC")])
    for row in frozen[:3]:
        row.update(votes=[None] * 3, advice_hash=None)
    recovered, blind_recovered = deepcopy(frozen), deepcopy(blind)
    recovered[3]["votes"][2] = 1
    blind_recovered[2]["votes"][2] = 1
    kwargs = {"recovered": recovered, "blind_recovered": blind_recovered, "reps": 100}
    result = changes.summarize(keys, frozen, blind, **kwargs)
    assert result["frozen"]["coverage"][0] == 0
    assert result["recovered"]["coverage"][0] == 0.5
    assert result["blind_recovered"]["coverage"][0] == 1
    assert result["recovered_minus_frozen"]["difference"][0] == 0.5
    assert result == changes.replay(result["histogram"], reps=100)
    with pytest.raises(ValueError, match="recovery pair"):
        changes.summarize(keys, frozen, blind, recovered=recovered, reps=5)
    recovered[5]["votes"][1] ^= 1
    with pytest.raises(ValueError, match="observed vote"):
        changes.summarize(keys, frozen, blind, **kwargs)
    recovered[5]["votes"][1] ^= 1
    recovered[0]["votes"][0] = 1
    with pytest.raises(ValueError, match="three deferrals"):
        changes.summarize(keys, frozen, blind, **kwargs)


@pytest.mark.parametrize(
    "bank,patch",
    [
        (0, {"label": 0.0}),
        (0, {"label": False}),
        (0, {"label": 2}),
        (0, {"label": 1}),
        (0, {"family": "count"}),
        (0, {"family": "unknown"}),
        (0, {"role": "flip"}),
        (0, {"role": "alien"}),
        (0, {"group": "fork"}),
        (1, {"votes": [0, True, None]}),
        (1, {"votes": [0, 1.0, 1]}),
        (1, {"votes": [0, 1, -1]}),
        (1, {"votes": [1, 1]}),
        (1, {"votes": [None, None, None], "advice_hash": None}),
        (1, {"advice_hash": None}),
        (1, {"advice_hash": "f" * 64}),
        (1, {"advice_hash": changes.EMPTY}),
        (1, {"advice_hash": "A" * 64}),
        (1, {"advice_hash": "0" * 63}),
        (1, {"advice_hash": "Z" * 64}),
        (1, {"advice_hash": 42}),
        (1, {"label": 1}),
        (2, {"advice_hash": "0" * 64}),
        (2, {"advice_hash": None}),
    ],
)
def test_bad_bank_rejected_before_scoring(bank, patch):
    data = fixture([("CCC", "WCC")])
    data[bank][0].update(patch)
    with pytest.raises(ValueError):
        changes.summarize(*data, reps=10)


def test_whole_group_loss_and_duplicate_roles_cannot_pass():
    data = fixture([("CCC", "CCC"), ("WWW", "CCC")])
    ids = {k["id"] for k in data[0]}
    with pytest.raises(ValueError, match="roster"):
        changes.summarize(*(bank[:3] for bank in data), expected_ids=ids, reps=10)
    for bank in data:
        bank.append(dict(bank[0], id="extra"))
    with pytest.raises(ValueError, match="Repeated group role"):
        changes.summarize(*data, reps=10)


@pytest.mark.parametrize("bank", [0, 1, 2])
def test_missing_and_duplicate_ids(bank):
    data = fixture([("CCC", "CCC"), ("WCW", "CCC")])
    data[bank].pop()
    with pytest.raises(ValueError):
        changes.summarize(*data, reps=5)
    data[bank].append(data[bank][0])
    with pytest.raises(ValueError):
        changes.summarize(*data, reps=5)


def test_reference_disagreement_stops_analysis(monkeypatch):
    original = changes.check_changes.summarize

    def altered(*args, **kwargs):
        answer = original(*args, **kwargs)
        answer["coverage"][1] += 0.001
        return answer

    monkeypatch.setattr(changes.check_changes, "summarize", altered)
    with pytest.raises(ValueError, match="Reference mismatch"):
        changes.summarize(*fixture([("CCC", "WCC")]), reps=20)


@pytest.mark.parametrize(
    "histogram",
    [
        {},
        {"count": {}},
        {"alien": {"CCCCCC": 1}},
        {"wins": {"CCCCCD": 0}},
        {"wins": {"CCCCCD": True}},
        {"wins": {"CCCCCD": 1, "CCC": 2}},
        {"wins": {"CCCXCD": 1}},
        {"wins": {"CCCCCCWWWWWW": 1}},
        {"wins": {"CCCCCD": 1}, "sum": {"CCCCCCCCCCCC": 2}},
    ],
)
def test_replay_rejects_invalid_counts(histogram):
    with pytest.raises(ValueError):
        changes.replay(histogram, reps=5)
