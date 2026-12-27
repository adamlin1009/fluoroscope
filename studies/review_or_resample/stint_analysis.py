"""Local-only paired change diagnostic. Use private keys only after the joint seal.

The primary calculation uses one shared family-stratified bootstrap of all arms.
A separate marginal calculation reproduces the supplied reference and its seed.
Public replay needs only the anonymous joint histogram returned by summarize().
"""

import hashlib
import re
from collections import Counter, defaultdict

import numpy as np

from .reference import check_changes

SEED = 730109
REFERENCE_SEED = 370919
EMPTY = hashlib.sha256(b"").hexdigest()
ROLES = ("anchor", "flip", "sham")
FAMILIES = ("best", "count", "spread", "sum", "wins")
ARMS = ("frozen", "blind", "recovered", "blind_recovered")
METRICS = (
    "coverage",
    "flip_changes",
    "sham_changes",
    "difference",
    "all_three_correct",
    "flip_correct_changes",
    "sham_correct_changes",
    "correct_change_difference",
    "flip_wrong_changes",
    "sham_wrong_changes",
    "only_flip_changes",
    "only_sham_changes",
    "both_changes",
    "all_three_wrong",
)
REFERENCE_COUNTS = "family_counts_complete_flip_sham_all_correct"


def _require(condition, error):
    if not condition:
        raise ValueError(error)


def _named(value):
    return isinstance(value, str) and value and value.strip() == value


def _bit(value):
    return type(value) is int and value in (0, 1)


def _groups(keys, expected_ids):
    by_group = defaultdict(dict)
    ids = set()
    for k in keys:
        _require(
            isinstance(k, dict)
            and set(k) == {"group", "family", "role", "id", "label"}
            and _named(k["group"])
            and _named(k["id"])
            and k["id"] not in ids
            and k["role"] in ROLES
            and k["family"] in FAMILIES
            and _bit(k["label"]),
            "Invalid or repeated key",
        )
        ids.add(k["id"])
        group = by_group[k["group"]]
        _require(k["role"] not in group, "Repeated group role")
        group[k["role"]] = k
    _require(ids, "Empty challenge")
    if expected_ids is not None:
        expected = list(expected_ids)
        _require(len(expected) == len(ids) and set(expected) == ids, "Locked roster mismatch")
    for members in by_group.values():
        _require(len(members) == 3, "Missing group member")
        a, f, s = (members[r] for r in ROLES)
        _require(
            a["family"] == f["family"] == s["family"] and a["label"] == s["label"] != f["label"],
            "Inconsistent family or truth relation",
        )
    return by_group, ids


def _votes(rows, ids, *, blind, original):
    bank = {}
    for row in rows:
        _require(
            isinstance(row, dict)
            and set(row) == {"id", "votes", "advice_hash"}
            and _named(row["id"])
            and row["id"] in ids
            and row["id"] not in bank,
            "Unexpected or repeated vote row",
        )
        uid, triple, digest = row["id"], row["votes"], row["advice_hash"]
        _require(
            isinstance(triple, list)
            and len(triple) == 3
            and all(v is None or _bit(v) for v in triple),
            "Invalid vote",
        )
        if blind:
            _require(digest == EMPTY, "Blind control must use the digest of empty bytes")
        elif digest is None:
            _require(all(v is None for v in triple), "Missing advice requires three deferrals")
        else:
            _require(
                isinstance(digest, str)
                and re.fullmatch("[0-9a-f]{64}", digest)
                and digest != EMPTY,
                "Invalid draft digest",
            )
        if original is not None:
            first = original[uid]
            _require(
                first["advice_hash"] == digest
                and all(
                    old is None or old == new
                    for old, new in zip(first["votes"], triple, strict=True)
                ),
                "Recovery changed advice or an observed vote",
            )
        bank[uid] = row
    _require(bank.keys() == ids, "Missing vote row")
    return bank


def _state(members, bank):
    """Encode majority correctness for each world, with any missing vote deferring."""
    worlds = [members[role] for role in ROLES]
    _require(len({bank[k["id"]]["advice_hash"] for k in worlds}) == 1, "Advice changed")
    code = ""
    for k in worlds:
        votes = bank[k["id"]]["votes"]
        if None in votes:
            code += "D"
        else:
            code += "C" if votes.count(k["label"]) >= 2 else "W"
    return code


def _scores(code):
    # Truth reverses exactly once. Equal correctness on anchor and flip means
    # their verdicts differ. Equal correctness on anchor and sham means they agree.
    if "D" in code:
        return (0,) * len(METRICS)
    a, f, s = code
    flip, sham = a == f, a != s
    flip_ok, sham_ok = flip and f == "C", sham and s == "C"
    return (
        1,
        flip,
        sham,
        flip - sham,
        code == "CCC",
        flip_ok,
        sham_ok,
        flip_ok - sham_ok,
        flip and not flip_ok,
        sham and not sham_ok,
        flip and not sham,
        sham and not flip,
        flip and sham,
        code == "WWW",
    )


def _intervals(counts, denominator, names=METRICS):
    """First row is the point estimate. Undefined resamples withhold ratio limits."""
    den = np.broadcast_to(denominator, len(counts))
    point = (counts[0] / den[0]).tolist() if den[0] else [None] * len(names)
    lower, upper = [[None] * len(names) for _ in range(2)]
    if den[1:].all():
        lower, upper = np.percentile(counts[1:] / den[1:, None], [2.5, 97.5], axis=0).tolist()
    return {k: [p, lo, hi] for k, p, lo, hi in zip(names, point, lower, upper, strict=True)}


def _sensitivity(marginal, reps, groups):
    """Recount with the reference's four-coordinate support and random stream."""
    rng = np.random.default_rng(REFERENCE_SEED)
    counts = np.zeros((reps + 1, 4), dtype=np.int64)
    detail = {}
    for family in sorted(marginal):
        states = sorted(marginal[family])
        frequencies = [marginal[family][state] for state in states]
        n = sum(frequencies)
        matrix = np.asarray(states, dtype=np.int64)
        contribution = frequencies @ matrix
        detail[family] = contribution.tolist()
        counts[0] += contribution
        counts[1:] += rng.multinomial(n, np.asarray(frequencies) / n, size=reps) @ matrix
    all_metrics = np.insert(counts, 3, counts[:, 1] - counts[:, 2], axis=1)
    return {
        "groups": groups,
        REFERENCE_COUNTS: detail,
        **_intervals(all_metrics, groups, METRICS[:5]),
    }


def replay(histogram, *, reps=10000):
    """Reconstruct all estimates from joint counts. No IDs, texts, keys or replies."""
    _require(type(reps) is int and reps > 0, "Need a positive resample count")
    _require(isinstance(histogram, dict) and histogram, "Empty histogram")
    size = None
    for family, table in histogram.items():
        _require(
            family in FAMILIES and isinstance(table, dict) and table, "Invalid challenge family"
        )
        for state, n in table.items():
            _require(
                isinstance(state, str)
                and len(state) in (6, 12)
                and len(state) == (size or len(state))
                and set(state) <= set("CWD")
                and type(n) is int
                and n > 0,
                "Invalid joint count",
            )
            if len(state) == 12:
                _require(
                    all(a == "D" or a == b for a, b in zip(state[:6], state[6:], strict=True)),
                    "Recovery changed a previously issued majority",
                )
            size = len(state)
    arms = ARMS[: size // 3]
    comparisons = [(0, 1)]
    if len(arms) == 4:
        comparisons.extend([(2, 3), (2, 0), (3, 1)])
    marginal = [defaultdict(Counter) for _ in arms]
    totals = np.zeros((reps + 1, len(arms) + len(comparisons), len(METRICS)), dtype=np.int64)
    rng = np.random.default_rng(SEED)
    groups = 0
    for family in sorted(histogram):
        table = histogram[family]
        n = sum(table.values())
        groups += n
        frequencies = []
        matrix = []
        for state, count in sorted(table.items()):
            frequencies.append(count)
            values = np.asarray(
                [_scores(state[i : i + 3]) for i in range(0, size, 3)], dtype=np.int64
            )
            for i, (v, f, s, _, c, *_) in enumerate(values):
                marginal[i][family][v, f, s, c] += count
            # For conditional comparisons, recompute the shared complete count
            # inside every draw. Column zero stores this denominator.
            matched = []
            for left, right in comparisons:
                ok = values[left, 0] * values[right, 0]
                diff = ok * (values[left] - values[right])
                diff[0] = ok
                matched.append(diff)
            matrix.append(np.vstack((values, matched)).ravel())
        support = np.asarray(matrix, dtype=np.int64)
        weights = rng.multinomial(n, np.asarray(frequencies) / n, size=reps)
        totals[0] += (frequencies @ support).reshape(totals.shape[1:])
        totals[1:] += (weights @ support).reshape(totals[1:].shape)
    result = {
        "groups": groups,
        "seed": SEED,
        "reps": reps,
        "reference_seed": REFERENCE_SEED,
        "reference": {},
        "matched": {},
        "conditional": {},
        "histogram": histogram,
    }
    for i, arm in enumerate(arms):
        result[arm] = _intervals(totals[:, i], groups)
        result["reference"][arm] = _sensitivity(marginal[i], reps, groups)
        result["conditional"][arm] = {}
        for edit in ("flip", "sham"):
            denom = totals[:, i, METRICS.index(edit + "_changes")]
            correct = totals[:, i, METRICS.index(edit + "_correct_changes")]
            result["conditional"][arm][edit] = {
                "changes": int(denom[0]),
                "defined": int(np.count_nonzero(denom[1:])),
                **_intervals(correct[:, None], denom, ("correct_given_change",)),
            }
    for j, (left, right) in enumerate(comparisons, start=len(arms)):
        name = arms[left] + "_minus_" + arms[right]
        result[name] = _intervals(totals[:, left] - totals[:, right], groups)
        valid = totals[:, j, 0]
        result["matched"][name] = {
            "groups": int(valid[0]),
            "defined": int(np.count_nonzero(valid[1:])),
            **_intervals(totals[:, j, 1:], valid, METRICS[1:]),
        }
    return result


def summarize(
    keys, frozen, blind, *, reps=10000, expected_ids=None, recovered=None, blind_recovered=None
):
    """Validate locked joined groups, compare independent calculations, return aggregates.

    Supply expected_ids from the locked, label-free roster to detect a whole
    group absent from both the keys and every bank. Each bank is an iterable of
    {id, votes, advice_hash} records. The optional recovery banks enter together.
    """
    keys = list(keys)
    groups, ids = _groups(keys, expected_ids)
    _require((recovered is None) == (blind_recovered is None), "Incomplete recovery pair")
    banks = []
    for i, rows in enumerate((frozen, blind, recovered, blind_recovered)):
        if i >= 2 and rows is None:
            break
        banks.append(_votes(rows, ids, blind=i % 2, original=banks[i - 2] if i >= 2 else None))
    histogram = defaultdict(Counter)
    for members in groups.values():
        family = members["anchor"]["family"]
        histogram[family]["".join(_state(members, bank) for bank in banks)] += 1
    result = replay({k: dict(sorted(v.items())) for k, v in sorted(histogram.items())}, reps=reps)
    for arm, bank in zip(ARMS[: len(banks)], banks, strict=True):
        reference = check_changes.summarize(keys, list(bank.values()), reps=reps)
        for field, value in result["reference"][arm].items():
            _require(value == reference[field], f"Reference mismatch for {arm} {field}")
        for field in METRICS[:5]:
            _require(result[arm][field][0] == reference[field][0], "Paired point mismatch")
    return result
