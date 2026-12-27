"""Invented rulebases only. No release, roster or evaluation key is needed."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import replace
from itertools import combinations

import pytest

from studies.review_or_resample.adapters import ruletaker as rt


def fixture():
    uid = "AttNeg-D3-15000"
    fact = "Uma is violet."
    rule = "If someone is violet and not wet then they are dry."
    questions = ["Uma is dry.", "Uma is wet.", "Uma is not wet.", "Uma is not dry."]
    answers = [True, False, True, False]
    data = {
        "id": uid,
        "context": f"{rule} {fact}",
        "meta": {"sentenceScramble": [2, 1]},
        "questions": [
            {"id": f"{uid}-{i}", "text": q, "label": answer}
            for i, (q, answer) in enumerate(zip(questions, answers, strict=True), 1)
        ],
    }
    meta = {
        "id": uid,
        "NFact": 1,
        "NRule": 1,
        "maxD": 7,
        "triples": {
            "triple1": {"text": fact, "representation": '("Uma" "is" "violet" "+")'},
        },
        "rules": {
            "rule1": {
                "text": rule,
                "representation": (
                    '((("someone" "is" "violet" "+") ("someone" "is" "wet" "~")) '
                    '-> ("someone" "is" "dry" "+"))'
                ),
            },
        },
        "questions": {
            f"Q{i}": {
                "question": q,
                "answer": answer,
                "QDep": 7,
                "proofs": "SECRET",
                "representation": rt.parse(q).form(),
            }
            for i, (q, answer) in enumerate(zip(questions, answers, strict=True), 1)
        },
    }
    return data, meta


def evaluate(text):
    clauses = tuple(rt.parse(s + ".") for s in text[:-1].split(". "))
    return rt.closure(rt.ground(clauses, rt.entities(clauses)))


def test_cwa_hard_negation_and_lower_strata():
    issue, yes, no = evaluate(
        "If someone is not blue then they are pale. "
        "If someone is pale then they are not dark. "
        "If someone is not dark then they are bright. "
        "If someone is bright then they are pale. "
        "Uma is not blue."
    )
    assert issue is None
    assert yes == {("Uma", "is", "pale"), ("Uma", "is", "bright")}
    assert no == {("Uma", "is", "dark"), ("Uma", "is", "blue")}


def test_saturated_positive_chain_invalidates_early_default():
    issue, yes, no = evaluate(
        "If someone is not damp then they are hot. "
        "All smooth, bright people are damp. "
        "Bright people are smooth. "
        "If someone is warm then they are bright. Uma is warm."
    )
    assert issue is None and not no
    assert ("Uma", "is", "damp") in yes
    assert ("Uma", "is", "hot") not in yes


def test_relations_ground_each_name_and_keep_variables_bound():
    issue, yes, no = evaluate(
        "The crane sees the otter. The otter is gray. "
        "If something sees the otter and it does not eat the otter then it visits the otter. "
        "If something visits the otter then it does not chase the otter."
    )
    assert issue is None
    assert ("crane", "visits", "otter") in yes
    assert ("otter", "visits", "otter") not in yes
    assert no == {("crane", "chases", "otter")}


@pytest.mark.parametrize(
    ("source", "defect"),
    [
        ("Uma is dry. Uma is not dry.", "contradiction"),
        ("Uma is wet. Wet people are not wet.", "contradiction"),
        ("If Uma is not wet then Uma is wet.", "negative_cycle"),
        ("If Uma is not wet then Uma is dry. If Uma is dry then Uma is wet.", "negative_cycle"),
        ("If Uma is wet then Uma is wet. Uma is green.", None),
        ("If Uma is not wet then Uma is not wet.", None),
    ],
)
def test_structural_exclusions(source, defect):
    assert evaluate(source)[0] == defect


def test_mapping_integrity_and_hidden_fields():
    record, meta = fixture()
    audit = Counter()
    theory, keys = rt.inspect_pair(record, meta, audit)
    assert [keys[rt.item_id(theory, q)] for q in theory.questions] == [1, 0, 1, 0]
    assert audit["verified_questions_QDep_above_three"] == 4
    [row], links, _ = rt.select([theory])
    assert not links and row["source"] == record["context"] and row["query"] in theory.questions
    assert row["task"] == rt.render(row["source"], row["query"])
    assert "closed-world" in row["task"]
    for token in ("SECRET", "AttNeg", "proof", "QDep", "label", "answer\u0022", "maxD"):
        assert token not in rt.encode(row)
    assert rt.select([theory]) == rt.select([replace(theory, questions=theory.questions[::-1])])


@pytest.mark.parametrize("corruption", ["identity", "meaning", "order", "label", "cwa", "integer"])
def test_ingestion_fails_whole_release_on_mismatch(corruption):
    record, meta = fixture()
    if corruption == "identity":
        record["questions"][0]["id"] += "x"
    elif corruption == "meaning":
        meta["rules"]["rule1"]["representation"] = "x"
    elif corruption == "order":
        record["meta"]["sentenceScramble"] = [1, 2]
    elif corruption == "label":
        meta["questions"]["Q1"]["answer"] = False
    elif corruption == "cwa":
        record["questions"][0]["label"] = meta["questions"]["Q1"]["answer"] = False
    else:
        record["questions"][0]["label"] = 1
    with pytest.raises(ValueError):
        rt.inspect_pair(record, meta, Counter())


def test_prefix_index_agrees_with_exhaustive_jaccard():
    rng = random.Random(9824)
    sets = [set(range(20)), set(range(13)), set(range(16)), set(range(10))]
    sets += [set(rng.sample(range(30), rng.randint(1, 30))) for _ in range(80)]
    expected = {}
    for i, j in combinations(range(len(sets)), 2):
        similarity = len(sets[i] & sets[j]) / len(sets[i] | sets[j])
        if similarity >= 0.65:
            expected[i, j] = similarity >= 0.8
    assert {(i, j): flag for i, j, flag in rt.near_pairs(sets)} == expected
    assert rt.shingles("ＵＭＡ, a b c d!") == rt.shingles("uma_a b c d")


def test_grouping_catches_rule_paraphrases_and_rank_is_order_free():
    def make(n, context, query):
        return rt.source_check(f"AttNeg-D3-{n}", context, (query,))[0]

    origins = [
        make(123, "Uma is amber. Amber people are warm.", "Uma is warm."),
        make(456, "If someone is amber then they are warm. Uma is amber.", "Uma is dry."),
        make(789, "Lars is teal. Teal people are slow.", "Lars is slow."),
    ]
    rows, links, counts = rt.select(origins)
    assert not links and counts["clauses_pairs_at_080"] == 1
    assert len(rows) == 2
    assert rt.select(origins[::-1]) == (rows, links, counts)
    ranks = [
        hashlib.sha256(f'[730109,"group","ruletaker","{r["group"]}"]'.encode()).digest()
        for r in rows
    ]
    assert ranks == sorted(ranks)


def test_private_stage_and_replay_guard(tmp_path):
    record, meta = fixture()
    theory, fake = rt.inspect_pair(record, meta, Counter())
    rows, links, counts = rt.select([theory])
    with pytest.raises(ValueError, match="Invalid staging row"):
        rt.stage(tmp_path, [{**rows[0], "proof": "x"}], links, counts, fake)
    audit = rt.stage(tmp_path, rows, links, counts, fake)
    staged = (tmp_path / "staging" / "ruletaker" / "inputs.jsonl").read_bytes()
    assert hashlib.sha256(staged).hexdigest() == audit["inputs_sha256"]
    assert json.loads(staged) == rows[0]
    assert sorted(p.name for p in (tmp_path / "staging" / "ruletaker").iterdir()) == [
        "audit.json",
        "inputs.jsonl",
        "source_links.json",
    ]
    with pytest.raises(ValueError, match="fresh destination"):
        rt.stage(tmp_path, rows, links, counts, fake)


def test_bad_archive_stops_before_interpreting_members(tmp_path):
    path = tmp_path / "bad.zip"
    path.write_bytes(b"unknown release")
    with pytest.raises(ValueError, match="Archive mismatch"):
        rt.ingest(path)
