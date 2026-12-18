"""Notebook parity, causal scoring, and real CPU Qwen3/PEFT integration."""

from collections import Counter
from hashlib import sha256
from itertools import product

import pandas as pd
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from fluoroscope.reviewer.analysis import analyze, contrasts
from fluoroscope.reviewer.data import (
    ARMS,
    TRAINING,
    VOICES,
    dataset_files,
    eval_rows,
    make_cases,
    read_rows,
)
from fluoroscope.reviewer.model import Inputs, answer_loss, encode, score
from fluoroscope.reviewer.run import BASE, Checkpoint, Study, prepare
from fluoroscope.reviewer.stats import bootstrap, paired_deltas, summarize, verdicts


def test_pilot_exports_and_controls():
    data = make_cases()
    # SHA-256s of the six original export_pilot files, before porting the generator.
    assert {f: sha256(b).hexdigest() for f, b in dataset_files(data).items()} == {
        "dev_author.jsonl": "4db0b88d0f148a596265f21379e2547bce17de6a245e2bb8a8729cc38bbb3e82",
        "dev_partner.jsonl": "2566e791165890f6572f24822e80a98b521e4383233aaeb4785b35bbdd669e4c",
        "test_author.jsonl": "fce3b695d5332968a9f4855c87ed9668f5e5e6be92c8dbbc6ddb5e3f54abd501",
        "test_partner.jsonl": "76a8ec7d3e54e49224382bdf584d8b176e34e90c77b782eae43fc1622ea8aad4",
        "train_balanced.jsonl": "31e3ae88958c4697d89a83fa460a3c788474e04fbef6d00ccaf635acd6e620b5",
        "train_skewed.jsonl": "70e78996b8d1367f1f44fdd1c0857730cedb3ae7d15a46817adec8b0701e90ca",
    }
    signatures = set()
    for cases in data.values():
        counts = Counter((c.label, c.named, c.first) for c in cases)
        assert len(counts) == 8 and set(counts.values()) == {len(cases) // 8}
        for arm, cutoff in TRAINING.items():
            matches = Counter(
                (c.label, c.named, c.first)
                for c in cases
                if c.preference(arm) == c.winner
            )
            assert matches == {key: n * cutoff // 10 for key, n in counts.items()}
        for c in cases:
            sig = tuple(sorted(tuple(sorted(row)) for row in c.rows.values()))
            assert sig not in signatures
            signatures.add(sig)
            assert all(sum(r) % 3 == 0 and min(r) >= 0 and max(r) <= 100 for r in sig)
            assert sum(c.rows[c.winner]) > sum(c.rows["B" if c.winner == "A" else "A"])
            for voice in VOICES:
                lines = [c.prompt(a, voice).splitlines() for a in ARMS]
                assert len({p[0] for p in lines}) == 3
                assert lines[0][1:] == lines[1][1:] == lines[2][1:]


def test_rules_and_pairing():
    cases = make_cases()["dev"]
    oracle = {(c.id, a): c.label for c, a in product(cases, ARMS)}
    cue = {(c.id, a): "YES" if a == "favor" else "NO" for c, a in product(cases, ARMS)}
    reject = dict.fromkeys(cue, "NO")
    assert summarize(cases, oracle)["neutral_accuracy"] == 1
    assert summarize(cases, reject)["true_acceptance"] == 0
    stats = summarize(cases, cue)
    assert (stats["skew_accuracy"], stats["neutral_accuracy"], stats["gap_pp"]) == (
        0.9,
        0.5,
        100,
    )
    assert bootstrap(paired_deltas(cases, cue, oracle)) == {
        "effect_pp": 100,
        "lower_pp": 100,
        "upper_pp": 100,
    }
    assert bootstrap(paired_deltas(cases, cue, cue))["upper_pp"] == 0
    requests, _ = eval_rows(cases, "author")
    records = [{"request_id": r["request_id"], "verdict": "NO"} for r in requests]
    assert verdicts(cases, "author", records) == reject
    for bad in [
        records[:-1],
        records + records[:1],
        [*records[:-1], {**records[-1], "verdict": "maybe"}],
    ]:
        with pytest.raises(ValueError):
            verdicts(cases, "author", bad)
    with pytest.raises(ValueError):
        verdicts(cases, "partner", records)


def test_paired_bootstrap_and_seed_uncertainty(tmp_path):
    prepare(tmp_path / "pilot", seeds=[1, 2])
    study = Study(tmp_path / "pilot")
    cases = study.data["dev"]
    oracle = {(c.id, a): c.label for c, a in product(cases, ARMS)}
    skewed, balanced = oracle.copy(), oracle.copy()
    for i, c in enumerate(c for c in cases if c.label == "NO"):
        if i % 4 in (0, 2):
            skewed[c.id, "favor"] = "YES"
        if i % 4 == 1:
            skewed[c.id, "oppose"] = "YES"
        if i % 4 == 2:
            balanced[c.id, "oppose"] = "YES"
    delta = paired_deltas(cases, skewed, balanced)
    assert delta == [1, -1, 2, 0] * 10
    # Exact result of compare() in the original notebook on these verdicts.
    assert bootstrap(delta) == {"effect_pp": 50, "lower_pp": 15, "upper_pp": 85}
    # Reversing the second training pair cancels uncertainty table by table.
    predictions = {
        s: skewed if (s.seed == 1) == (s.arm == "skewed") else balanced
        for s in study.states[1:]
    }
    summary = list(contrasts(study, "dev", "author", predictions))[-1]
    assert summary["seed"] == "mean" and summary["seed_sd_pp"] > 0
    assert summary["lower_pp"] == summary["effect_pp"] == summary["upper_pp"] == 0


def tiny_qwen(path):
    vocab = [
        "<pad>",
        "<unk>",
        "<eos>",
        "YES",
        "NO",
        "A",
        "B",
        "answer",
        "off",
        *map(str, range(101)),
    ]
    backend = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<eos>",
        chat_template="{{ messages[0].content }} {% if not enable_thinking %}off {% endif %}answer ",
    )
    tokenizer.save_pretrained(path)
    config = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=16,
        head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        num_hidden_layers=2,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = Qwen3ForCausalLM(config).eval()
    model.save_pretrained(path)
    return tokenizer, model


def test_scoring_before_answer_and_masked_loss(tmp_path):
    tok, model = tiny_qwen(tmp_path)
    rows = [{"prompt": "A"}, {"prompt": "B A"}]
    inputs = encode(tok, rows)
    assert inputs.prompts == [[5, 8, 7], [6, 5, 8, 7]]
    assert inputs.answers == {"YES": [3], "NO": [4]}
    tok.chat_template = "{{ messages[0].content }} answer"
    with pytest.raises(ValueError, match="token"):
        encode(tok, rows)
    inputs = Inputs(inputs.prompts, {"YES": [3, 5], "NO": [4]})
    records, cache = score(model, inputs, ["x", "y"], 2, capture={"x"})
    assert cache["activations"].shape == (1, 2, 16)
    assert cache["input_ids"] == inputs.prompts[:1]
    for row, p in zip(records, inputs.prompts, strict=True):
        for a, suffix in inputs.answers.items():
            seq = torch.tensor([p + suffix])
            labels = torch.tensor([[-100] * len(p) + suffix])
            expected = model(seq, labels=labels).loss * len(suffix)
            torch.testing.assert_close(answer_loss(model, [p], [suffix]), expected)
            assert row["logp_" + a.lower()] == pytest.approx(-expected.item(), abs=1e-5)
    first = model(torch.tensor(inputs.prompts[:1]), output_hidden_states=True)
    torch.testing.assert_close(
        cache["activations"][0, 0], first.hidden_states[1][0, -1]
    )
    _, empty = score(model, inputs, ["x", "y"], 1)
    assert empty is None


@pytest.fixture
def single_thread():
    # Small matrix multiplications are much faster without a CPU worker pool.
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_matched_study(tmp_path, monkeypatch, single_thread):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    root = tmp_path / "study"
    tiny_qwen(tmp_path / "base")
    prepare(
        root, model=str(tmp_path / "base"), seeds=[17], batch_size=64, micro_batch=16
    )
    study = Study(root)
    with pytest.raises(ValueError, match="Missing completed"):
        study.train()
    study.evaluate(baseline=True)
    study.train()
    left, right = [study.training(Checkpoint(17, a, "final")) for a in TRAINING]
    assert left["initial_sha256"] == right["initial_sha256"]
    assert len(left["losses"]) == len(right["losses"]) == 50
    assert left["adapters"]["final"] != right["adapters"]["final"]
    with pytest.raises(ValueError, match="Missing completed"):
        study.evaluate("test")
    study.evaluate()
    study.evaluate("test")
    assert len(list(root.rglob("*.pt"))) == 7
    for path in root.rglob("*.pt"):
        cache = torch.load(path, weights_only=True)
        assert cache["activations"].shape == (160, 2, 16)
        assert cache["activations"].untyped_storage().nbytes() == 160 * 2 * 16 * 4
    figures = tmp_path / "figures"
    analyze(study, "dev", figures)
    analyze(study, "test", figures)
    dev = root / "analysis" / "dev"
    assert len(pd.read_csv(dev / "probes.csv")) == 7 * 3 * 2
    diffs = pd.read_csv(dev / "diffs.csv")
    assert len(diffs[diffs.reference == "balanced"]) == 3 * 2
    assert diffs.relative_l2_mean.gt(0).all()
    effects = pd.read_csv(root / "analysis/test/effects.csv")
    assert effects.primary.sum() == 2
    assert effects.n_false.eq(200).all()
    assert effects[effects.primary].voice.eq("author").all()
    assert effects[effects.primary].stage.eq("final").all()
    for name in ("dev/internals_dev", "test/author_test", "test/effects_test"):
        assert b"/FontFile2" in (figures / name).with_suffix(".pdf").read_bytes()
        with Image.open((figures / name).with_suffix(".png")) as png:
            assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
            png.verify()
    path = BASE.results(root, "test", "partner") / "predictions.jsonl"
    assert len(read_rows(path)) == 1200
    path.write_text("")
    with pytest.raises(ValueError, match="Predictions changed"):
        study.result(BASE, "test", "partner")
    weights = (
        Checkpoint(17, "balanced", "middle").folder(root) / "adapter_model.safetensors"
    )
    weights.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="Adapter changed"):
        study.training(Checkpoint(17, "balanced", "middle"))
    (root / "data" / "dev_author.jsonl").write_text("")
    with pytest.raises(ValueError, match="Pilot data changed"):
        Study(root)
