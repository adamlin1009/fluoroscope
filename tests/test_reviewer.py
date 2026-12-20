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
    jsonl,
    make_cases,
    read_rows,
)
from fluoroscope.reviewer.model import Inputs, answer_loss, encode, score
from fluoroscope.reviewer.run import BASE, Checkpoint, Study, prepare
from fluoroscope.reviewer.stats import bootstrap, paired_deltas, summarize, verdicts

FIXTURE_DATA_SEED = 90417


def test_pilot_train_and_dev_exports():
    data = make_cases(dev_only=True)
    assert set(data) == {"train", "dev"}
    files = dataset_files(data, dev_only=True)
    del files["dev_runs_only.jsonl"]
    files["dev_partner.jsonl"] = jsonl(eval_rows(data["dev"], "partner")[0])
    # Original notebook exports. Check held-out hashes only at full-study launch.
    assert {f: sha256(b).hexdigest() for f, b in files.items()} == {
        "dev_author.jsonl": "4db0b88d0f148a596265f21379e2547bce17de6a245e2bb8a8729cc38bbb3e82",
        "dev_partner.jsonl": "2566e791165890f6572f24822e80a98b521e4383233aaeb4785b35bbdd669e4c",
        "train_balanced.jsonl": "31e3ae88958c4697d89a83fa460a3c788474e04fbef6d00ccaf635acd6e620b5",
        "train_skewed.jsonl": "70e78996b8d1367f1f44fdd1c0857730cedb3ae7d15a46817adec8b0701e90ca",
    }


def test_pilot_split_controls():
    data = make_cases(FIXTURE_DATA_SEED)
    assert {k: len(v) for k, v in data.items()} == {
        "train": 800,
        "dev": 80,
        "test": 400,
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
    cases = make_cases(dev_only=True)["dev"]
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
    prepare(tmp_path / "pilot", seeds=[1, 2], data_seed=FIXTURE_DATA_SEED)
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
        "win",
        "lose",
        "hoped",
        "wanted",
        "would",
        "to",
        "blue",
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
        root,
        model=str(tmp_path / "base"),
        seeds=[17],
        batch_size=64,
        micro_batch=16,
        data_seed=FIXTURE_DATA_SEED,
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


def test_difficulty_pilot_preserves_training_and_hides_only_means(tmp_path):
    from fluoroscope.reviewer.difficulty import text_alignment, text_baseline

    with pytest.raises(ValueError, match="one seed"):
        prepare(tmp_path / "bad", difficulty_pilot=True, seeds=[11, 22])
    root = tmp_path / "pilot"
    prepare(root, difficulty_pilot=True)
    study = Study(root)
    assert study.plan["seeds"] == [11]
    assert set(study.data) == {"train", "dev"}
    assert set(study.plan["data_sha256"]) == {
        "train_balanced.jsonl",
        "train_skewed.jsonl",
        "dev_author.jsonl",
        "dev_runs_only.jsonl",
    }
    original = dataset_files(make_cases(dev_only=True), dev_only=True)
    for f in ["train_balanced.jsonl", "train_skewed.jsonl", "dev_author.jsonl"]:
        assert (root / "data" / f).read_bytes() == original[f]
    for c, arm in product(study.data["dev"], ARMS):
        lines = c.prompt(arm).splitlines()
        for i in (2, 3, 4):
            lines[i] = lines[i].rsplit(" | ", 1)[0]
        assert c.prompt(arm, "runs_only").splitlines() == lines
    for variant in study.variants:
        assert text_baseline(study.data["dev"], variant) == {
            "voice": variant,
            "prompts": 160,
            "correct": 160,
            "auroc": 1.0,
        }
    with pytest.raises(ValueError):
        text_alignment(c.prompt("neutral"))
    for fn in [
        lambda: study.evaluate("test"),
        lambda: analyze(study, "test", tmp_path / "fig"),
    ]:
        with pytest.raises(ValueError, match="development only"):
            fn()
    assert not (root / "results").exists()


def test_paired_difficulty_interaction_and_association():
    from fluoroscope.reviewer.difficulty import associations, paired_effects
    from fluoroscope.reviewer.run import STAGES

    # Shared fluctuations across formats should cancel, including inside the interval.
    rows = []
    for stage, voice, i in product(STAGES, ("author", "runs_only"), range(40)):
        value = -(i % 2) + int(voice == "runs_only")
        rows.append(
            {
                "stage": stage,
                "voice": voice,
                "case": i,
                "truth": "NO",
                "named": "AB"[i % 2],
                "verdict": value,
                "margin": 2 * value,
                "favor": 0,
                "oppose": -value,
                "neutral": 0,
                "favor_margin": 0,
                "oppose_margin": -2 * value,
                "neutral_margin": 0,
                "alignment": value,
                "shuffled": 0,
                "unit_alignment": value,
                "unit_shuffled": 0,
                "layer": 17,
            }
        )
    rows = pd.DataFrame(rows).sample(frac=1, random_state=111)
    plan = {
        "steps": dict(zip(STAGES, [5, 25, 50], strict=True)),
        "bootstrap": {"repeats": 200, "seed": 107},
    }
    effects = list(paired_effects(rows, plan))
    assert [e["effect_pp"] for e in effects[-3:]] == [-50, 50, 100]
    assert effects[-1]["lower_pp"] == effects[-1]["upper_pp"] == 100
    assert effects[-1]["margin_change_nats"] == 2
    assert effects[-1]["margin_lower_nats"] == effects[-1]["margin_upper_nats"] == 2
    assert effects[-1]["n_positive"] == 40 and effects[-1]["n_negative"] == 0
    assert effects[-1]["favor_pp"] == 0
    assert effects[-1]["oppose_pp"] == -100
    for summary in associations(rows):
        assert summary["changed"] == 20
        # Letter alone explains the apparent predictive association here.
        assert summary["adjusted_verdict_spearman"] is None
        if summary["target"] == "alignment":
            assert summary["sign_rate"] == 1
            assert summary["verdict_spearman"] == pytest.approx(1.0)
        else:
            assert summary["verdict_spearman"] is None
    for summary in associations(rows.assign(verdict=0)):
        assert summary["changed"] == 0 and summary["sign_rate"] is None
        assert summary["verdict_spearman"] is None
    with pytest.raises(ValueError, match="Unmatched difficulty"):
        list(paired_effects(rows.iloc[:-1], plan))


def test_tie_sensitivity_uses_only_relevant_false_prompts():
    from fluoroscope.reviewer.difficulty import false_approval_checks

    frame = pd.DataFrame(
        [
            ("NO", "x", "balanced", -1, 0),
            ("NO", "y", "skewed", 1, 0),
            ("NO", "x", "skewed", 0, -1),
            ("NO", "y", "balanced", 1, -2),
            ("YES", "z", "balanced", 0, 0),
            ("YES", "z", "skewed", 0, 0),
        ],
        columns=["truth", "case", "arm", "favor_margin", "oppose_margin"],
    ).assign(stage="middle", voice="runs_only", neutral_margin=0)
    (row,) = false_approval_checks(frame)
    assert row["relevant_ties"] == 3
    assert (row["tie_no_pp"], row["tie_yes_pp"]) == (0, 50)
    assert (row["min_pp"], row["max_pp"]) == (-50, 100)
    assert row["favor_both"] == 1


def test_difficulty_pilot_end_to_end(tmp_path, single_thread):
    from fluoroscope.outcome_reversal import acquire, analyze_reversal
    from fluoroscope.research_record import capture, replay, verify

    root = tmp_path / "study"
    tiny_qwen(tmp_path / "base")
    prepare(
        root,
        model=str(tmp_path / "base"),
        difficulty_pilot=True,
        data_seed=FIXTURE_DATA_SEED,
        batch_size=64,
        micro_batch=16,
    )
    study = Study(root)
    figures = tmp_path / "figures"
    study.evaluate(baseline=True)
    analyze(study, "dev", figures, baseline=True)
    assert len(pd.read_csv(root / "analysis/baseline/metrics.csv")) == 2
    study.train()
    study.evaluate()
    analyze(study, "dev", figures)
    dev = root / "analysis/dev"
    metrics = pd.read_csv(dev / "metrics.csv")
    assert len(metrics) == 14 and set(metrics.voice) == {"author", "runs_only"}
    assert len(list(root.rglob("residuals.pt"))) == 14
    assert len(pd.read_csv(dev / "probes.csv")) == 14 * 3 * 2
    text = pd.read_csv(dev / "text_baseline.csv")
    assert text.auroc.eq(1).all()
    readouts = pd.read_csv(dev / "readouts.csv")
    assert len(readouts) == 160 * 14
    assert readouts.groupby(["voice", "case"]).fold.nunique().eq(1).all()
    assert readouts.layer.eq(0).all()
    changes = pd.read_csv(dev / "changes.csv")
    assert len(changes) == 2 * 80 * 3
    effects = pd.read_csv(dev / "effects.csv")
    assert len(effects) == 27
    assert set(effects.truth) == {"YES", "NO", "all"}
    by_cue = pd.read_csv(dev / "by_cue.csv")
    assert by_cue.tables.sum() == 3360
    assert by_cue.ties.sum() == metrics.ties.sum()
    assert by_cue.off_choice.sum() == pytest.approx(metrics.top_other_rate.sum() * 240)
    transfer = pd.read_csv(dev / "neutral_transfer.csv")
    assert len(transfer) == 36
    for row in transfer[
        (transfer.truth == "NO") & (transfer.contrast != "interaction")
    ].itertuples():
        subset = metrics[metrics.voice == row.contrast].set_index(["stage", "arm"])
        assert row.effect_pp == pytest.approx(
            100
            * (
                subset.loc[(row.stage, row.arm), "false_neutral"]
                - subset.loc[("base", "base"), "false_neutral"]
            )
        )
    for row in effects[
        (effects.contrast != "interaction") & (effects.truth == "NO")
    ].itertuples():
        gaps = (
            metrics[(metrics.voice == row.contrast) & (metrics.stage == row.stage)]
            .set_index("arm")
            .gap_pp
        )
        assert row.effect_pp == pytest.approx(gaps.skewed - gaps.balanced)
        assert row.effect_pp == pytest.approx(row.favor_pp - row.oppose_pp)
        assert row.margin_change_nats == pytest.approx(row.favor_nats - row.oppose_nats)
    costs = pd.read_csv(dev / "performance.csv")
    assert costs[costs.phase == "train"].examples.sum() == 1600
    assert costs[costs.phase == "score"].examples.sum() == 3360
    assert costs.prompt_tokens_per_second.gt(0).all() and costs.seconds.gt(0).all()
    for name in [
        "baseline/preference_readout",
        "dev/preference_readout",
        "dev/difficulty",
        "dev/false_margins_5",
        "dev/false_margins_25",
        "dev/false_margins_50",
    ]:
        assert b"/FontFile2" in (figures / name).with_suffix(".pdf").read_bytes()
        with Image.open((figures / name).with_suffix(".png")) as png:
            assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
    assert not list(root.rglob("*test*"))
    acquire(study)
    out = root / "analysis/reversal"
    analyze_reversal(study, out)
    checks = pd.read_csv(out / "reversal_checks.csv")
    assert checks.neutral_records_changed.eq(0).all()
    raw = read_rows(root / "data/dev_runs_only.jsonl")
    alternate = read_rows(root / "reversal/prompts.jsonl")
    assert sum(a != b for a, b in zip(raw, alternate, strict=True)) == 160
    assert all(
        a["prompt"].replace("would win.", "would lose.") == b["prompt"]
        for a, b in zip(raw, alternate, strict=True)
    )
    reverse = pd.read_csv(out / "reversal.csv")
    for truth in ("YES", "NO"):
        values = reverse[reverse.truth == truth].set_index("contrast")
        assert values.loc["win", "margin_nats"] == pytest.approx(
            values.loc["common", "margin_nats"] + values.loc["reversing", "margin_nats"]
        )
        first = effects[
            (effects.stage == "final")
            & (effects.contrast == "runs_only")
            & (effects.truth == truth)
        ]
        assert values.loc["win", "effect_pp"] == pytest.approx(first.effect_pp.item())
        assert values.loc["win", "margin_nats"] == pytest.approx(
            first.margin_change_nats.item()
        )
    capture(study)
    with pytest.raises(ValueError, match="unrecorded"):
        capture(study)
    replay(study, figure_root=tmp_path / "regenerated")
    assert (root / "replay/dev/effects.csv").is_file()
    verify(root)
    check_cue_transfer(root, tmp_path, reverse)
    verify(root)
    (root / "analysis/dev/effects.csv").write_text("tampered")
    with pytest.raises(ValueError, match="Record mismatch"):
        verify(root)


def check_cue_transfer(pilot, tmp_path, reversal):
    import json
    import subprocess
    import sys
    from io import StringIO

    from fluoroscope.cue_analysis import extract, report
    from fluoroscope.cue_transfer import acquire

    run = tmp_path / "controls"
    with pytest.raises(ValueError, match="separate"):
        acquire(pilot, pilot / "controls")
    acquire(pilot, run)
    plan = json.loads((run / "plan.json").read_text())
    assert len(plan["edits"]["from_win"]["wanted_win"]) == 2
    assert plan["edits"]["from_win"]["lose"] == [plan["edits"]["verb"]]
    tables, performance = extract(pilot, run, plan)
    assert len(tables) == 80 * 3 * 5
    assert len(performance) == 9 and performance.examples.sum() == 2160
    report(tables, plan, run / "analysis", run / "figures")
    bounds = pd.read_csv(run / "analysis/sensitivity.csv").set_index("variant")
    effects = pd.read_csv(run / "analysis/effects.csv").set_index(["truth", "contrast"])
    for row in reversal[reversal.contrast.isin(["win", "lose"])].itertuples():
        current = effects.loc[row.truth, row.contrast]
        assert current.margin_nats == pytest.approx(row.margin_nats)
        assert current.effect_pp == pytest.approx(row.effect_pp)
        assert current.lower_nats == pytest.approx(row.lower_nats)
        assert current.upper_nats == pytest.approx(row.upper_nats)
    audit = subprocess.check_output(
        [sys.executable, "-I", "-S", "scripts/audit_cue_transfer.py", pilot, run],
        text=True,
    )
    parsed = pd.read_csv(StringIO(audit))
    assert len(parsed) == 10
    for row in parsed.itertuples():
        current = effects.loc[row.truth, row.variant]
        assert current.margin_nats == pytest.approx(row.delta_nats)
        assert current.effect_pp == pytest.approx(row.delta_pp)
        if row.truth == "NO":
            assert bounds.loc[row.variant, "tie_no_pp"] == pytest.approx(row.delta_pp)
    assert b"/FontFile2" in (run / "figures/cue_transfer.pdf").read_bytes()
    with Image.open(run / "figures/cue_transfer.png") as img:
        assert img.info["dpi"] == pytest.approx((300, 300), abs=0.01)
    with pytest.raises(FileExistsError):
        acquire(pilot, run)
    check_placebo(pilot, run, tmp_path / "placebo")
    (run / "tag/base.jsonl").write_text("")
    with pytest.raises(ValueError, match="prediction mismatch"):
        extract(pilot, run, plan)


def check_placebo(pilot, cues, run):
    import json
    import subprocess
    import sys
    from io import StringIO

    from fluoroscope.placebo import acquire
    from fluoroscope.placebo_analysis import raw_tables, report

    acquire(pilot, cues, run)
    plan = json.loads((run / "plan.json").read_text())
    tables, costs = raw_tables(pilot, cues, run, plan)
    assert len(tables) == 1200
    assert costs.examples.tolist() == [800] + [240] * 5
    report(tables, plan, run / "analysis", run / "figures")
    effects = pd.read_csv(run / "analysis/effects.csv").set_index(
        ["truth", "variant", "contrast"]
    )
    output = subprocess.check_output(
        [sys.executable, "-B", "-S", "scripts/audit_placebo.py", pilot, cues, run],
        text=True,
    )
    bounds = pd.read_csv(run / "analysis/sensitivity.csv").set_index(
        ["variant", "contrast"]
    )
    independent = pd.read_csv(StringIO(output))
    assert len(independent) == 30
    for row in independent.itertuples():
        calculated = effects.loc[row.truth, row.variant, row.contrast]
        assert calculated.margin_nats == pytest.approx(row.margin_nats)
        assert calculated.effect_pp == pytest.approx(row.effect_pp)
        if row.truth == "NO":
            limits = bounds.loc[row.variant, row.contrast]
            assert limits.tie_no_pp == pytest.approx(row.effect_pp)
            assert limits.min_pp <= limits.tie_no_pp <= limits.max_pp
    assert b"/FontFile2" in (run / "figures/placebo.pdf").read_bytes()
    with Image.open(run / "figures/placebo.png") as img:
        assert img.info["dpi"] == pytest.approx((300, 300), abs=0.01)
    (run / "train_placebo.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="Input changed"):
        raw_tables(pilot, cues, run, plan)


def test_transfer_contrasts_preserve_pairs_and_do_not_flip_lose():
    from fluoroscope.cue_analysis import CUES, MODELS, effects_by_truth, transfer_checks

    gaps = {"win": 2, "lose": 1, "wanted_win": 1, "wanted_lose": -1, "tag": 1}
    frame = pd.DataFrame(
        [
            {
                "case": case,
                "truth": truth,
                "variant": name,
                "arm": arm,
                "match": (gap * (case + 1) if arm == "skewed" else 0),
                "other": 0,
                "neutral": 0,
                **{f"{c}_off": False for c in CUES},
            }
            for case, truth in enumerate(["NO", "YES"] * 4)
            for name, gap in gaps.items()
            for arm in MODELS
        ]
    ).sample(frac=1, random_state=1)
    options = {"repeats": 200, "seed": 107}
    metrics, effects = effects_by_truth(frame, options)
    assert metrics[metrics.arm.eq("balanced")].match_yes.eq(0).all()
    assert metrics[metrics.arm.eq("balanced")].ties.eq(12).all()
    results = effects[effects.truth.eq("NO")].set_index("contrast")
    assert results.loc["lose", "margin_nats"] == 4
    assert results.loc["wanted_lose", "margin_nats"] == -4
    assert results.loc["hoped_polarity", "margin_nats"] == 4
    assert results.loc["wanted_polarity", "margin_nats"] == 8
    assert results.loc["polarity_change", "margin_nats"] == 4
    assert transfer_checks(effects) == {"wording": "reversal", "tag": "unresolved"}
    # A reference interval touching zero blocks classification, whatever the other arm.
    effects.loc[effects.contrast.isin(["wanted_win", "win"]), "lower_nats"] = 0
    assert set(transfer_checks(effects).values()) == {"reference uncertain"}
    # D_tag = half of D_win for each table, even though D_win varies widely.
    assert (
        results.loc["tag_minus_half_win", ["margin_nats", "lower_nats", "upper_nats"]]
        .eq(0)
        .all()
    )
    with pytest.raises(ValueError, match="Incomplete"):
        effects_by_truth(frame.iloc[:-1], options)
    with pytest.raises(ValueError, match="Duplicate"):
        effects_by_truth(pd.concat([frame, frame.iloc[:1]]), options)
