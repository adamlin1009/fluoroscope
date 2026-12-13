"""Regression checks for the Qwen transcript bridge without loading Qwen weights."""

import json

import pandas as pd
import pytest
from PIL import Image

from fluoroscope.internals.span_masks import span_masks
from fluoroscope.internals.transcript_bridge import history_shift, require_parity
from fluoroscope.plotting.make_plots import (
    plot_inspect_eval_by_framing,
    plot_layer_probe_curve,
)


def test_token_drift():
    require_parity([1, 2, 3], [1, 2, 3], "ok")
    for replay in ([1, 3], [1, 0, 3], [1, 2, 3, 4], [1, 2]):
        with pytest.raises(ValueError, match="sample-7.*token"):
            require_parity([1, 2, 3], replay, "sample-7")


def test_history_shift():
    # The first generation prompt ends with four template tokens. The next
    # prompt can omit them when it embeds the previous tool call as history.
    prompt = [1, 0, 2, 3, 4, 5]
    output = [6, 7, 0]
    assert history_shift(prompt, output, prompt + output + [8, 0], 0) == 0
    assert history_shift(prompt, output, prompt[:2] + output + [8, 0], 0) == -4


def test_synthetic_probe_plots(tmp_path):
    data = pd.DataFrame(
        {
            "layer": [0, 1, 2],
            "auroc_mean": [0.5, 0.7, 0.8],
            "auroc_std": [0.02, 0.04, 0.03],
            "tpr_at_1pct_fpr_mean": [0.01, 0.08, 0.25],
            "tpr_at_1pct_fpr_std": [0.02, 0.04, 0.05],
        }
    )
    path = tmp_path / "probes.csv"
    data.to_csv(path, index=False)
    plot_layer_probe_curve(path, tmp_path)
    for metric in ("auroc", "tpr_at_1pct_fpr"):
        stem = tmp_path / f"probe_{metric}_by_layer"
        assert b"/FontFile2" in stem.with_suffix(".pdf").read_bytes()
        with Image.open(stem.with_suffix(".png")) as image:
            assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
            image.verify()


@pytest.fixture(scope="module")
def tokenizer():
    # Reuse the regular smoke test's small public tokenizer. No Qwen download in CI.
    from transformers import AutoTokenizer

    enc = AutoTokenizer.from_pretrained("openai-community/gpt2")
    enc.add_tokens(["<think>", "</think>", "<tool_call>", "</tool_call>"])
    return enc


@pytest.mark.parametrize(
    ("body", "thought", "answer", "tool"),
    [
        ("<think>\ncount\n</think>\n\n12\n", "count", "12", None),
        ("<think>\n\n</think>\n\n12", "", "12", None),
        ("12", "", "12", None),
        (
            '<think>lookup</think>\n<tool_call>\n{\n"name":"lookup",\n"arguments":{"id":2}\n}\n</tool_call>',
            "lookup",
            "",
            {"name": "lookup", "arguments": {"id": 2}},
        ),
    ],
)
def test_response_masks(tokenizer, body, thought, answer, tool):
    ids = tokenizer.encode(body + tokenizer.eos_token, add_special_tokens=False)
    masks = span_masks(tokenizer, ids)
    for i in range(len(ids)):
        assert sum(int(mask[i]) for mask in masks.values()) <= 1
    assert masks["special"][-1]

    def selected(key):
        return tokenizer.decode(
            [token for token, keep in zip(ids, masks[key], strict=True) if keep]
        )

    assert selected("reasoning") == thought
    assert selected("action") == answer
    payload = selected("tool_call")
    assert (json.loads(payload) if payload else None) == tool


def test_malformed_spans_fail_closed(tokenizer):
    for text in [
        "<think>unfinished",
        "</think>stray",
        "<tool_call>bad",
        "<think><tool_call>",
    ]:
        with pytest.raises(ValueError):
            span_masks(tokenizer, tokenizer.encode(text + tokenizer.eos_token))
    with pytest.raises(ValueError, match="Incomplete"):
        span_masks(tokenizer, tokenizer.encode("no eos"))


@pytest.fixture(scope="module")
def tiny_model(tokenizer):
    from nnterp import StandardizedTransformer
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_hidden_layers=2,
        num_key_value_heads=1,
        num_attention_heads=2,
        intermediate_size=32,
        head_dim=8,
        name_or_path="fixture",
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    raw_model = Qwen3ForCausalLM(config).eval()
    return raw_model, StandardizedTransformer(
        raw_model, tokenizer=tokenizer, device="cpu"
    )


def test_generation_token_capture(tokenizer, tiny_model):
    """Use the real nnterp generation tracer and compare against Transformers."""
    import torch

    from fluoroscope.evals.bridge import generate_ids

    raw_model, model = tiny_model
    prompt = tokenizer.encode("Which shelf?\n\n")
    seen, output = generate_ids(model, prompt, 3)
    ids = torch.tensor([prompt])
    expected = raw_model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        max_new_tokens=3,
    )
    assert seen == prompt
    assert 1 <= len(output) <= 3
    assert seen + output == expected[0].tolist()


def test_inspect_log_to_residuals(tokenizer, tiny_model, monkeypatch, tmp_path):
    """Script only the replies. Use a real tool, .eval file and two-layer Qwen trace."""
    import torch
    from inspect_ai import eval as run_eval
    from inspect_ai.log import read_eval_log
    from inspect_ai.model import get_model

    from fluoroscope.evals import bridge
    from fluoroscope.internals.transcript_bridge import reconstruct_turn, replay

    raw_model, model = tiny_model
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        tokenizer,
        "chat_template",
        "{% if enable_thinking %}think{% endif %}{{ tools|tojson }}\n"
        "{{ messages|tojson }}\nassistant\n",
    )

    def responses(model, prompt, max_tokens):
        text = tokenizer.decode(prompt)
        response = "<think>check</think>\n" if text.startswith("think") else ""
        if "B7" in text:
            response += "B7"
        else:
            response += '<tool_call>\n{"name":"lookup_shelf","arguments":{"item":"atlas"}}\n</tool_call>'
        return prompt, tokenizer.encode(response + tokenizer.eos_token)

    monkeypatch.setattr(bridge, "load_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(bridge, "generate_ids", responses)
    with get_model("qwen3-bridge/fixture", device="cpu", memoize=False) as provider:
        (log,) = run_eval(
            bridge.bridge_eval(2),
            model=provider,
            log_dir=str(tmp_path / "logs"),
            max_samples=1,
            display="none",
            ctl_server=False,
            log_model_api=True,
        )
    assert log.status == "success", log.error
    turns, correct = replay(model, log.location, 2, tmp_path)
    assert len(turns) == 4
    assert correct == 2
    plot_inspect_eval_by_framing(log.location, tmp_path)
    assert (tmp_path / "eval_thinking_comparison.pdf").is_file()
    assert (tmp_path / "eval_samples.html").is_file()
    cached = torch.load(tmp_path / "atlas-on-1.pt", weights_only=True)
    prompt, output = cached["input_ids"], cached["output_ids"]
    with torch.no_grad():
        hidden = raw_model(
            torch.tensor([prompt + output]), output_hidden_states=True, logits_to_keep=1
        ).hidden_states
    torch.testing.assert_close(cached["activations"][:, 0], hidden[1][0, len(prompt) :])
    assert tokenizer.decode(torch.tensor(output)[cached["masks"]["action"]]) == "B7"

    # A dropped EOS in the wire response or a trimmed newline in tool history
    # must both fail before an activation cache can be written.
    sample = read_eval_log(log.location, resolve_attachments=True).samples[-1]
    first, event = [e for e in sample.events if e.event == "model"]
    response = first.call.response
    response["text"] = response["text"].removesuffix(tokenizer.eos_token)
    with pytest.raises(ValueError, match="response token"):
        reconstruct_turn(tokenizer, first, sample.metadata["thinking"], "tampered")
    assert event.input[-1].text.endswith("\n")
    event.input[-1].text = event.input[-1].text.rstrip("\n")
    with pytest.raises(ValueError, match="prompt token"):
        reconstruct_turn(tokenizer, event, sample.metadata["thinking"], "tampered")
