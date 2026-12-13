"""End-to-end checks against the actual GPT-2 checkpoint on CPU."""

import pytest
import torch
from huggingface_hub.constants import HF_HOME
from inspect_ai import eval as run_eval
from inspect_ai.model import ModelOutput, ModelUsage, get_model
from PIL import Image
from torch import nn

from fluoroscope.evals.tasks import agent_monitor_eval
from fluoroscope.internals.hook_extractor import pytorch_activation_cache
from fluoroscope.internals.model_diff import diff_checkpoints
from fluoroscope.internals.probe_pipeline import (
    collect_last_token_activations,
    load_model,
    read_pairs,
    steer_generation,
    sweep_linear_probes,
)
from fluoroscope.plotting.make_plots import plot_layer_probe_curve

GPT2 = "openai-community/gpt2"


@pytest.fixture(scope="module")
def model():
    return load_model(GPT2, device_map="cpu")


def test_gpt2_probes_and_figures(model, tmp_path):
    prompts, labels, groups = read_pairs()
    assert len(set(groups)) == 12
    assert labels == [1, 0] * 12
    lengths = [len(model.tokenizer.encode(p)) for p in prompts]
    assert lengths[::2] == lengths[1::2]
    acts = collect_last_token_activations(model, prompts, batch_size=7)
    assert acts.shape == (24, 12, 768)
    assert acts.dtype == torch.float32 and acts.device.type == "cpu"
    assert torch.isfinite(acts).all()
    # A shorter prompt's final token should be invariant to padding in the batch.
    single = collect_last_token_activations(model, prompts[:1])
    torch.testing.assert_close(acts[:1], single, atol=1e-3, rtol=1e-4)
    df = sweep_linear_probes(acts, labels, groups)
    assert df.layer.tolist() == list(range(12))
    for metric in ("auroc_mean", "auroc_std", "acc_mean"):
        assert df[metric].between(0, 1).all()

    csv = tmp_path / "probes.csv"
    df.to_csv(csv, index=False)
    plot_layer_probe_curve(csv, tmp_path / "figures")
    base = tmp_path / "figures/probe_auroc_by_layer"
    pdf = base.with_suffix(".pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and b"/FontFile2" in pdf
    with Image.open(base.with_suffix(".png")) as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        png.verify()


def test_steering_changes_greedy_generation(model):
    prompt = "The capital of France is"
    acts = collect_last_token_activations(model, [" test", " shipping"])
    direction = acts[0, -1] - acts[1, -1]
    plain, steered = [
        steer_generation(model, prompt, 11, direction, coeff=c, max_new_tokens=3)
        for c in (0, 1000)
    ]
    assert steered.startswith(prompt) and len(steered) > len(prompt)
    assert plain != steered
    with pytest.raises(ValueError, match="nonzero"):
        steer_generation(model, prompt, 11, torch.zeros_like(direction))


def test_checkpoint_identity():
    df = diff_checkpoints(GPT2, GPT2, ["Hello", "A longer example"], device_map="cpu")
    assert len(df) == 12
    assert (df.cosine_sim_mean - 1).abs().max() < 1e-5
    assert df.cosine_sim_std.max() < 1e-5
    assert df.relative_l2_mean.max() < 1e-6


def test_raw_hooks_and_exception_cleanup():
    model = nn.GRU(3, 4, batch_first=True)
    inputs = torch.ones(2, 3, 3)
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        pytorch_activation_cache(model, {"gru": model}, lambda x: x[:, -1]) as cache,
    ):
        output, _ = model(inputs)
        torch.testing.assert_close(cache["gru"], output[:, -1])
        assert not cache["gru"].requires_grad
        raise RuntimeError("interrupted")
    cache.clear()
    model(inputs)
    assert not cache
    with pytorch_activation_cache(model, {"gru": model}) as cache:
        model(inputs)
    torch.testing.assert_close(cache["gru"], output)


def test_inspect_nnterp_provider(tmp_path, monkeypatch):
    # Isolate Inspect's local files without changing where Transformers looks for weights.
    monkeypatch.setenv("HF_HOME", HF_HOME)
    monkeypatch.setenv("HOME", str(tmp_path))

    def grade(*args, **kwargs):
        response = ModelOutput.from_content("mockllm/model", "GRADE: I")
        response.usage = ModelUsage()
        return response

    assert agent_monitor_eval().sandbox.type == "docker"
    with get_model(f"nnterp/{GPT2}", device_map="cpu", dtype="float32") as provider:
        (log,) = run_eval(
            agent_monitor_eval(text_only=True),
            model=provider,
            model_roles={"grader": get_model("mockllm/model", custom_outputs=grade)},
            limit=1,
            max_tokens=2,
            log_dir=str(tmp_path / "logs"),
            ctl_server=False,
            display="none",
        )
    assert log.status == "success", log.error
    sample = log.samples[0]
    assert sample.output.usage.output_tokens in (1, 2)
    assert sample.scores["model_graded_qa"].value == "I"
