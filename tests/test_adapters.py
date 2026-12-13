"""Exercise the real PEFT serialization and nnsight paths with small CPU models."""

import pytest
import torch
from nnsight import TransformersModel
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    AutoModelForCausalLM,
    Gemma2Config,
    Gemma4UnifiedConfig,
    Gemma4UnifiedTextConfig,
    LlamaConfig,
    PreTrainedTokenizerFast,
    Qwen3Config,
)

from fluoroscope.internals.hook_extractor import pytorch_activation_cache
from fluoroscope.internals.model_diff import diff_checkpoints
from fluoroscope.internals.probe_pipeline import (
    collect_last_token_activations,
    encode_prompts,
    load_model,
)
from fluoroscope.internals.transcript_bridge import adapter_hashes


def tiny_tokenizer():
    vocab = ["<pad>", "<eos>", "<bos>", "<unk>", "red", "blue", "book", "answer"]
    backend = Tokenizer(
        models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 2)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
        chat_template="{{ bos_token }} {{ messages[0].content }}{% if add_generation_prompt %} answer{% endif %}",
    )


@pytest.mark.parametrize(
    "config_type",
    [
        LlamaConfig,
        Gemma2Config,
        Qwen3Config,
        Gemma4UnifiedTextConfig,
        Gemma4UnifiedConfig,
    ],
)
def test_unmerged_adapter_on_standardized_layers(tmp_path, config_type):
    base, adapter = tmp_path / "base", tmp_path / "lora"
    tokenizer = tiny_tokenizer()
    text_config = (
        Gemma4UnifiedTextConfig if config_type is Gemma4UnifiedConfig else config_type
    )
    config = text_config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
    )
    if config_type is Gemma4UnifiedConfig:
        config = Gemma4UnifiedConfig(text_config=config)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        raw = AutoModelForCausalLM.from_config(config).eval()
        raw.save_pretrained(base)
        tokenizer.save_pretrained(base)
        # Nonzero weights in just the second layer make an accidental no-op obvious.
        adapted = get_peft_model(
            raw,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=2,
                lora_alpha=4,
                lora_dropout=0.25,
                target_modules=["down_proj"],
                layers_to_transform=[1],
                init_lora_weights=False,
            ),
        ).eval()
    adapted.save_pretrained(adapter, save_embedding_layers=False)
    model = load_model(base, device_map="cpu", adapter=adapter)
    assert isinstance(model, TransformersModel)
    assert model.peft == str(adapter) and model.adapters_enabled
    hashes = adapter_hashes(model)
    assert set(hashes) == {"adapter_config.json", "adapter_model.safetensors"}
    prompts = ["red book", "blue"]
    ids = encode_prompts(model.tokenizer, prompts, chat=True)
    assert ids == [[2, 4, 6, 7], [2, 5, 7]]
    assert model.tokenizer.encode("<bos> red book answer")[:2] == [2, 2]
    with pytest.raises(ValueError, match="--chat"):
        encode_prompts(model.tokenizer, prompts, thinking="off")
    active = collect_last_token_activations(model, ids)
    # Compare to ordinary PEFT forwards, using unpadded inputs and raw hooks.
    layers = getattr(raw.model, "language_model", raw.model).layers
    with torch.no_grad():
        for row, tokens in enumerate(ids):
            with pytorch_activation_cache(raw, dict(layers.named_children())) as cache:
                adapted(input_ids=torch.tensor([tokens]))
            expected = torch.stack([x[0, -1] for x in cache.values()])
            torch.testing.assert_close(active[row], expected)

    model.disable_adapters()
    with pytest.raises(ValueError, match="enabled"):
        adapter_hashes(model)
    baseline = collect_last_token_activations(model, ids)
    clean = collect_last_token_activations(load_model(base, device_map="cpu"), ids)
    assert torch.equal(baseline, clean)
    assert torch.equal(active[:, 0], baseline[:, 0])
    assert not torch.equal(active[:, 1], baseline[:, 1])
    model.enable_adapters()
    assert torch.equal(active, collect_last_token_activations(model, ids))
    diff = diff_checkpoints(
        base, prompts=prompts, adapter=adapter, device_map="cpu", chat=True
    )
    assert diff.relative_l2_mean.iloc[0] == 0
    assert diff.relative_l2_mean.iloc[1] > 0
    assert diff.cosine_sim_mean.between(-1, 1).all()
    assert diff.cosine_sim_mean.iloc[0] == pytest.approx(1.0, abs=1e-12)
    assert diff.cosine_sim_mean.iloc[1] < 1
    # Replacing the adapter under the same name invalidates a bridge replay.
    adapted.peft_config["default"].base_model_name_or_path = "different/checkpoint"
    with torch.no_grad():
        for name, parameter in adapted.named_parameters():
            if "lora_B" in name:
                parameter.zero_()
    adapted.save_pretrained(adapter, save_embedding_layers=False)
    assert adapter_hashes(model) != hashes
    with pytest.warns(UserWarning) as captured:
        identity = diff_checkpoints(
            base, prompts=prompts, adapter=adapter, device_map="cpu"
        )
    assert (identity.relative_l2_mean == 0).all()
    assert any("different/checkpoint" in str(w.message) for w in captured)
    assert any("identical last-token" in str(w.message) for w in captured)


def test_diff_requires_one_comparison_target():
    with pytest.raises(ValueError, match="exactly one"):
        diff_checkpoints("base", prompts=["test"])
    with pytest.raises(ValueError, match="exactly one"):
        diff_checkpoints("base", "tuned", ["test"], adapter="lora")
