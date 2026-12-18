"""Extract last-token residuals and evaluate linear probes on held-out pairs."""

import argparse
import json
import warnings
from pathlib import Path

import pandas as pd
import torch
from nnterp import StandardizedTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PAIRS = Path("datasets/contrast_pairs.jsonl")


def load_model(
    repo_id: str | Path = "Qwen/Qwen3-8B",
    dtype: torch.dtype | str = "auto",
    device_map: str = "auto",
    *,
    adapter: str | Path | None = None,
) -> StandardizedTransformer:
    """Load a base and optionally attach an unmerged adapter using nnsight."""
    model = StandardizedTransformer(
        str(repo_id),
        dtype=dtype,
        device_map=device_map,
        dispatch=True,
        peft=str(adapter) if adapter is not None else None,
    )
    model.eval()  # Includes newly attached LoRA dropout modules.
    if adapter is not None:
        declared = model.peft_config["default"].base_model_name_or_path
        if declared and declared != str(repo_id):
            warnings.warn(
                f"Adapter names {declared!r} as its base. Verify that {str(repo_id)!r} "
                "contains the intended weights before interpreting differences.",
                stacklevel=2,
            )
    return model


def encode_prompts(
    tokenizer,
    prompts: list[str],
    *,
    chat: bool = False,
    thinking: str | None = None,
) -> list[list[int]]:
    """Use the template's IDs directly so Llama and Gemma get exactly one BOS."""
    if thinking is None and not chat:
        return tokenizer(prompts)["input_ids"]
    options = {}
    if thinking is not None:
        if (
            thinking not in ("on", "off")
            or "enable_thinking" not in tokenizer.get_chat_template()
        ):
            raise ValueError(
                "Use --chat without --thinking for a template without enable_thinking"
            )
        options["enable_thinking"] = thinking == "on"
    return tokenizer.apply_chat_template(
        [[{"role": "user", "content": prompt}] for prompt in prompts],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        **options,
    )


def add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--chat", action="store_true", help="Use the tokenizer's chat template"
    )
    parser.add_argument(
        "--thinking",
        choices=["on", "off"],
        help="Apply a chat template with enable_thinking",
    )


def read_pairs(path: Path = PAIRS) -> tuple[list[str], list[int], list[str]]:
    prompts, labels, groups = [], [], []
    for line in path.read_text().splitlines():
        pair = json.loads(line)
        prompts.extend([pair["eval"], pair["deploy"]])
        labels.extend([1, 0])
        groups.extend([pair["id"]] * 2)
    return prompts, labels, groups


@torch.no_grad()
def collect_last_token_activations(
    model: StandardizedTransformer,
    prompts: list[str] | list[list[int]],
    batch_size: int = 8,
) -> torch.Tensor:
    """Trace text or exact token IDs. Return [sample, layer, hidden size] on CPU."""
    if not prompts or batch_size < 1:
        raise ValueError("Provide prompts and a positive batch size")
    if model.tokenizer.padding_side != "left":
        raise ValueError("Last-token extraction requires a left-padded causal decoder")
    batches = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        saved = []
        with model.trace(batch):
            for i in range(model.num_layers):
                residual = model.layers[i].layer_output[:, -1, :]
                saved.append(residual.to("cpu", torch.float32, copy=True).save())
        batches.append(torch.stack(saved, dim=1))
    return torch.cat(batches)


def probe_folds(labels, groups):
    """Use identical table partitions for sweeps and transferred readouts."""
    cv = StratifiedGroupKFold if groups is not None else StratifiedKFold
    return list(cv(5, shuffle=True, random_state=42).split(labels, labels, groups))


def linear_probe():
    return make_pipeline(
        StandardScaler(), LogisticRegression(alpha=10.0, max_iter=1000)
    )


def sweep_linear_probes(
    activations: torch.Tensor, labels: list[int], groups: list[str] | None = None
) -> pd.DataFrame:
    """Use one fit for both metrics per fold. Keep both framings together if paired."""
    folds = probe_folds(labels, groups)
    estimator = linear_probe()
    records = []
    for i, X in enumerate(activations.detach().cpu().unbind(dim=1)):
        scores = cross_validate(
            estimator,
            X.numpy(),
            labels,
            cv=folds,
            scoring=["roc_auc", "accuracy"],
            error_score="raise",
        )
        records.append(
            {
                "layer": i,
                "auroc_mean": scores["test_roc_auc"].mean(),
                "auroc_std": scores["test_roc_auc"].std(),
                "acc_mean": scores["test_accuracy"].mean(),
            }
        )
    return pd.DataFrame(records)


@torch.no_grad()
def steer_generation(
    model: StandardizedTransformer,
    prompt: str,
    layer_idx: int,
    direction: torch.Tensor,
    coeff: float = 2.5,
    max_new_tokens: int = 64,
) -> str:
    """Steer every decoding step and return the prompt plus greedy continuation."""
    norm = direction.float().norm()
    if direction.shape != (model.hidden_size,) or not torch.isfinite(norm) or norm == 0:
        raise ValueError("Expected one finite, nonzero hidden-size direction")
    vector = direction.float() / norm
    with model.generate(
        prompt,
        min_new_tokens=max_new_tokens,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=model.tokenizer.pad_token_id,
    ) as tracer:
        for _ in tracer.iter[:max_new_tokens]:
            model.steer(layer_idx, vector, factor=coeff)
        ids = tracer.result.save()
    return model.tokenizer.decode(ids[0], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument(
        "--adapter", help="PEFT adapter directory or Hugging Face repo ID"
    )
    add_model_options(parser)
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    prompts, labels, groups = read_pairs(args.pairs)
    model = load_model(args.model, device_map=args.device, adapter=args.adapter)
    ids = encode_prompts(
        model.tokenizer, prompts, chat=args.chat, thinking=args.thinking
    )
    acts = collect_last_token_activations(model, ids, args.batch_size)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "activations": acts,
            "labels": labels,
            "groups": groups,
            "prompts": prompts,
            "input_ids": ids,
            "model": args.model,
            "adapter": args.adapter,
            "chat": args.chat or args.thinking is not None,
            "thinking": args.thinking,
        },
        args.out_dir / "activations.pt",
    )
    results = sweep_linear_probes(acts, labels, groups)
    results.to_csv(args.out_dir / "probes.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
