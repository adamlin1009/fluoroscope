"""Compare a base against a second checkpoint or an unmerged PEFT adapter."""

import argparse
import gc
import warnings
from pathlib import Path

import pandas as pd
import torch
from torch.nn.functional import cosine_similarity

from fluoroscope.internals.probe_pipeline import (
    PAIRS,
    add_model_options,
    collect_last_token_activations,
    encode_prompts,
    load_model,
    read_pairs,
)


def diff_checkpoints(
    base_repo: str | Path,
    tuned_repo: str | Path | None = None,
    prompts: list[str] | None = None,
    device_map: str = "auto",
    *,
    adapter: str | Path | None = None,
    batch_size: int = 8,
    chat: bool = False,
    thinking: str | None = None,
) -> pd.DataFrame:
    """Compare matched inputs. An adapter diff needs only one copy of the base."""
    if (tuned_repo is None) == (adapter is None):
        raise ValueError("Specify exactly one of tuned_repo and adapter")
    if not prompts:
        raise ValueError("Provide at least one prompt")

    def encode(model):
        return encode_prompts(model.tokenizer, prompts, chat=chat, thinking=thinking)

    model = load_model(base_repo, device_map=device_map, adapter=adapter)
    tokens = encode(model)
    if adapter is not None:
        model.disable_adapters()
        try:
            a = collect_last_token_activations(model, tokens, batch_size)
        finally:
            model.enable_adapters()
    else:
        a = collect_last_token_activations(model, tokens, batch_size)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        model = load_model(tuned_repo, device_map=device_map)
        if tokens != encode(model):
            raise ValueError(
                "Checkpoint token IDs must match, including chat delimiters"
            )
    b = collect_last_token_activations(model, tokens, batch_size)
    return residual_diff(a, b, warn_identical=adapter is not None)


def residual_diff(
    a: torch.Tensor, b: torch.Tensor, *, warn_identical: bool = False
) -> pd.DataFrame:
    """Compare [prompt, layer, channel] residuals after matching the token IDs."""
    if a.shape != b.shape:
        raise ValueError("Checkpoint activation shapes must match")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Non-finite residuals in checkpoint comparison")
    if warn_identical and torch.equal(a, b):
        warnings.warn(
            "The adapter produced identical last-token residuals on these prompts. "
            "Check its weights and target modules before interpreting the result.",
            stacklevel=2,
        )
    # Tiny LoRA deltas can be smaller than float32 reduction error across 4K
    # channels. Keep identical layers within the mathematical cosine range.
    a, b = a.double(), b.double()
    cosine = cosine_similarity(a, b, dim=-1).clamp(-1, 1)
    drift = (b - a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-8)
    return pd.DataFrame(
        {
            "layer": range(a.size(1)),
            "cosine_sim_mean": cosine.mean(dim=0).numpy(),
            "cosine_sim_std": cosine.std(dim=0, correction=0).numpy(),
            "relative_l2_mean": drift.mean(dim=0).numpy(),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("tuned", nargs="?")
    target.add_argument(
        "--adapter", help="PEFT adapter directory or Hugging Face repo ID"
    )
    add_model_options(parser)
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--output", type=Path, default=Path("artifacts/diff.csv"))
    args = parser.parse_args()
    prompts, _, _ = read_pairs(args.pairs)
    results = diff_checkpoints(
        args.base,
        args.tuned,
        prompts,
        args.device,
        adapter=args.adapter,
        batch_size=args.batch_size,
        chat=args.chat,
        thinking=args.thinking,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
