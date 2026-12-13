"""Compare corresponding residual streams, loading one checkpoint at a time."""

import argparse
import gc
from pathlib import Path

import pandas as pd
import torch
from torch.nn.functional import cosine_similarity

from fluoroscope.internals.probe_pipeline import (
    PAIRS,
    collect_last_token_activations,
    load_model,
    read_pairs,
)


def diff_checkpoints(
    base_repo: str,
    tuned_repo: str,
    prompts: list[str],
    device_map: str = "auto",
) -> pd.DataFrame:
    """Use checkpoints with matching layers, hidden sizes and tokenization."""

    def extract(repo):
        model = load_model(repo, device_map=device_map)
        tokens = model.tokenizer(prompts)["input_ids"]
        return tokens, collect_last_token_activations(model, prompts)

    tokens_a, a = extract(base_repo)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tokens_b, b = extract(tuned_repo)
    if tokens_a != tokens_b or a.shape != b.shape:
        raise ValueError("Checkpoint token IDs and activation shapes must match")
    cosine = cosine_similarity(a, b, dim=-1)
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
    parser.add_argument("tuned")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--output", type=Path, default=Path("artifacts/diff.csv"))
    args = parser.parse_args()
    prompts, _, _ = read_pairs(args.pairs)
    results = diff_checkpoints(args.base, args.tuned, prompts, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
