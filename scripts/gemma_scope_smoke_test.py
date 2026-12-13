"""Check Gemma Scope's 9B-IT residual SAE on the included contrast prompts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from fluoroscope.internals.probe_pipeline import load_model, read_pairs

SAE = "google/gemma-scope-9b-it-res"
REVISION = "e86af97a5b6fbbccca28ab654f2fda1b0768f770"
LAYER = 20
PARAMS = f"layer_{LAYER}/width_16k/average_l0_47/params.npz"


@torch.no_grad()
def residuals(model, prompts):
    """Keep each non-special token's row and its original position in the prompt."""
    if (
        model.config.get_text_config().model_type != "gemma2"
        or model.hidden_size != 3584
        or model.num_layers != 42
    ):
        raise ValueError("This SAE expects the Gemma 2 9B IT residual stream")
    special = torch.tensor(model.tokenizer.all_special_ids)
    values, positions = [], []
    for index, prompt in enumerate(prompts):
        with model.trace(prompt):
            ids = model.input_ids[0].cpu().save()
            post = model.layers[LAYER].layer_output[0].float().cpu().save()
        keep = ~torch.isin(ids, special)
        values.append(post[keep])
        positions.extend(
            (index, i, int(ids[i])) for i in keep.nonzero().flatten().tolist()
        )
    return torch.cat(values), positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="google/gemma-2-9b-it")
    parser.add_argument("--adapter")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("artifacts/gemma-scope.pt"))
    args = parser.parse_args()
    model = load_model(args.model, device_map=args.device, adapter=args.adapter)
    prompts, labels, groups = read_pairs()
    x, positions = residuals(model, prompts)
    path = hf_hub_download(SAE, PARAMS, revision=REVISION)
    with np.load(path, allow_pickle=False) as params:
        weights = {name: torch.from_numpy(params[name]) for name in params.files}
    pre = x @ weights["W_enc"] + weights["b_enc"]
    features = torch.where(pre > weights["threshold"], pre.relu(), 0.0)
    reconstruction = features @ weights["W_dec"] + weights["b_dec"]
    l0 = features.count_nonzero(dim=1).float().mean().item()
    fvu = (x - reconstruction).square().sum() / (x - x.mean(0)).square().sum()
    if not torch.isfinite(fvu) or not 0 < l0 < features.size(1):
        raise ValueError("Degenerate Gemma Scope reconstruction or feature counts")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": args.model,
            "adapter": args.adapter,
            "sae": SAE,
            "revision": REVISION,
            "params": PARAMS,
            "layer": LAYER,
            "prompts": prompts,
            "labels": labels,
            "groups": groups,
            "positions": positions,
            "features": features.to_sparse(),
            "mean_l0": l0,
            "fraction_variance_unexplained": fvu.item(),
        },
        args.output,
    )
    print(f"{len(positions)} tokens, {l0:.1f} active features per token, FVU {fvu:.3f}")


if __name__ == "__main__":
    main()
