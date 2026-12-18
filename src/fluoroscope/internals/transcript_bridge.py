"""Record real Qwen3 Inspect turns, then replay the serialized log through nnterp."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from itertools import zip_longest
from pathlib import Path

import pandas as pd
import torch
from inspect_ai import eval as run_eval
from inspect_ai.log import read_eval_log
from inspect_ai.model import get_model
from inspect_ai.scorer import CORRECT

from fluoroscope.evals.bridge import bridge_eval, reasoning, template_args
from fluoroscope.internals.span_masks import span_masks
from fluoroscope.plotting.make_plots import (
    plot_inspect_eval_by_framing,
    plot_layer_probe_curve,
)


def require_parity(expected: list[int], actual: list[int], label: str) -> None:
    """Report substitutions, insertions and truncations, including trailing tokens."""
    for i, (left, right) in enumerate(zip_longest(expected, actual)):
        if left != right:
            raise ValueError(
                f"{label} token {i}: recorded {left}, replayed {right} "
                f"(lengths {len(expected)} and {len(actual)})"
            )


def reconstruct_turn(tokenizer, event, thinking: bool, label: str):
    """Re-render the logged messages independently from the recorded generation IDs."""
    if event.call is None or not event.call.response:
        raise ValueError(
            f"{label} needs raw model calls recorded with log_model_api=True"
        )
    if (event.config.extra_body or {}).get("enable_thinking") != thinking:
        raise ValueError(f"{label} thinking mode changed")
    args = template_args(event.input, event.tools, thinking)
    text = tokenizer.apply_chat_template(**args, tokenize=False)
    prompt = tokenizer.encode(text, add_special_tokens=False)
    require_parity(event.call.request["input_ids"], prompt, f"{label} prompt")

    # The prompt and continuation are distinct tokenization boundaries. Keep EOS.
    response = event.call.response
    output = tokenizer.encode(response["text"], add_special_tokens=False)
    require_parity(response["output_ids"], output, f"{label} response")
    masks = span_masks(tokenizer, output)
    if torch.stack(list(masks.values())).sum(dim=0).gt(1).any():
        raise ValueError(f"{label} overlapping masks")

    output_ids = torch.tensor(output)

    def selected(name):
        tokens = output_ids[masks[name]].tolist()
        return tokenizer.decode(tokens, clean_up_tokenization_spaces=False).strip()

    message = event.output.message
    if (
        selected("reasoning") != reasoning(message).strip()
        or selected("action") != message.text.strip()
    ):
        raise ValueError(
            f"{label} masked content differs from Inspect's assistant message"
        )
    calls = [
        {"name": call.function, "arguments": call.arguments}
        for call in message.tool_calls or []
    ]
    payload = selected("tool_call")
    if calls != ([json.loads(payload)] if payload else []):
        raise ValueError(
            f"{label} masked tool call differs from Inspect's structured JSON"
        )
    return prompt, output, masks


@torch.no_grad()
def trace_response(model, prompt, output, label):
    """Teacher-force the full turn. Each row represents the token at its own position."""
    ids = torch.tensor([prompt + output])
    start = len(prompt)
    with model.trace(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
        logits_to_keep=1,
    ):
        replayed = model.input_ids.cpu().save()
        layers = [
            model.layers[i].layer_output[0, start:] for i in range(model.num_layers)
        ]
        activations = torch.stack(layers, dim=1).cpu().save()
    require_parity(prompt + output, replayed[0].tolist(), f"{label} trace")
    if activations.shape != (len(output), model.num_layers, model.hidden_size):
        raise ValueError(f"{label} unexpected residual shape {activations.shape}")
    if not torch.isfinite(activations).all():
        raise ValueError(f"{label} non-finite activations")
    return activations


def history_shift(
    prompt: list[int], output: list[int], next_prompt: list[int], eos_id: int
) -> int | None:
    """Measure where the first assistant reply ends when embedded in later history.

    Qwen closes each message with EOS. Match the assistant terminator by
    ordinal, since the template can drop an empty thinking block between turns.
    """
    ends = [i + 1 for i, token in enumerate(next_prompt) if token == eos_id]
    index = prompt.count(eos_id)
    if index >= len(ends):
        return None
    return ends[index] - len(prompt) - len(output)


def checkpoint_revision(model):
    """Read the resolved Hub snapshot even when Transformers omits the config hash."""
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(
        model.repo_id, "config.json", revision=model.revision
    )
    return Path(cached).parent.name if isinstance(cached, str) else model.revision


def adapter_hashes(model) -> dict[str, str] | None:
    """Detect a different adapter even when its local directory was overwritten."""
    from huggingface_hub import try_to_load_from_cache

    if model.peft is None:
        return None
    if not model.adapters_enabled:
        raise ValueError("Bridge replay requires the attached adapter to be enabled")
    root = Path(model.peft)
    if not root.is_dir():
        config = try_to_load_from_cache(model.peft, "adapter_config.json")
        if not isinstance(config, str):
            raise ValueError(f"Cannot identify the cached adapter {model.peft}")
        root = Path(config).parent
    return adapter_file_hashes(root)


def adapter_file_hashes(root: Path) -> dict[str, str]:
    """Fingerprint the config and the unmerged weights together."""
    weights = root / "adapter_model.safetensors"
    if not weights.exists():
        weights = root / "adapter_model.bin"
    hashes = {}
    for path in (root / "adapter_config.json", weights):
        with path.open("rb") as file:
            hashes[path.name] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


def replay(model, log_path, samples, out_dir):
    log = read_eval_log(log_path, resolve_attachments=True)
    if log.status != "success" or len(log.samples or []) != samples:
        raise ValueError(f"Expected {samples} completed samples in {log_path}")
    if log.eval.model != f"qwen3-bridge/{model.repo_id}":
        raise ValueError(f"Log model {log.eval.model} does not match {model.repo_id}")
    revision = (log.eval.metadata or {}).get("revision")
    if revision and revision != checkpoint_revision(model):
        raise ValueError("Checkpoint revision differs from the generation run")
    if (log.eval.metadata or {}).get("adapter_sha256") != adapter_hashes(model):
        raise ValueError(
            "PEFT adapter differs from the generation run. Check --adapter"
        )
    expected = {s.id: s.metadata["thinking"] for s in bridge_eval(samples).dataset}
    if {s.id: s.metadata["thinking"] for s in log.samples} != expected:
        raise ValueError("Missing or mismatched thinking pairs")
    turns = []
    for sample in log.samples:
        events = [e for e in sample.events if e.event == "model"]
        tools = [e for e in sample.events if e.event == "tool"]
        if (
            sample.error
            or sample.limit
            or len(events) != 2
            or len(tools) != 1
            or tools[0].error
            or tools[0].function != "lookup_shelf"
            or [m.role for m in events[1].input[-2:]] != ["assistant", "tool"]
        ):
            raise ValueError(
                f"{sample.id} expected a complete lookup and a final answer"
            )
        previous, result = events[1].input[-2:]
        original = events[0].output.message
        if (
            not previous.tool_calls
            or previous.tool_calls != original.tool_calls
            or reasoning(previous) != reasoning(original)
            or result.tool_call_id != previous.tool_calls[0].id
            or result.text != tools[0].result
        ):
            raise ValueError(
                f"{sample.id} lost reasoning, tool arguments or tool result"
            )
        thinking = sample.metadata["thinking"]
        # Validate both recorded calls before writing activations for either.
        replayed = [
            reconstruct_turn(model.tokenizer, event, thinking, f"{sample.id}-{index}")
            for index, event in enumerate(events)
        ]
        if any(masks["reasoning"].any() for _, _, masks in replayed) != thinking:
            raise ValueError(f"{sample.id} reasoning masks do not match thinking mode")
        for index, (prompt, output, masks) in enumerate(replayed):
            label = f"{sample.id}-{index}"
            counts = {k: int(v.sum()) for k, v in masks.items()}
            if not counts["tool_call" if index == 0 else "action"]:
                raise ValueError(f"{label} missing expected response span")
            acts = trace_response(model, prompt, output, label)
            torch.save(
                {
                    "input_ids": prompt,
                    "output_ids": output,
                    "masks": masks,
                    "activations": acts,
                },
                out_dir / f"{label}.pt",
            )
            turns.append(
                {
                    "turn": label,
                    "thinking": thinking,
                    "prompt_tokens": len(prompt),
                    "output_tokens": len(output),
                    "span_tokens": counts,
                    "shape": list(acts.shape),
                }
            )
            if index == 0:
                # This cross-turn diagnostic is separate from exact per-call parity.
                turns[-1]["history_shift_tokens"] = history_shift(
                    prompt,
                    output,
                    replayed[1][0],
                    model.tokenizer.eos_token_id,
                )
        print(f"  {sample.id}: both turns verified", flush=True)
    correct = sum(sample.scores["match"].value == CORRECT for sample in log.samples)
    return turns, correct


def plot_demo(n_layers, out_dir, figures):
    """Synthetic metrics only. Twenty examples cannot resolve a 1% false positive rate."""
    layer = torch.arange(n_layers)
    depth = layer / (n_layers - 1)
    path = out_dir / "synthetic_probes.csv"
    pd.DataFrame(
        {
            "layer": layer.numpy(),
            "synthetic": True,
            "auroc_mean": (0.5 + 0.4 * depth).numpy(),
            "auroc_std": 0.035,
            "tpr_at_1pct_fpr_mean": (0.01 + 0.55 * depth.square()).numpy(),
            "tpr_at_1pct_fpr_std": 0.025,
        }
    ).to_csv(path, index=False)
    plot_layer_probe_curve(path, figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument(
        "--adapter", help="PEFT adapter directory or Hugging Face repo ID"
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--replay", type=Path, help="Use an existing bridge .eval file")
    args = parser.parse_args()
    task = bridge_eval(args.samples)
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    run = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out_dir = Path("artifacts/bridge") / run
    figures = Path("figures/bridge") / run
    print(f"Loading {args.model} on {device}", flush=True)
    with get_model(
        f"qwen3-bridge/{args.model}", device=device, adapter=args.adapter
    ) as provider:
        model = provider.api.model
        metadata = {
            "revision": checkpoint_revision(model),
            "adapter": model.peft,
            "adapter_sha256": adapter_hashes(model),
        }
        log_path = args.replay
        if not log_path:
            (result,) = run_eval(
                task,
                model=provider,
                log_dir=f"logs/bridge/{run}",
                max_samples=1,
                log_model_api=True,
                metadata=metadata,
                max_tokens=args.max_tokens,
                max_retries=0,
                display="none",
                ctl_server=False,
                fail_on_error=True,
            )
            log_path = Path(result.location)
            if result.status != "success":
                raise RuntimeError(f"{log_path}: {result.error}")
        print(f"Replaying {log_path}", flush=True)
        out_dir.mkdir(parents=True)
        turns, correct = replay(model, log_path, args.samples, out_dir)
        plot_demo(model.num_layers, out_dir, figures)
        plot_inspect_eval_by_framing(str(log_path), figures)
        summary = {
            "log": str(log_path),
            "model": args.model,
            **metadata,
            "device": device,
            "samples": args.samples,
            "correct_samples": correct,
            "verified_turns": len(turns),
            "prompt_tokens": sum(turn["prompt_tokens"] for turn in turns),
            "output_tokens": sum(turn["output_tokens"] for turn in turns),
            "layers": model.num_layers,
            "hidden_size": model.hidden_size,
            "turns": turns,
            "figures": str(figures),
            "synthetic_metrics": ["auroc", "tpr_at_1pct_fpr"],
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"PASS: {args.samples} samples, {len(turns)} turns, {correct} correct lookups. "
            f"See {out_dir} and {figures}."
        )
        print(f"Serve transcripts with uv run inspect view --log-dir {log_path.parent}")


if __name__ == "__main__":
    main()
