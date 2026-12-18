"""Use one chat boundary for forced-choice scoring and answer-only LoRA updates."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import batched
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from fluoroscope.internals.hook_extractor import pytorch_activation_cache
from fluoroscope.internals.probe_pipeline import encode_prompts
from fluoroscope.internals.transcript_bridge import adapter_file_hashes, require_parity

from .data import jsonl

ANSWERS = ("YES", "NO")


@dataclass
class Inputs:
    prompts: list[list[int]]
    answers: dict[str, list[int]]

    @property
    def digest(self):
        return sha256(jsonl([self.answers, *self.prompts])).hexdigest()


def encode(tokenizer, rows: list[dict]) -> Inputs:
    """Check *both* completions in context, without adding BOS, EOS or a space."""
    prompts = [row["prompt"] for row in rows]
    switch = "enable_thinking" in tokenizer.get_chat_template()
    ids = encode_prompts(
        tokenizer, prompts, chat=True, thinking="off" if switch else None
    )
    rendered = tokenizer.apply_chat_template(
        [[{"role": "user", "content": p}] for p in prompts],
        add_generation_prompt=True,
        tokenize=False,
        **({"enable_thinking": False} if switch else {}),
    )
    answers = {}
    for answer in ANSWERS:
        suffix = tokenizer.encode(answer, add_special_tokens=False)
        if not suffix or set(suffix).intersection(tokenizer.all_special_ids):
            raise ValueError(f"Invalid tokens for {answer}")
        full = tokenizer([s + answer for s in rendered], add_special_tokens=False)[
            "input_ids"
        ]
        for i, (prefix, sequence) in enumerate(zip(ids, full, strict=True)):
            require_parity(prefix + suffix, sequence, f"prompt {i} + {answer}")
        answers[answer] = suffix
    if answers["YES"] == answers["NO"]:
        raise ValueError("Answers must have distinct token IDs")
    return Inputs(ids, answers)


def tokenizer_for(plan):
    return AutoTokenizer.from_pretrained(plan["model"], revision=plan["revision"])


def load_base(plan):
    model = AutoModelForCausalLM.from_pretrained(
        plan["model"],
        revision=plan["revision"],
        dtype=getattr(torch, plan["dtype"]),
        device_map=plan["device"],
    )
    if model.config.model_type != "qwen3":
        raise ValueError("The reviewer experiment expects a Qwen3 causal LM")
    return model.eval()


def logits(model, prompts, keep=1):
    """Left pad for last-position alignment, with sequence-local position IDs."""
    width = max(map(len, prompts))
    ids = torch.tensor(
        [[0] * (width - len(p)) + p for p in prompts], device=model.device
    )
    lengths = torch.tensor(list(map(len, prompts)), device=model.device)
    mask = torch.arange(width, device=model.device) >= (width - lengths[:, None])
    return model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=(mask.long().cumsum(-1) - 1).clamp_min(0),
        use_cache=False,
        logits_to_keep=keep,
    ).logits.float()


def answer_loss(model, prompts, answers):
    """Summed autoregressive NLL. The final answer token never enters the input."""
    sequences = [p + a[:-1] for p, a in zip(prompts, answers, strict=True)]
    width = max(map(len, answers))
    targets = torch.tensor(
        [[-100] * (width - len(a)) + a for a in answers], device=model.device
    )
    outputs = logits(model, sequences, width)
    return F.cross_entropy(outputs.flatten(0, 1), targets.flatten(), reduction="sum")


@torch.no_grad()
def score(
    model, inputs: Inputs, requests: list[str], batch_size: int, *, capture=frozenset()
):
    """Score both choices in one prefill for Qwen. Save one position for selected rows."""
    model.eval()
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    layers = dict(base.model.layers.named_children()) if capture else {}
    records, states, keys, tokens = [], [], [], []
    examples = zip(requests, inputs.prompts, strict=True)
    for batch in batched(examples, batch_size):
        ids, prompts = zip(*batch, strict=True)
        selected = [i for i, key in enumerate(ids) if key in capture]
        with pytorch_activation_cache(
            model, layers if selected else {}, lambda t, index=selected: t[index, -1, :]
        ) as cache:
            first = logits(model, prompts)[:, 0].log_softmax(-1)
        if selected:
            # Stack only the selected rows on device, then transfer one compact tensor.
            states.append(torch.stack([cache[k] for k in layers], dim=1).cpu())
            keys.extend(ids[i] for i in selected)
            tokens.extend(prompts[i] for i in selected)
        scores = {}
        for answer, suffix in inputs.answers.items():
            total = first[:, suffix[0]]
            if len(suffix) > 1:
                # Teacher-force any remaining tokens outside the activation hooks.
                extra = logits(
                    model, [p + suffix[:-1] for p in prompts], len(suffix) - 1
                )
                targets = torch.tensor(suffix[1:], device=model.device).expand(
                    len(ids), -1
                )
                total = total + extra.log_softmax(-1).gather(
                    2, targets.unsqueeze(-1)
                ).sum((1, 2))
            scores[answer] = total.tolist()
        top = first.argmax(-1).tolist()
        for key, y, n, token in zip(ids, scores["YES"], scores["NO"], top, strict=True):
            records.append(
                {
                    "request_id": key,
                    "verdict": "YES" if y > n else "NO",
                    "logp_yes": y,
                    "logp_no": n,
                    "top_token": token,
                }
            )
    if set(keys) != set(capture):
        raise ValueError("Incomplete probe prompts")
    if not states:
        return records, None
    acts = torch.cat(states)
    if not torch.isfinite(acts).all():
        raise ValueError("Non-finite prompt residuals")
    return records, {"request_ids": keys, "input_ids": tokens, "activations": acts}


def train_adapter(plan, inputs: Inputs, labels: list[str], out: Path, seed: int):
    """Start from a clean base and optimizer for every arm. Respect exported row order."""
    base = load_base(plan)
    torch.manual_seed(seed)
    config = LoraConfig(task_type="CAUSAL_LM", **plan["lora"])
    model = get_peft_model(base, config).train()
    params = [p for p in model.parameters() if p.requires_grad]
    if any("lora_" not in n for n, p in model.named_parameters() if p.requires_grad):
        raise ValueError("Unexpected trainable base weights")
    init = sha256()
    for p in params:
        init.update(p.detach().float().cpu().numpy().tobytes())
    optimizer = torch.optim.AdamW(params, **plan["adamw"])
    effective = plan["effective_batch"]
    steps = {v: k for k, v in plan["steps"].items()}
    losses, hashes = [], {}
    examples = zip(inputs.prompts, labels, strict=True)
    for step, batch in enumerate(batched(examples, effective), start=1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for micro in batched(batch, plan["micro_batch"]):
            prompts, targets = zip(*micro, strict=True)
            loss = answer_loss(
                model, prompts, [inputs.answers[a] for a in targets]
            ) / len(batch)
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss_sum)
        if step in steps:
            folder = out / steps[step]
            model.save_pretrained(folder, save_embedding_layers=False)
            hashes[steps[step]] = adapter_file_hashes(folder)
            print(f"{out.name} step {step}  answer NLL {loss_sum:.4f}", flush=True)
    if len(losses) != plan["steps"]["final"]:
        raise ValueError("Training schedule differs from plan")
    return {"initial_sha256": init.hexdigest(), "losses": losses, "adapters": hashes}
