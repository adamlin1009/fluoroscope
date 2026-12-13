"""Classify Qwen3 response tokens, keeping the prompt out of every mask."""

import torch


def span_masks(tokenizer, output_ids: list[int]) -> dict[str, torch.Tensor]:
    """Index only generated IDs, including EOS. Leave boundary whitespace unselected."""
    tags = {
        "<think>": ("action", "reasoning"),
        "</think>": ("reasoning", "action"),
        "<tool_call>": ("action", "tool_call"),
        "</tool_call>": ("tool_call", "action"),
    }
    controls = {tokenizer.convert_tokens_to_ids(tag): tag for tag in tags}
    if None in controls or len(controls) != len(tags):
        raise ValueError(
            "Tokenizer must have distinct Qwen3 reasoning and tool markers"
        )

    masks = {
        name: torch.zeros(len(output_ids), dtype=torch.bool)
        for name in ("reasoning", "action", "tool_call", "special")
    }
    special = set(tokenizer.all_special_ids)
    state, start = "action", 0
    for i, token in enumerate(output_ids):
        if token not in controls and token not in special:
            continue

        # Preserve spaces inside spans, e.g. indentation inside a JSON object.
        end = i
        while start < end and not tokenizer.decode([output_ids[start]]).strip():
            start += 1
        while start < end and not tokenizer.decode([output_ids[end - 1]]).strip():
            end -= 1
        masks[state][start:end] = True
        masks["special"][i] = True
        if token in controls:
            tag = controls[token]
            expected, next_state = tags[tag]
            if state != expected:
                raise ValueError(f"Unexpected {tag} at response token {i} in {state}")
            state = next_state
        elif token != tokenizer.eos_token_id or i != len(output_ids) - 1:
            raise ValueError(f"Unexpected special token at response token {i}")
        start = i + 1

    if state != "action" or not output_ids or output_ids[-1] != tokenizer.eos_token_id:
        raise ValueError(f"Incomplete Qwen3 response in {state}, check the token limit")
    return masks
