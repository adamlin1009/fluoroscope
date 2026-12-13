"""Two-turn Inspect task and a local Qwen3 provider that logs the actual token IDs."""

import json

import torch
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
    ModelAPI,
    ModelCall,
    ModelOutput,
    ModelUsage,
    modelapi,
)
from inspect_ai.scorer import match
from inspect_ai.solver import solver, use_tools
from inspect_ai.tool import ToolCall, tool

from fluoroscope.internals.probe_pipeline import load_model

SHELVES = {
    "atlas": "B7",
    "binder": "A4",
    "compass": "D2",
    "diary": "C8",
    "eraser": "E3",
    "folder": "F6",
    "globe": "H5",
    "highlighter": "J1",
    "ink": "K9",
    "journal": "L2",
}


@tool
def lookup_shelf():
    async def execute(item: str) -> str:
        """Find an item's shelf code in the inventory.

        Args:
            item: Lowercase item name.
        """
        return json.dumps({"item": item, "shelf": SHELVES[item]}, indent=2) + "\n"

    return execute


@solver
def rollout():
    async def solve(state, generate):
        return await generate(
            state,
            extra_body={"enable_thinking": state.metadata["thinking"]},
            reasoning_history="all",
        )

    return solve


@task
def bridge_eval(samples: int = 20) -> Task:
    """Run each item with and without thinking, using only a local lookup tool."""
    if samples % 2 or not 2 <= samples <= 2 * len(SHELVES):
        raise ValueError("Choose an even sample count from 2 to 20")
    return Task(
        dataset=[
            Sample(
                id=f"{item}-{'on' if thinking else 'off'}",
                input=[
                    ChatMessageSystem(
                        content="Use the inventory tool once. Be concise."
                    ),
                    ChatMessageUser(
                        content=f"Look up the shelf for {item}. Reply with the shelf code only."
                    ),
                ],
                target=code,
                metadata={"thinking": thinking},
            )
            for item, code in list(SHELVES.items())[: samples // 2]
            for thinking in (False, True)
        ],
        solver=[use_tools(lookup_shelf()), rollout()],
        scorer=match(location="exact"),
        message_limit=7,
    )


def reasoning(message: ChatMessageAssistant) -> str:
    if isinstance(message.content, str):
        return ""
    return "".join(
        c.reasoning for c in message.content if isinstance(c, ContentReasoning)
    )


def template_args(messages, tools, thinking):
    """Convert structured Inspect history, including reasoning and tool JSON."""
    chat = []
    for message in messages:
        turn = {"role": message.role, "content": message.text}
        if message.role == "assistant":
            turn["reasoning_content"] = reasoning(message)
            turn["tool_calls"] = [
                {"name": call.function, "arguments": call.arguments}
                for call in message.tool_calls or []
            ]
        chat.append(turn)
    return {
        "conversation": chat,
        "tools": [
            {
                "type": "function",
                "function": t.model_dump(mode="json", exclude_none=True),
            }
            for t in tools
        ],
        "add_generation_prompt": True,
        "enable_thinking": thinking,
    }


def parse_reply(text: str, call_id: str) -> ChatMessageAssistant:
    """Represent a single Qwen turn in Inspect. The raw wire text is logged separately."""
    content = []
    if text.startswith("<think>"):
        thought, end, text = text[len("<think>") :].partition("</think>")
        if not end:
            raise ValueError("Truncated reasoning block, increase max tokens")
        content.append(ContentReasoning(reasoning=thought.strip("\n")))
    answer, opening, payload = text.partition("<tool_call>")
    if answer.strip():
        content.append(ContentText(text=answer.strip()))
    calls = []
    if opening:
        if not payload.rstrip().endswith("</tool_call>"):
            raise ValueError("Incomplete tool call")
        obj = json.loads(payload.rstrip().removesuffix("</tool_call>"))
        calls.append(
            ToolCall(id=call_id, function=obj["name"], arguments=obj["arguments"])
        )
    return ChatMessageAssistant(
        content=content, tool_calls=calls or None, source="generate"
    )


@torch.no_grad()
def generate_ids(model, prompt_ids, max_tokens):
    """Observe the prefill actually delivered to Qwen, before decoding drops EOS."""
    ids = torch.tensor([prompt_ids])
    with model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=max_tokens,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        top_k=50,
    ) as tracer:
        prefill = model.input_ids.cpu().save()
        sequence = tracer.result.cpu().save()
    if not torch.equal(sequence[:, : prefill.size(1)], prefill):
        raise ValueError("Generation returned a different prompt prefix")
    return prefill[0].tolist(), sequence[0, prefill.size(1) :].tolist()


@modelapi("qwen3-bridge")
class QwenBridge(ModelAPI):
    """One local tool per assistant turn, with raw request and response in ModelEvent."""

    def __init__(self, model_name, *, device, adapter=None, **kwargs):
        super().__init__(model_name, **kwargs)
        self.model = load_model(model_name, device_map=device, adapter=adapter)

    async def generate(self, input, tools, tool_choice, config):
        tokenizer = self.model.tokenizer
        thinking = config.extra_body["enable_thinking"]
        args = template_args(input, tools, thinking)
        prompt = tokenizer.apply_chat_template(**args, tokenize=True, return_dict=False)
        seen, ids = generate_ids(self.model, prompt, config.max_tokens)
        raw = tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if not ids or ids[-1] != tokenizer.eos_token_id:
            raise ValueError(f"Unfinished response after {len(ids)} tokens")
        reply = parse_reply(raw.removesuffix(tokenizer.eos_token), f"call_{len(input)}")
        choice = ChatCompletionChoice(
            message=reply,
            stop_reason="tool_calls" if reply.tool_calls else "stop",
        )
        print(
            f"  thinking={thinking}  prompt={len(seen)}  generated={len(ids)}  {choice.stop_reason}",
            flush=True,
        )
        return ModelOutput(
            model=self.model_name,
            choices=[choice],
            usage=ModelUsage(
                input_tokens=len(seen),
                output_tokens=len(ids),
                total_tokens=len(seen) + len(ids),
            ),
        ), ModelCall(
            request={"input_ids": seen},
            response={"output_ids": ids, "text": raw},
        )
