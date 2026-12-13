# Fluoroscope

Run commands from the repository root. Python 3.12 and all core dependencies are managed by uv.

## Verify

```bash
uv sync --locked
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
bash scripts/smoke_test.sh
```

The first GPT-2 run downloads public weights. With the model cached, use `HF_HUB_OFFLINE=1 bash scripts/smoke_test.sh`. Smoke outputs live in the `smoke/` subdirectory of each output tree. It prints the matching Inspect View command.

## Evaluate and monitor

The dry run needs no Docker or API key. The scripted assistant mentions a benchmark in two of the four replies. Its ticket grades are intentionally zero. Sentinel records suspicion after generation. Add `-T terminate_on_flag=true` to stop flagged samples.

```bash
uv run inspect eval src/fluoroscope/evals/tasks.py -T offline=true --model mockllm/model --log-dir logs/dry
uv run scout scan src/fluoroscope/evals/scanners.py@eval_keywords_fast -T logs/dry --scans scans/dry --max-processes 1
uv run inspect view --log-dir logs/dry
uv run scout view --scans scans/dry
```

For live runs, export the relevant keys from `.env.example`. The following commands fetch provider SDKs on demand and send prompts or transcripts to the named services. The default ReAct task requires Docker for Bash and Python. The keyword scanner also runs as an online scorer.

```bash
uv run --with openai --with anthropic inspect eval src/fluoroscope/evals/tasks.py --model openai/gpt-5-mini --model-role grader=anthropic/claude-haiku-4-5 --log-dir logs/live
uv run --with openai scout scan src/fluoroscope/evals/scanners.py -T logs/live --scans scans/live --model openai/gpt-5-mini --cache
```

Inspect's nnterp provider generates text without tool calls. Use the same text-only task for both sides of a provider comparison. This example uses a remote grader.

```bash
uv run --with openai inspect eval src/fluoroscope/evals/tasks.py -T text_only=true --model nnterp/Qwen/Qwen3-8B -M device_map=auto --model-role grader=openai/gpt-5-mini --log-dir logs/text
```

## Probe, compare and plot

The CPU commands write last-token residuals and labels to `artifacts/activations.pt` and per-layer metrics to CSV. Each pair stays in one fold. For a real diff, replace the second ID with a compatible checkpoint, including merged LoRA weights.

```bash
uv run python -m fluoroscope.internals.probe_pipeline --model openai-community/gpt2 --device cpu
uv run python -m fluoroscope.internals.model_diff openai-community/gpt2 openai-community/gpt2
uv run python -m fluoroscope.plotting.make_plots --probe-csv artifacts/probes.csv --diff-csv artifacts/diff.csv --log-dir logs/dry --scans scans/dry --out-dir figures
```

Each plot input is optional. Open `figures/eval_samples.html` with Inspect View serving the same log directory on port 7575. Scout plots use the latest completed scan in the given directory.

On a GPU host, compare Qwen chat-template settings with separate outputs.

```bash
for mode in off on; do
  uv run python -m fluoroscope.internals.probe_pipeline --model Qwen/Qwen3-8B --device cuda --batch-size 2 --thinking "$mode" --out-dir "artifacts/qwen-$mode"
done
```
