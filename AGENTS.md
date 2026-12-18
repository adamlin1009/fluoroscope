# Fluoroscope

Before experiments, read and update [the research log](docs/research/log.md). Preserve raw artifacts and the held-out endpoint. Defer the paper during research.

Run commands from the repository root. Python 3.12 and all core dependencies are managed by uv.

## Verify

```bash
uv sync --locked
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
bash scripts/smoke_test.sh
```

The first run downloads GPT-2. Once cached, use `HF_HUB_OFFLINE=1 bash scripts/smoke_test.sh`. Each output tree has a `smoke/` directory.

## Qwen3 transcript bridge

```bash
bash scripts/bridge_smoke_test.sh
HF_HUB_OFFLINE=1 bash scripts/bridge_smoke_test.sh --replay path/to/bridge.eval
```

Runs 10 Qwen3-8B queries with thinking off and on. Use `--samples 2` for one pair. Replay with the same sample count and optional `--adapter`. Replay checks exact token IDs and exports response masks and layer activations. See `artifacts/bridge/<run>/summary.json`. In `figures/bridge/<run>/`, accuracy comes from the log. AUROC and TPR at 1% FPR are synthetic.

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

The probe caches last-token residuals and input IDs. Each pair stays in one fold. For a PEFT diff, replace the second checkpoint with `--adapter PATH_OR_HUB_ID`. The base loads once.

```bash
uv run python -m fluoroscope.internals.probe_pipeline --model openai-community/gpt2 --device cpu
uv run python -m fluoroscope.internals.model_diff openai-community/gpt2 openai-community/gpt2
uv run python -m fluoroscope.plotting.make_plots --probe-csv artifacts/probes.csv --diff-csv artifacts/diff.csv --log-dir logs/dry --scans scans/dry --out-dir figures
```

Each plot input is optional. Open `figures/eval_samples.html` with Inspect View serving the same log directory on port 7575. Scout plots use the latest completed scan in the given directory.

Use `--device mps` on Apple Silicon. Use `--chat` for Llama 3.1 Instruct or Gemma 2 IT. `--thinking` implies chat and requires a compatible template.

```bash
for mode in off on; do
  uv run python -m fluoroscope.internals.probe_pipeline --model Qwen/Qwen3-8B --device cuda --batch-size 2 --thinking "$mode" --out-dir "artifacts/qwen-$mode"
done
uv run python -m fluoroscope.internals.model_diff gpt2 --adapter peft-internal-testing/gpt2-lora-random --output artifacts/lora-diff.csv
uv run python scripts/gemma_scope_smoke_test.py --model google/gemma-2-9b-it --device cuda
```
