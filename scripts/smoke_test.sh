#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export MPLBACKEND=Agg
export UV_LOCKED=1
model=openai-community/gpt2
mkdir -p logs/smoke
logs=$(mktemp -d logs/smoke/run-XXXXXXXX)

uv run pytest -q
uv run python -m fluoroscope.internals.probe_pipeline --model "$model" --out-dir artifacts/smoke
uv run python -m fluoroscope.internals.model_diff "$model" "$model" --output artifacts/smoke/diff.csv
uv run inspect eval src/fluoroscope/evals/tasks.py -T offline=true \
    --model mockllm/model --log-dir "$logs" --display plain --ctl-server=false \
    --scanner src/fluoroscope/evals/scanners.py@eval_keywords_fast --scans scans/smoke
uv run python -m fluoroscope.plotting.make_plots \
    --probe-csv artifacts/smoke/probes.csv --diff-csv artifacts/smoke/diff.csv \
    --log-dir "$logs" --scans scans/smoke --out-dir figures/smoke

echo "Smoke test passed. See figures/smoke/ and run uv run inspect view --log-dir $logs for transcripts."
