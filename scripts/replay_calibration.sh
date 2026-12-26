#!/usr/bin/env bash
# Recompute all transfer effects, uncertainty, controls and three vector figures.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg
mkdir -p figures/research
out="$(mktemp -d figures/research/calibration.XXXXXXXX)"
printf 'Writing to %s\n' "$out"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
"$py" scripts/replay_calibration.py "$out/results"
diff -rq docs/research/calibration/results "$out/results"
"$py" scripts/plot_calibration.py "$out/results" "$out/figures"
printf 'All checked tables match. Plots saved under %s/figures\n' "$out"
