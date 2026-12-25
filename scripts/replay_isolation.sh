#!/usr/bin/env bash
# Rebuild both the pilot and its follow-up using saved observations.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
bash scripts/replay_centered.sh
base=docs/research/isolation
work=$(mktemp -d artifacts/reviewer/isolation-replay.XXXXXXXX)
plots=$(mktemp -d figures/research/isolation-replay.XXXXXXXX)
uv run --locked python scripts/isolation_analysis.py "$base/observations" "$work"
for expected in "$base"/results/*.csv; do
    cmp "$expected" "$work/$(basename "$expected")"
done
uv run --locked python scripts/isolation_plot.py "$work/measurements.csv" "$plots"
printf 'Verified all follow-up tables under %s\nRendered figures under %s\n' "$work" "$plots"
