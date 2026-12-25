#!/usr/bin/env bash
# CPU replay. The inference clients are never invoked.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
base=docs/research/centered
mkdir -p artifacts/reviewer figures/research
work=$(mktemp -d artifacts/reviewer/centered-replay.XXXXXXXX)
plots=$(mktemp -d figures/research/centered-replay.XXXXXXXX)
uv run --locked python scripts/centered_analysis.py "$base/observations" "$work"
uv run --locked python scripts/centered_edges.py "$work/edges.csv"
for expected in "$base"/results/*.csv; do
    cmp "$expected" "$work/$(basename "$expected")"
done
uv run --locked python scripts/centered_plot.py "$work/primary.csv" "$plots"
printf 'Verified all reference tables under %s\nRendered figures under %s\n' "$work" "$plots"
