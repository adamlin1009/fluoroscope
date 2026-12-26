#!/usr/bin/env bash
# Verify the decisions and demonstrate the estimator's separate inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg
mkdir -p figures/research
out="$(mktemp -d figures/research/override.XXXXXXXX)"
src="docs/research/override-audit"
printf 'Writing to %s\n' "$out"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
"$py" scripts/replay_override_audit.py "$out/results"
diff -rq "$src/results" "$out/results"
"$py" -I scripts/override_audit.py "$out/results/observed.csv" "$out/observable"
for f in estimates bounds witnesses; do
  cmp "$out/observable/$f.csv" "$out/results/$f.csv"
done
"$py" scripts/plot_override_audit.py "$out/results" "$out/figures"
cmp "$src/figures/explorer.html" "$out/figures/explorer.html"
printf 'Verified audit against the observable-only calculation. Open %s/figures/explorer.html\n' "$out"
