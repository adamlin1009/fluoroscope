#!/usr/bin/env bash
# For a freshly extracted extended review ZIP.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f SOURCE_ONLY.sha256 || ! -f ties.json || -d .git || $# -ne 0 ]]; then
  echo "Run bash scripts/review_ties_from_source.sh in a fresh extended package." >&2
  exit 2
fi
export MPLBACKEND=Agg HF_HUB_OFFLINE=1 UV_LOCKED=1
bash scripts/review_from_source.sh
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
root=docs/research/judge-ties
bash scripts/choose_judge_ties.sh "$root/decisions"
"$py" scripts/check_tie_outputs.py pilot
"$py" scripts/tie_evaluate.py "$root/decisions" "$root/results"
"$py" scripts/check_judge_ties.py "$root/decisions" "$root/results"
for src in rb2 shp; do
  "$py" scripts/tie_joint.py "$src" "$root/results" "$root/sensitivity/$src"
done
"$py" scripts/tie_bounds.py "$root" "$root/bounds"
"$py" scripts/check_tie_outputs.py results
"$py" scripts/plot_judge_ties.py "$root" "$root/figures"
echo "The extended replay is complete. See $root/ for the outputs."
