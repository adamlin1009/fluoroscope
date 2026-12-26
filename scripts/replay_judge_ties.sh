#!/usr/bin/env bash
# Rebuild the tie, audit-budget and pilot-spread diagnostics from checked votes.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
ref=docs/research/judge-ties
plots=0
pixels=0
for arg in "$@"; do
  case "$arg" in
    --plots-only) plots=1 ;;
    --compare-pixels) pixels=1 ;;
    *) echo "usage: $0 [--plots-only] [--compare-pixels]" >&2; exit 2 ;;
  esac
done
mkdir -p figures/research
out=$(mktemp -d figures/research/judge-ties.XXXXXXXX)
printf 'Writing to %s\n' "$out"
py=$(uv run --locked python -c 'import sys; print(sys.executable)')
verify() {
  "$py" scripts/verify_audit_tables.py "$ref/$1" "$out/$1" --numbers
}
if (( plots )); then
  root="$ref"
else
  root="$out"
  bash scripts/choose_judge_ties.sh "$out/decisions"
  "$py" scripts/tie_evaluate.py "$out/decisions" "$out/results"
  verify results
  "$py" scripts/check_judge_ties.py "$out/decisions" "$out/results"
  for src in rb2 shp; do
    "$py" scripts/tie_joint.py "$src" "$out/results" "$out/sensitivity/$src"
  done
  verify sensitivity
  "$py" scripts/tie_bounds.py "$root" "$out/bounds"
  verify bounds
fi
"$py" scripts/tie_viewer.py "$root" "$out/figures/index.html"
if (( pixels )); then
  cmp "$ref/figures/index.html" "$out/figures/index.html"
  "$py" scripts/plot_judge_ties.py "$root" "$out/figures" --compare "$ref/figures"
else
  "$py" scripts/plot_judge_ties.py "$root" "$out/figures"
fi
printf 'Verified requested outputs in %s\n' "$out"
