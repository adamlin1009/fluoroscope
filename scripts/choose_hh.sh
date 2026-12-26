#!/usr/bin/env bash
# Reconstruct the switch probabilities in a directory without evaluation labels.
set -euo pipefail
cd "$(dirname "$0")/.."
target="${1:?Specify an unused output directory}"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
src=docs/research/audit-transfer/votes
mkdir -p "$scratch/docs/research/reward" "$scratch/packet" "$scratch/scripts"
cp -R docs/research/reward/{votes,selection} "$scratch/docs/research/reward/"
cp scripts/*.py "$scratch/scripts/"
cp "$src/coverage.csv" "$scratch/packet/"
for task in anthropic_harmless anthropic_helpful; do
  mkdir "$scratch/packet/$task"
  for file in pilot_labels pilot_index pilot_votes evaluation_index evaluation_votes; do
    if [[ -f "$src/$task/$file.csv" ]]; then
      cp "$src/$task/$file.csv" "$scratch/packet/$task/"
    fi
  done
done
(
  cd "$scratch"
  test -z "$(find . -name evaluation_labels.csv -print -quit)"
  "$py" -B scripts/hh_policy.py packet policies
)
if [[ -e "$target" ]]; then
  echo "Refusing to overwrite $target" >&2
  exit 1
fi
mkdir -p "$(dirname "$target")"
cp -R "$scratch/policies" "$target"
