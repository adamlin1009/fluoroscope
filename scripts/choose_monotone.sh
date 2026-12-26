#!/usr/bin/env bash
# Fit policies solely from pilot votes and reference directions.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:?Provide a new decision directory}"
raw="${2:?Provide a new mask directory}"
if [[ -e "$out" || -e "$raw" ]]; then
  echo "Refusing to overwrite existing directories" >&2
  exit 1
fi
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
mkdir -p "$scratch/packet" "$scratch/scripts"
cp scripts/{committee_source,mono_fit,mono_rules,mono_source,hh_source,dissent_source,reward_source}.py "$scratch/scripts/"
cp docs/research/monotone/votes/pilot_{index,labels,votes}.csv "$scratch/packet/"
(
 cd "$scratch"
 test -z "$(find . -name '*evaluation*' -print -quit)"
 "$py" -B scripts/mono_fit.py packet decisions masks
)
mkdir -p "$(dirname "$out")" "$(dirname "$raw")"
mv "$scratch/decisions" "$out"
mv "$scratch/masks" "$raw"
