#!/usr/bin/env bash
# Fit on pilot files only, without downstream metadata, test votes or evaluation labels.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# != 1 )) || [[ -e "$1" ]]; then
  echo 'usage: bash scripts/choose_judge_ties.sh NEW_DIRECTORY' >&2
  exit 2
fi
out="$1"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
mkdir -p "$scratch/scripts" "$scratch/pilot/"{rb2,shp}
cp scripts/{committee_source,mono_fit,mono_rules,mono_source,hh_source,dissent_source,reward_source,info_math,info_fit,mono_query,judge_ties}.py "$scratch/scripts/"
cp docs/research/monotone/votes/pilot_{index,labels,votes}.csv "$scratch/pilot/rb2/"
cp docs/research/local-information/votes/pilot_{index,labels,votes}.csv "$scratch/pilot/shp/"
cp docs/research/local-information/prior/order.csv "$scratch/pilot/shp/"
(
  cd "$scratch"
  test -z "$(find . -name '*evaluation*' -print -quit)"
  "$py" -B scripts/judge_ties.py pilot fitted
)
mkdir -p "$(dirname "$out")"
mv "$scratch/fitted" "$out"
