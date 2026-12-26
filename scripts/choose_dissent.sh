#!/usr/bin/env bash
# The first stage sees no labels. The second stage sees pilot labels only.
set -euo pipefail
cd "$(dirname "$0")/.."
target="${1:?Specify an unused output directory}"
stage="${2:-both}"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
declare -a tasks=(summarize anthropic_harmless anthropic_helpful)
source_dir() {
  if [[ "$1" == summarize ]]; then
    echo docs/research/dissent/votes
  else
    echo "docs/research/audit-transfer/votes/$1"
  fi
}
mkdir -p "$scratch/scripts" "$scratch/packet"
cp scripts/*.py "$scratch/scripts/"
cp docs/research/reward/selection/rank.csv "$scratch/packet/"
for task in "${tasks[@]}"; do
  mkdir "$scratch/packet/$task"
  cp "$(source_dir "$task")"/{pilot_index,pilot_votes}.csv "$scratch/packet/$task/"
done
if [[ "$stage" == both || "$stage" == allocate ]]; then
  if [[ -e "$target" ]]; then
    echo "Refusing to overwrite $target" >&2
    exit 1
  fi
  mkdir -p "$target"
  (
    cd "$scratch"
    test -z "$(find packet -name '*labels*' -print -quit)"
    "$py" -B scripts/dissent_allocate.py packet allocations.csv
  )
  cp "$scratch/allocations.csv" "$target/"
fi
if [[ "$stage" == both || "$stage" == fit ]]; then
  test ! -e "$target/choices.csv"
  cp "$target/allocations.csv" "$scratch/packet/"
  for task in "${tasks[@]}"; do
    cp "$(source_dir "$task")/pilot_labels.csv" "$scratch/packet/$task/"
  done
  (
    cd "$scratch"
    test -z "$(find packet -name 'evaluation*' -print -quit)"
    "$py" -B scripts/dissent_fit.py packet choices.csv
  )
  cp "$scratch/choices.csv" "$target/"
elif [[ "$stage" != allocate ]]; then
  echo 'Expected both, allocate or fit' >&2
  exit 2
fi
