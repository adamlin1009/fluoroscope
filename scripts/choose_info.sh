#!/usr/bin/env bash
# Every prior mapping is fixed. Only the pilot split enters the new fit.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:?Provide a new decision directory}"
files="${2:?Provide a new draw directory}"
if [[ -e "$out" || -e "$files" || "$out" == "$files" ]]; then
  echo "Use two separate new directories" >&2
  exit 1
fi
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
mkdir -p "$scratch/pilot/prior" "$scratch/scripts"
cp scripts/{info_math,info_fit,committee_source,mono_rules,mono_query}.py "$scratch/scripts/"
cp docs/research/local-information/votes/pilot_{index,votes,labels}.csv "$scratch/pilot/"
cp docs/research/local-information/prior/{actions,order}.csv "$scratch/pilot/prior/"
(
  cd "$scratch"
  test -z "$(find . -name '*evaluation*' -print -quit)"
  "$py" -B scripts/info_fit.py pilot decisions draws
)
mkdir -p "$(dirname "$out")" "$(dirname "$files")"
mv "$scratch/decisions" "$out"
mv "$scratch/draws" "$files"
