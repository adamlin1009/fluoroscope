#!/usr/bin/env bash
# Default requires the committed, text-free inputs and a synced environment.
# --raw additionally obtains and parses the pinned public archives.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--raw" ) ]]; then
  echo "usage: $0 [--raw]" >&2
  exit 2
fi
mkdir -p figures/research
FLUOROSCOPE_AUDIT_DIR="$(mktemp -d figures/research/audits.XXXXXXXX)"
export FLUOROSCOPE_AUDIT_DIR
for name in committee reward hh dissent monotone info; do
  bash "scripts/replay_$name.sh" "$@"
done
uv run --locked python scripts/check_audit_figures.py "$FLUOROSCOPE_AUDIT_DIR"
printf 'Rebuilt and verified the six audit studies under %s\n' "$FLUOROSCOPE_AUDIT_DIR"
