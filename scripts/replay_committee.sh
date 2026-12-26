#!/usr/bin/env bash
# Offline archive replay. Give --raw to additionally fetch and verify public sources.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg
mkdir -p figures/research
if [[ -n "${FLUOROSCOPE_AUDIT_DIR:-}" ]]; then
  out="$FLUOROSCOPE_AUDIT_DIR/committee"
  mkdir "$out"
else
  out="$(mktemp -d figures/research/committee.XXXXXXXX)"
fi
printf 'Writing to %s\n' "$out"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
src="docs/research/committee"
case "${1:-}" in
  --raw)
    "$py" scripts/committee_source.py fetch
    "$py" scripts/committee_source.py build --out "$out/votes"
    "$py" scripts/verify_audit_tables.py "$src/votes" "$out/votes"
    "$py" scripts/committee_raw_check.py
    ;;
  "") ;;
  *) echo "usage: $0 [--raw]" >&2; exit 2 ;;
esac
"$py" scripts/replay_committee.py "$out/results"
"$py" scripts/committee_sensitivity.py "$out/results"
"$py" scripts/verify_audit_tables.py --numbers "$src/results" "$out/results"
"$py" scripts/replay_vote_audit.py "$out/results" "$out/audit"
"$py" scripts/verify_audit_tables.py --numbers "$src/audit" "$out/audit"
"$py" scripts/plot_committee.py "$out/results" "$out/audit" "$out/figures"
