#!/usr/bin/env bash
# The full study can be rebuilt from compact packets and pilot-only fitting.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--raw" ) ]]; then
  echo "usage: $0 [--raw]" >&2
  exit 2
fi
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg
mkdir -p figures/research
if [[ -n "${FLUOROSCOPE_AUDIT_DIR:-}" ]]; then
  out="$FLUOROSCOPE_AUDIT_DIR/monotone"
  mkdir "$out"
else
  out="$(mktemp -d figures/research/monotone.XXXXXXXX)"
fi
printf 'Writing to %s\n' "$out"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
src="docs/research/monotone"
check() {
  "$py" scripts/verify_audit_tables.py "${@:2}" "$src/$1" "$out/$1"
}
if [[ "${1:-}" == "--raw" ]]; then
  "$py" -c 'import sys; sys.path.insert(0,"scripts"); import reward_source; reward_source.fetch()'
  "$py" scripts/hh_source.py fetch
  "$py" scripts/dissent_source.py fetch
  "$py" scripts/mono_source.py fetch
  "$py" scripts/mono_source.py build --out "$out/votes"
  check votes
fi

bash scripts/choose_monotone.sh "$out/decisions" "$out/masks"
check decisions
"$py" scripts/mono_evaluate.py "$out/masks" "$out/results"
check results --numbers
"$py" scripts/mono_tournament.py "$out/masks" "$out/tournament"
check tournament --numbers
"$py" scripts/mono_joint.py "$out/sensitivity"
check sensitivity --numbers
for step in cost support limits; do
  "$py" "scripts/mono_${step}.py" "$out/masks" "$out/$step"
  check "$step" --numbers
done
if [[ "${1:-}" == "--raw" ]]; then
  "$py" scripts/mono_raw_check.py "$out/masks" "$out/provenance"
  check provenance --numbers
fi
"$py" scripts/plot_monotone.py "$out" "$out/figures"
"$py" scripts/mono_viewer.py "$out" "$out/masks" "$out/figures/explorer.html"
cmp "$src/figures/explorer.html" "$out/figures/explorer.html"
echo "Verified offline vote explorer"
