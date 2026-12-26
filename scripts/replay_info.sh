#!/usr/bin/env bash
# Run alone with checked-in precursors or after the other five replays.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--raw" ) ]]; then
  echo "usage: $0 [--raw]" >&2
  exit 2
fi
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg
mkdir -p figures/research
rb2=docs/research/monotone
if [[ -n "${FLUOROSCOPE_AUDIT_DIR:-}" ]]; then
  out="$FLUOROSCOPE_AUDIT_DIR/local-information"
  mkdir "$out"
  rb2="$FLUOROSCOPE_AUDIT_DIR/monotone"
else
  out="$(mktemp -d figures/research/local-information.XXXXXXXX)"
fi
printf 'Writing to %s\n' "$out"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
src="docs/research/local-information"
check() {
  "$py" scripts/verify_audit_tables.py "${@:2}" "$src/$1" "$out/$1"
}

if [[ "${1:-}" == "--raw" ]]; then
  "$py" -c 'import sys; sys.path.insert(0,"scripts"); import reward_source; reward_source.fetch()'
  "$py" scripts/hh_source.py fetch
  "$py" scripts/dissent_source.py fetch
  "$py" scripts/mono_source.py fetch
  "$py" scripts/info_source.py fetch
  "$py" scripts/info_source.py build --out "$out/votes"
  check votes
fi

"$py" scripts/info_theory.py
"$py" scripts/info_prior.py "$out/prior"
check prior --numbers
bash scripts/choose_info.sh "$out/decisions" "$out/draws"
check decisions --numbers
"$py" scripts/info_evaluate.py "$out/draws" "$out/results"
check results --numbers
"$py" scripts/info_joint.py "$out/sensitivity"
check sensitivity --numbers
if [[ "${1:-}" == "--raw" ]]; then
  "$py" scripts/info_raw_check.py "$out/draws" "$out/provenance"
  check provenance --numbers
fi
"$py" scripts/plot_info.py "$out" "$out/figures" --rb2-root "$rb2"

"$py" scripts/info_examples.py "$out/figures/examples.html"
cmp "$src/figures/examples.html" "$out/figures/examples.html"
echo "Verified offline mathematical examples"
