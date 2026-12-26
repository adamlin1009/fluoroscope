#!/usr/bin/env bash
# Recompute decision probabilities and estimates on disjoint source groups.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg
mkdir -p figures/research
if [[ -n "${FLUOROSCOPE_AUDIT_DIR:-}" ]]; then
  out="$FLUOROSCOPE_AUDIT_DIR/dissent"
  mkdir "$out"
else
  out="$(mktemp -d figures/research/dissent.XXXXXXXX)"
fi
printf 'Writing to %s\n' "$out"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
src="docs/research/dissent"
case "${1:-}" in
  --raw)
    "$py" -c 'import sys; sys.path.insert(0,"scripts"); import reward_source; reward_source.fetch()'
    "$py" scripts/hh_source.py fetch
    "$py" scripts/dissent_source.py fetch
    "$py" scripts/dissent_source.py build --out "$out/votes"
    "$py" scripts/verify_audit_tables.py "$src/votes" "$out/votes"
    "$py" scripts/dissent_raw_check.py "$out/provenance"
    "$py" scripts/verify_audit_tables.py --numbers "$src/provenance" "$out/provenance"
    ;;
  "") ;;
  *) echo "usage: $0 [--raw]" >&2; exit 2 ;;
esac
bash scripts/choose_dissent.sh "$out/decisions"
"$py" scripts/verify_audit_tables.py --numbers "$src/decisions" "$out/decisions"
"$py" scripts/dissent_evaluate.py "$out/results"
mkdir "$out/checks"
"$py" scripts/dissent_resample.py "$out/checks/joint.csv"
"$py" scripts/dissent_checks.py "$out/checks"
for name in results checks; do
  "$py" scripts/verify_audit_tables.py --numbers "$src/$name" "$out/$name"
done
"$py" scripts/plot_dissent.py "$out" "$out/figures"
