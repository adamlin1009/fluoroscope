#!/usr/bin/env bash
# Recompute decision probabilities and estimates on disjoint source groups.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg
mkdir -p figures/research
if [[ -n "${FLUOROSCOPE_AUDIT_DIR:-}" ]]; then
  out="$FLUOROSCOPE_AUDIT_DIR/transfer"
  mkdir "$out"
else
  out="$(mktemp -d figures/research/transfer.XXXXXXXX)"
fi
printf 'Writing to %s\n' "$out"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
src="docs/research/audit-transfer"
case "${1:-}" in
  --raw)
    "$py" -c 'import sys; sys.path.insert(0,"scripts"); import reward_source; reward_source.fetch()'
    "$py" scripts/hh_source.py fetch
    "$py" scripts/hh_source.py build --out "$out/votes"
    "$py" scripts/verify_audit_tables.py "$src/votes" "$out/votes"
    "$py" scripts/hh_lineage.py "$out/provenance"
    "$py" scripts/verify_audit_tables.py --numbers "$src/provenance" "$out/provenance"
    ;;
  "") ;;
  *) echo "usage: $0 [--raw]" >&2; exit 2 ;;
esac
bash scripts/choose_hh.sh "$out/policies"
"$py" scripts/hh_evaluate.py "$out/results"
"$py" scripts/hh_strict.py "$out/strict"
"$py" scripts/hh_compare.py "$out/quality"
mkdir "$out/diagnostics"
if [[ "${1:-}" == --raw ]]; then
  "$py" scripts/hh_length.py --extract "$out"/diagnostics/{length_codes,length}.csv
else
  cp "$src/diagnostics/length_codes.csv" "$out/diagnostics/"
  "$py" scripts/hh_length.py "$out"/diagnostics/{length_codes,length}.csv
fi
"$py" scripts/hh_resample.py "$out/diagnostics/joint.csv"
for name in policies results strict quality diagnostics; do
  "$py" scripts/verify_audit_tables.py --numbers "$src/$name" "$out/$name"
done
"$py" scripts/plot_hh.py "$out" "$out/figures"
