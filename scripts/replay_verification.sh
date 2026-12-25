#!/usr/bin/env bash
# Rebuild the verification results from saved scores. No model or provider needed.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg
mkdir -p figures/research
out="$(mktemp -d figures/research/verification.XXXXXXXX)"
printf 'Writing to %s\n' "$out"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
root=docs/research
"$py" scripts/risk_curve.py "$out/risk"
cmp "$root/risk/results/risk.csv" "$out/risk/risk.csv"
"$py" scripts/risk_placement.py "$out/sensitivity"
cmp "$root/risk/placement.csv" "$out/sensitivity/placement.csv"
"$py" scripts/replay_drafts.py "$out/drafts"
diff -r "$root/drafts/results" "$out/drafts"
"$py" scripts/replay_placement.py "$out/placement"
diff -r "$root/placement/results" "$out/placement"
"$py" scripts/placement_sensitivity.py "$out/sensitivity/ties.csv"
cmp "$root/placement/sensitivity.csv" "$out/sensitivity/ties.csv"
"$py" scripts/reviewer_value.py "$out/sensitivity/value.csv"
cmp "$root/placement/value.csv" "$out/sensitivity/value.csv"
"$py" scripts/placement_calibration.py "$out/sensitivity"
for table in calibration transfer; do
    cmp "$root/placement/$table.csv" "$out/sensitivity/$table.csv"
done
"$py" scripts/transfer_uncertainty.py "$out/sensitivity/uncertainty.csv"
cmp "$root/placement/uncertainty.csv" "$out/sensitivity/uncertainty.csv"
"$py" scripts/plot_placement.py "$out/placement/effects.csv" "$out/figures"
"$py" scripts/plot_reviewer_decisions.py "$out/sensitivity/uncertainty.csv" "$out/figures"
printf 'Published tables match. Figures are in %s/risk and %s/figures\n' "$out" "$out"
