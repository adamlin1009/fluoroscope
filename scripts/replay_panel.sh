#!/usr/bin/env bash
# Verify public development summaries, then draw the corresponding figures.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg
mkdir -p figures/research artifacts/reviewer
out=$(mktemp -d figures/research/panel.XXXXXXXX)
tables="artifacts/reviewer/$(basename "$out")"
mkdir "$tables"
echo "Figures in $out and derived tables in $tables"
py=$(uv run --locked python -c 'import sys; print(sys.executable)')
root=docs/research
cross="$root/crossover/results"
word="$root/wording/results"
order="$root/order/results"
ensemble="$root/ensemble/results"
transfer="$root/transfer/results"
reversal="$root/reversal/results"
"$py" -I -S scripts/replay_crossover.py "$cross/tables.csv" "$cross/effects.csv"
"$py" -I -S scripts/audit_wording.py "$word"
"$py" -I -S scripts/audit_order.py "$order"
"$py" -I -S scripts/check_compact_extras.py
"$py" scripts/order_supplement.py "$order/tables.csv" "$tables/supplement.csv"
cmp "$root/order/supplement.csv" "$tables/supplement.csv"
"$py" -I -S scripts/audit_ensemble.py "$ensemble"
"$py" -I -S scripts/ensemble_decision.py > "$tables/decision.csv"
cmp "$ensemble/decision.csv" "$tables/decision.csv"
cat "$tables/decision.csv"
"$py" -I -S scripts/replay_crossover.py "$ensemble/paired/tables.csv" "$ensemble/paired/effects.csv"
"$py" -S scripts/compare_crossover.py "$cross/tables.csv" "$ensemble/paired/tables.csv" "$tables/change.csv"
cmp "$ensemble/paired/change.csv" "$tables/change.csv"
"$py" -I -S scripts/audit_transfer.py "$transfer"
"$py" -S scripts/transfer_report.py "$transfer"
"$py" -I -S scripts/audit_reversal.py "$reversal"
"$py" -S scripts/reversal_report.py "$reversal"
"$py" scripts/reversal_scale.py "$tables/reversal"
cmp "$reversal/scale.csv" "$tables/reversal/scale.csv"
"$py" scripts/reversal_location.py "$tables/reversal"
cmp "$reversal/location.csv" "$tables/reversal/location.csv"
"$py" scripts/plot_crossover.py "$cross/effects.csv" "$out/crossover"
"$py" scripts/plot_wording.py "$word/effects.csv" "$out/wording"
"$py" scripts/plot_order.py "$order/effects.csv" "$out/order"
"$py" scripts/plot_ensemble.py "$ensemble/effects.csv" "$out/ensemble"
"$py" scripts/plot_transfer.py "$transfer/effects.csv" "$out/transfer"
"$py" scripts/plot_reversal.py "$reversal/effects.csv" "$out/reversal"
"$py" scripts/plot_location.py "$tables/reversal/location.csv" "$out/reversal"
echo "Verified compact estimates and rendered seven PDF/PNG pairs. Raw inference is outside this check."
