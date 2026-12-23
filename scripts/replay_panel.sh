#!/usr/bin/env bash
# Verify public development summaries, then draw the corresponding figures.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --from-scores ) ]]; then
    echo "usage: bash scripts/replay_panel.sh [--from-scores]" >&2
    exit 2
fi
umask 077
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
evidence="$root/evidence/results"

# Optional recovery check. Only read restored development records and write new files.
if [[ ${1:-} == --from-scores ]]; then
    raw="$tables/rebuilt"
    pin_for() {
        awk -F, -v id="$1-v1" '$1 == id { print $7; n++ } END { exit (n != 1) }' "$root/panel.csv"
    }
    for study in crossover wording order ensemble transfer reversal evidence; do
        plan="artifacts/reviewer/$study-v1/plan.json"
        pin=$(pin_for "$study")
        if [[ ! -f "$plan" ]] || ! printf '%s  %s\n' "$pin" "$plan" | shasum -a 256 -c -; then
            echo "Missing or mismatched restored plan: $plan" >&2
            exit 1
        fi
    done
    "$py" scripts/report_crossover.py artifacts/reviewer/crossover-v1 "$raw/crossover/results"
    "$py" scripts/check_run_positions.py "$raw/crossover/run-positions.csv" --pin "$(pin_for crossover)"
    for study in wording order ensemble transfer reversal evidence; do
        "$py" scripts/wording.py --study "$study-v1" analyze --pin "$(pin_for "$study")" --out "$raw/$study/results"
    done
    "$py" scripts/order_diagnostics.py --pin "$(pin_for order)" "$tables/diagnostics"
    cp "$tables/diagnostics/"*.csv "$raw/order/"
    "$py" scripts/order_supplement.py "$raw/order/results/tables.csv" "$raw/order/supplement.csv"
    e="$raw/ensemble/results"
    "$py" scripts/ensemble_crossover.py --pin "$(pin_for ensemble)" "$e/paired"
    "$py" scripts/ensemble_precision.py --pin "$(pin_for ensemble)" "$e/precision.csv"
    "$py" -I -S scripts/ensemble_decision.py "$e/effects.csv" > "$e/decision.csv"
    "$py" -S scripts/compare_crossover.py "$raw/crossover/results/tables.csv" "$e/paired/tables.csv" "$e/paired/change.csv"
    "$py" scripts/reversal_scale.py "$raw/reversal/results" --pin "$(pin_for reversal)"
    "$py" scripts/reversal_location.py "$raw/reversal/results" --pin "$(pin_for reversal)"
    "$py" -I -S - "$root" "$raw" <<'PY'
import sys
from pathlib import Path

public, rebuilt = map(Path, sys.argv[1:])
studies = ("crossover", "wording", "order", "ensemble", "transfer", "reversal", "evidence")
expected = {p.relative_to(public) for name in studies for p in (public / name).rglob("*.csv")}
actual = {p.relative_to(rebuilt) for p in rebuilt.rglob("*.csv")}
if actual != expected:
    raise SystemExit(f"CSV inventory differs: {sorted(actual ^ expected)}")
for path in sorted(expected):
    if (public / path).read_bytes() != (rebuilt / path).read_bytes():
        raise SystemExit(f"Recomputed CSV differs: {path}")
print(f"All {len(expected)} public study CSVs agree byte for byte with the saved-score replay.")
PY
fi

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
"$py" -I -S scripts/replay_crossover.py --averaged "$ensemble/paired/tables.csv" "$ensemble/paired/effects.csv"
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
"$py" scripts/evidence_report.py "$evidence"
"$py" -I -S scripts/evidence_details.py "$evidence/pairs.csv" > "$tables/evidence-details.txt"
"$py" scripts/plot_evidence.py "$evidence" --out "$out/evidence"
echo "Verified compact estimates and rendered eight PDF/PNG pairs. Raw inference is outside this check."
