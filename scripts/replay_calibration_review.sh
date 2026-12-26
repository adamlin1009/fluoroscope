#!/usr/bin/env bash
# Check exploratory reviewer objections against the stored calibration judgments.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# )); then echo "usage: $0" >&2; exit 2; fi
export HF_HUB_OFFLINE=1
mkdir -p figures/research
out=$(mktemp -d figures/research/calibration-review.XXXXXXXX)
printf "Writing to %s\n" "$out"
py=$(uv run --locked python -c 'import sys;print(sys.executable)')
"$py" scripts/calibration_review.py "$out/fits"
"$py" scripts/calibration_review_gap.py "$out/gap"
for dir in fits gap; do
  "$py" scripts/verify_audit_tables.py --numbers "docs/research/reviews/calibration/$dir" "$out/$dir"
done
printf 'Verified calibration review in %s\n' "$out"
