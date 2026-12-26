#!/usr/bin/env bash
# Rebuild the safety comparison and its 25-draw audit in the original order.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg
mkdir -p figures/research
if [[ -n "${FLUOROSCOPE_AUDIT_DIR:-}" ]]; then
  out="$FLUOROSCOPE_AUDIT_DIR/reward"
  mkdir "$out"
else
  out="$(mktemp -d figures/research/reward.XXXXXXXX)"
fi
printf 'Writing to %s\n' "$out"
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
src="docs/research/reward"
case "${1:-}" in
  --raw)
    "$py" scripts/reward_source.py fetch
    "$py" scripts/reward_source.py build --out "$out/votes"
    "$py" scripts/verify_audit_tables.py "$src/votes" "$out/votes"
    ;;
  "") ;;
  *) echo "usage: $0 [--raw]" >&2; exit 2 ;;
esac
mkdir "$out/without_answers" "$out/sample"
cp "$src"/votes/{safety_index,safety_votes,ranking_index,ranking_votes,ranking_labels}.csv "$out/without_answers/"
"$py" scripts/select_reward.py "$out/without_answers" "$out/selection"
"$py" scripts/verify_audit_tables.py --numbers "$src/selection" "$out/selection"
"$py" scripts/score_reward_sample.py filter "$out/selection" "$src/votes/safety_labels.csv" "$out/sample/requested.csv"
"$py" scripts/score_reward_sample.py score "$out/selection" "$out/sample/requested.csv" "$out/sample/audit.csv"
"$py" scripts/verify_audit_tables.py --numbers "$src/sample" "$out/sample"
"$py" scripts/replay_reward.py "$out/results"
"$py" scripts/reward_fixed.py "$out/fixed"
for f in results fixed; do
  "$py" scripts/verify_audit_tables.py --numbers "$src/$f" "$out/$f"
done
if [[ "${1:-}" == --raw ]]; then
  "$py" scripts/reward_raw_check.py --raw "$out/coverage"
else
  "$py" scripts/reward_raw_check.py "$out/coverage"
  cp "$src"/coverage/{correctness,mismatches}.csv "$out/coverage/"
fi
"$py" scripts/verify_audit_tables.py --numbers "$src/coverage" "$out/coverage"
"$py" scripts/plot_reward.py "$out" "$out/figures"
