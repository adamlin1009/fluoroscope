#!/usr/bin/env bash
# Only for a freshly unpacked source package. No fitted results are shipped.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f SOURCE_ONLY.sha256 || -d .git || $# -gt 1 || ( $# -eq 1 && "$1" != "--math-only" ) ]]; then
  echo "Use bash scripts/review_from_source.sh [--math-only] in a fresh extracted review package." >&2
  exit 2
fi
export MPLBACKEND=Agg HF_HUB_OFFLINE=1 UV_LOCKED=1
py="$(uv run --locked python -c 'import sys; print(sys.executable)')"
"$py" scripts/check_review_outputs.py sources
"$py" -m pytest -q tests
"$py" scripts/info_theory.py
if [[ "${1:-}" == "--math-only" ]]; then
  exit 0
fi
base=docs/research
rb="$base/monotone"
shp="$base/local-information"
if [[ -e "$base/reward/votes" || -e "$rb/votes" || -e "$shp/votes" ]]; then
  echo "Refusing to replace earlier results. Unpack again to a new directory." >&2
  exit 1
fi
echo "Checking public archives. The initial run downloads about 2.20 GB of data."
"$py" scripts/reward_source.py fetch
"$py" scripts/hh_source.py fetch
"$py" scripts/dissent_source.py fetch
"$py" scripts/info_source.py fetch
"$py" scripts/reward_source.py build --out "$base/reward/votes"
"$py" scripts/select_reward.py "$base/reward/votes" "$base/reward/selection"
"$py" scripts/mono_source.py fetch
"$py" scripts/hh_source.py build --out "$base/audit-transfer/votes"
"$py" scripts/dissent_source.py build --out "$base/dissent/votes"
echo "Reconstructing RewardBench 2"
"$py" scripts/mono_source.py build --out "$rb/votes"
bash scripts/choose_monotone.sh "$rb/decisions" "$rb/masks"
"$py" scripts/mono_evaluate.py "$rb/masks" "$rb/results"
"$py" scripts/mono_tournament.py "$rb/masks" "$rb/tournament"
"$py" scripts/mono_joint.py "$rb/sensitivity"
for step in cost support limits; do
  "$py" "scripts/mono_$step.py" "$rb/masks" "$rb/$step"
done
"$py" scripts/mono_raw_check.py "$rb/masks" "$rb/provenance"
"$py" scripts/plot_monotone.py "$rb" "$rb/figures"
"$py" scripts/mono_viewer.py "$rb" "$rb/masks" "$rb/figures/explorer.html"
echo "Reconstructing Stanford Human Preferences"
"$py" scripts/info_prior.py "$shp/prior"
"$py" scripts/info_source.py build --out "$shp/votes"
bash scripts/choose_info.sh "$shp/decisions" "$shp/draws"
"$py" scripts/info_evaluate.py "$shp/draws" "$shp/results"
"$py" scripts/info_joint.py "$shp/sensitivity"
"$py" scripts/info_raw_check.py "$shp/draws" "$shp/provenance"
"$py" scripts/plot_info.py "$shp" "$shp/figures"
"$py" scripts/check_review_outputs.py results
