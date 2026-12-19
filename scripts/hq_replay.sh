#!/usr/bin/env bash
# Development records only. No inference or network access.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg UV_OFFLINE=1
mkdir -p artifacts/hq/replays
run=$(mktemp -d "artifacts/hq/replays/$(date -u +%Y%m%dT%H%M%SZ).XXXXXXXX")
figures="figures/hq/$(basename "$run")"
echo "Tables in $run and figures in $figures"
echo "HQ_PROGRESS 0/3 Raw development audit"
pilot=artifacts/reviewer/qwen3-8b-difficulty-11
cues=artifacts/reviewer/qwen3-8b-cues-11
placebo=artifacts/reviewer/qwen3-8b-placebo-11
if [[ -d "$pilot" && -d "$cues" && -d "$placebo" ]]; then
    uv run --locked --no-sync python -B -S scripts/audit_placebo.py "$pilot" "$cues" "$placebo"
else
    echo "Private source files unavailable. Skipping raw audit and checking compact tables only."
fi
replay() {
    local study=$1 module=$2
    uv run --locked --no-sync python -m "fluoroscope.$module" "docs/research/$study" \
        --out "$run/$study" --figures "$figures/$study"
    for file in effects.csv metrics.csv checks.json sensitivity.csv; do
        cmp "docs/research/$study/$file" "$run/$study/$file"
    done
    echo "Matched $study effects, counts, checks and tie sensitivity"
}
echo "HQ_PROGRESS 1/3 Replaying R3"
replay cues cue_analysis
echo "HQ_PROGRESS 2/3 Replaying R4"
replay placebo placebo_analysis
uv run --locked --no-sync python -B -S scripts/audit_placebo_influence.py > "$run/influence.csv"
cmp docs/research/placebo/influence.csv "$run/influence.csv"
echo "HQ_PROGRESS 3/3 Compact outputs verified"
