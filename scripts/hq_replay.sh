#!/usr/bin/env bash
# Development records only. No inference or network access.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg UV_OFFLINE=1
mkdir -p artifacts/hq/replays
run=$(mktemp -d "artifacts/hq/replays/$(date -u +%Y%m%dT%H%M%SZ).XXXXXXXX")
figures="figures/hq/$(basename "$run")"
echo "Tables in $run and figures in $figures"
echo "HQ_PROGRESS 0/9 Raw development audit"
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
echo "HQ_PROGRESS 1/9 Replaying R3"
replay cues cue_analysis
echo "HQ_PROGRESS 2/9 Replaying R4"
replay placebo placebo_analysis
uv run --locked --no-sync python -B -S scripts/audit_placebo_influence.py > "$run/influence.csv"
cmp docs/research/placebo/influence.csv "$run/influence.csv"
echo "HQ_PROGRESS 3/9 Replaying R5"
replication=docs/research/replication
archive=artifacts/reviewer/qwen3-8b-crossed-22-33
uv run --locked --no-sync python -B -S scripts/check_publication.py "$replication" --archive "$archive"
if [[ -f "$archive/record.json" && -f "$pilot/record.json" ]]; then
    uv run --locked --no-sync python -B -S scripts/verify_replication.py "$archive"
else
    echo "R5 private inputs unavailable. Checking compact tables only."
fi
uv run --locked --no-sync python -m fluoroscope.replication replay "$replication" --out "$run/replication"
uv run --locked --no-sync python -B -S scripts/check_neutral_shift.py "$replication" "$run/replication/neutral_shift.csv"
for file in effects.csv metrics.csv checks.json sensitivity.csv neutral_shift.csv; do
    cmp "$replication/$file" "$run/replication/$file"
done
uv run --locked --no-sync python -m fluoroscope.plotting.replication "$replication" --out "$figures/replication"
echo "HQ_PROGRESS 4/9 Replaying R6"
roles=docs/research/roles
raw=artifacts/reviewer/qwen3-8b-roles-22-33
uv run --locked --no-sync python -B -S scripts/check_publication.py "$roles" --archive "$raw"
if [[ -f "$raw/record.json" && -f "$archive/record.json" ]]; then
    uv run --locked --no-sync python -B -S scripts/audit_roles.py "$raw" --tables "$roles/tables.csv" --direct "$roles/comprehension.csv" > "$run/roles-audit.csv"
    cmp "$roles/audit.csv" "$run/roles-audit.csv"
else
    echo "R6 private inputs unavailable. Checking compact tables only."
fi
uv run --locked --no-sync python -m fluoroscope.role_analysis --source "$roles" --out "$run/roles"
for file in effects.csv metrics.csv checks.json sensitivity.csv comprehension_counts.csv exploratory_letters.csv; do
    cmp "$roles/$file" "$run/roles/$file"
done
uv run --locked --no-sync python -B -S scripts/check_role_neutrals.py > "$run/roles/neutral_replay.csv"
uv run --locked --no-sync python scripts/check_role_ties.py > "$run/roles/tie_intervals.csv"
for file in neutral_replay.csv tie_intervals.csv; do
    cmp "$roles/$file" "$run/roles/$file"
done
uv run --locked --no-sync python -m fluoroscope.plotting.roles "$roles" --out "$figures/roles"
uv run --locked --no-sync python -m fluoroscope.score_scale --source "$roles" --out "$run/scale/estimates.csv"
cmp docs/research/scale/estimates.csv "$run/scale/estimates.csv"
echo "HQ_PROGRESS 5/9 Replaying R7"
mirror=docs/research/relabel
swap=artifacts/reviewer/qwen3-8b-relabel-22-33
uv run --locked --no-sync python -B -S scripts/check_publication.py "$mirror" --archive "$swap"
if [[ -f "$swap/record.json" && -f "$raw/record.json" && -f "$archive/record.json" ]]; then
    uv run --locked --no-sync python -B -S scripts/audit_relabel.py "$swap" --tables "$mirror/tables.csv" > "$run/relabel-audit.csv"
    cmp "$mirror/audit.csv" "$run/relabel-audit.csv"
else
    echo "R7 private inputs unavailable. Checking compact tables only."
fi
uv run --locked --no-sync python -m fluoroscope.relabel_analysis --original "$roles" --source "$mirror" --out "$run/relabel"
for file in effects.csv metrics.csv checks.json sensitivity.csv paired.csv; do
    cmp "$mirror/$file" "$run/relabel/$file"
done
uv run --locked --no-sync python -B -S scripts/check_relabel_intervals.py "$roles/tables.csv" "$mirror/tables.csv" "$run/relabel/effects.csv"
uv run --locked --no-sync python -m fluoroscope.plotting.relabel "$mirror" --out "$figures/relabel"
uv run --locked --no-sync python -B -S scripts/check_comparison_floor.py > "$run/pilot_floor.csv"
cmp docs/research/comparison/pilot_floor.csv "$run/pilot_floor.csv"
echo "HQ_PROGRESS 6/9 Replaying R8"
printed=docs/research/printed
r8=artifacts/reviewer/qwen3-8b-printed-22-33
uv run --locked --no-sync python -B -S scripts/check_publication.py "$printed" --archive "$r8"
if [[ -f "$r8/record.json" && -f "$archive/record.json" ]]; then
    uv run --locked --no-sync python -B -S scripts/audit_printed.py "$r8" > "$run/printed-audit.csv"
    cmp "$printed/audit.csv" "$run/printed-audit.csv"
else
    echo "R8 private inputs unavailable. Checking compact tables only."
fi
uv run --locked --no-sync python scripts/printed_analysis.py "$printed" --out "$run/printed"
for file in effects.csv metrics.csv sensitivity.csv names.csv floor.csv; do
    cmp "$printed/$file" "$run/printed/$file"
done
uv run --locked --no-sync python scripts/plot_printed.py "$run/printed" --out "$figures/printed"
echo "HQ_PROGRESS 7/9 Replaying R9"
polarity=docs/research/polarity
r9=artifacts/reviewer/qwen3-8b-polarity-22-33
uv run --locked --no-sync python -B -S scripts/check_publication.py "$polarity" --archive "$r9"
if [[ -f "$r9/record.json" && -f "$r8/record.json" && -f "$archive/record.json" ]]; then
    uv run --locked --no-sync python -B -S scripts/audit_polarity.py "$r9" > "$run/polarity-audit.csv"
    cmp "$polarity/audit.csv" "$run/polarity-audit.csv"
else
    echo "R9 private inputs unavailable. Checking compact tables only."
fi
uv run --locked --no-sync python scripts/polarity_analysis.py "$polarity" --out "$run/polarity"
for file in effects.csv metrics.csv sensitivity.csv names.csv floor.csv; do
    cmp "$polarity/$file" "$run/polarity/$file"
done
uv run --locked --no-sync python scripts/plot_polarity.py "$run/polarity" --out "$figures/polarity"
echo "HQ_PROGRESS 8/9 Replaying matched tag pilot"
tag=docs/research/tag-transfer
raw_tag=artifacts/reviewer/qwen3-8b-matched-tag-11
uv run --locked --no-sync python -B -S scripts/check_publication.py "$tag" --archive "$raw_tag"
if [[ -f "$raw_tag/record.json" ]]; then
    uv run --locked --no-sync python -B -S scripts/audit_tag_transfer.py "$raw_tag" > "$run/tag-audit.csv"
    cmp "$tag/audit.csv" "$run/tag-audit.csv"
else
    echo "Matched tag private inputs unavailable. Checking compact tables only."
fi
uv run --locked --no-sync python scripts/tag_analysis.py "$tag/tables.csv" --out "$run/tag-transfer"
for file in effects.csv metrics.csv; do
    cmp "$tag/$file" "$run/tag-transfer/$file"
done
uv run --locked --no-sync python scripts/plot_tag_transfer.py "$run/tag-transfer" --out "$figures/tag-transfer"
echo "HQ_PROGRESS 9/9 Compact outputs verified"
