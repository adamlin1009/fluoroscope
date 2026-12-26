#!/usr/bin/env bash
# Public archive reproduction. No API keys, LLM inference or model weights.
set -euo pipefail
cd "$(dirname "$0")/.."

export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export FLUOROSCOPE_COMMIT
FLUOROSCOPE_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unpacked)"
study=docs/research/judgefolio
cache=artifacts/reviewer/judgefolio

module() {
    local command="$1"
    shift
    uv run --locked python -m "fluoroscope.judgefolio.$command" "$@"
}

render() {
    module tables "$1" "$2/tables.md"
    module figures "$1" "$2/figures"
}

case "${1:-}" in
    train|test)
        part="$1"
        work="${2:-$cache/replay-$part}"
        if [[ -e "$work" ]]; then
            echo "Preserving $work. Supply a fresh output path to reproduce." >&2
            exit 1
        fi
        if [[ "$part" == test ]]; then
            shasum -a 256 -c "$study/frozen.sha256"
        fi
        mkdir -p "$work"
        mkdir "$work/raw" "$work/tables"
        module release "$part" --fetch
        for stage in point fixed refit; do
            module runner "$part" "$stage" "$work/raw"
        done
        module report "$part" "$work/raw" "$work/tables"
        module recount "$part" "$work/raw" "$work/tables/recount.csv"
        module audit "$part" "$work/tables" --data "$work/raw"
        if [[ "$part" == train ]]; then
            module planning "$work/raw" "$work/tables"
        fi
        render "$work/tables" "$work/tables"
        echo "Verified outputs in $work/tables"
        ;;
    figures)
        from="${2:-$study/results}"
        output="${3:-$from}"
        render "$from" "$output"
        ;;
    check)
        shasum -a 256 -c "$study/frozen.sha256"
        module audit train "$study/training"
        module audit test "$study/results"
        ;;
    *)
        echo "Usage: bash scripts/judgefolio.sh {train|test} [new-directory]" >&2
        echo "       bash scripts/judgefolio.sh figures [tables-directory [output]]" >&2
        echo "       bash scripts/judgefolio.sh check" >&2
        exit 2
        ;;
esac
