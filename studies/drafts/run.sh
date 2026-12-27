#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
D=studies/drafts
A=artifacts/reviewer/drafts
export UV_PROJECT_ENVIRONMENT="$PWD/$A/venv"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
mkdir -p "$A/runtime"
py="$UV_PROJECT_ENVIRONMENT/bin/python"
cmd="${1:-help}"
case "$cmd" in
  setup)
    uv sync --project "$D" --locked --python 3.12
    HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=150 "$py" "$D/weights.py" --fetch
    "$py" "$D/sources.py" --fetch
    HF_HUB_OFFLINE=1 "$py" "$D/audit_inputs.py"
    ;;
  verify)
    export HF_HUB_OFFLINE=1
    "$py" "$D/reference/fluoroscope_drafts.py" --self-test
    (cd "$D" && "$py" -m pytest -q tests)
    "$py" "$D/seal.py"
    ;;
  tiny|rest|pooled)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    /usr/bin/caffeinate -i "$py" -u "$D/pilot.py" "$cmd"
    ;;
  plan|choose)
    export HF_HUB_OFFLINE=1
    "$py" "$D/size_and_choose.py" "$cmd"
    ;;
  replay)
    export HF_HUB_OFFLINE=1
    "$py" "$D/seal.py"
    "$py" "$D/replay.py"
    ;;
  *) echo "Use setup, verify, tiny, rest, plan, choose, pooled, or replay." >&2; exit 2;;
esac
