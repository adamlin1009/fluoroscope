#!/usr/bin/env bash
# Offline PA1. No credentials, remote services or model libraries are needed.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
A=studies/pairwise_audit
private=artifacts/reviewer/panel_audit
mkdir -p "$private"
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/$private/mpl"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT="$PWD/artifacts/reviewer/expansion/venv"
if [[ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]]; then
    export UV_PROJECT_ENVIRONMENT="$PWD/$private/offline-venv"
    uv sync --project studies/review_or_resample --offline --frozen
fi
py="$UV_PROJECT_ENVIRONMENT/bin/python"
"$py" -c "import sys; assert sys.version_info[:2]==(3,12)"
"$py" -m pytest -q "$A/tests"
"$py" -u -m studies.pairwise_audit.build "$@"
"$py" -m studies.pairwise_audit.figures "$@"
