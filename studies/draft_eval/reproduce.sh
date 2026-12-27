#!/usr/bin/env bash
# Public CPU path. No model service, raw input or reference bank.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
uv run --no-project --python 3.12 --with-requirements reporting/requirements.txt python reporting/build.py
