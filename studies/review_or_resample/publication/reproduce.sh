#!/usr/bin/env bash
# Fresh output only. This command cannot submit jobs or open the private release.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
exec uv run --locked --project studies/review_or_resample --python 3.12 \
  python -m studies.review_or_resample.publication.build "$@"
