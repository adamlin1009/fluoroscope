#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
uv run --locked python -u -m fluoroscope.internals.transcript_bridge "$@"
