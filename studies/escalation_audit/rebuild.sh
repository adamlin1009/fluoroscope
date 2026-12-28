#!/usr/bin/env bash
# Offline escalation audit. No model execution, credentials, fetching or API calls.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
B=studies/escalation_audit
cache=artifacts/reviewer/bridge_audit
mode="${1:---aggregates}"
if [[ $# -gt 1 || ! "$mode" =~ ^--(aggregates|public|check|package)$ ]]; then
    echo "usage: bash $B/rebuild.sh [--aggregates|--public|--check|--package]" >&2
    exit 2
fi
mkdir -p "$cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 UV_OFFLINE=1
unset PYTHONOPTIMIZE
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/$cache/mpl"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT="$PWD/artifacts/reviewer/expansion/venv"
if [[ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]]; then
    export UV_PROJECT_ENVIRONMENT="$PWD/$cache/offline-venv"
    uv sync --project studies/review_or_resample --offline --frozen
fi
py="$UV_PROJECT_ENVIRONMENT/bin/python"
"$py" - <<'PY'
import hashlib, sys
from pathlib import Path
import numpy, scipy, matplotlib
print(sys.version.splitlines()[0], numpy.__version__, scipy.__version__, matplotlib.__version__)
assert sys.version_info[:2] == (3, 12) and __debug__
assert hashlib.sha256(Path("studies/escalation_audit/frozen.json").read_bytes()).hexdigest() == (
    "f630bcd9ed771ee0c54ef56ea92aa4bf4a5557cb8fb5952b11b67efb39daccf9"
)
PY

study() { local module=$1; shift; "$py" -B -m "studies.escalation_audit.$module" "$@"; }
if [[ "$mode" == --package ]]; then
    # Explicit opt-in to executing two supplied files, only at the reviewed hashes.
    pyold="$PWD/$cache/venv/bin/python"
    package="$cache/Bridge_Audit"
    "$pyold" -I -B - <<'PY'
from pathlib import Path
import sys, numpy, hashlib, json
assert sys.version_info[:2] == (3,12) and numpy.__version__ == "2.3.5"
for file, fingerprint in json.loads(Path("studies/escalation_audit/package.json").read_text()).items():
    p = Path("artifacts/reviewer/bridge_audit/Bridge_Audit") / file
    if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != fingerprint:
        raise SystemExit("different input file " + file)
PY
    "$pyold" -I -B "$package/verify.py"
    for t in strategyqa mmlu; do
        if [[ $t == strategyqa ]]; then seed=731310; else seed=731311; fi
        "$pyold" -I -B "$package/replay.py" "$package/${t}_votes.csv" --seed "$seed" |
            cmp "$package/$t.json" -
        echo "$t matched byte for byte"
    done
    study reviews.recount
    exit 0
fi

for module in run supplement protection prospective x1_cost curves batch_replay sensitivity shared; do
    study "$module" --aggregates
done
"$py" -m pytest -q -p no:cacheprovider "$B/tests"
for name in observability efficiency_check minimax_referee sparse_referee frontier_referee \
            exposure_referee completion_referee harm_referee joint_referee veto_referee \
            final_referee validation coin_referee; do
    echo "Checking $name"
    study "reviews.$name"
done

if [[ "$mode" != --aggregates ]]; then
    study fetch
    study planning
    study run "$mode"
    study supplement "$mode"
    study batch_replay "$mode"
    study sensitivity --check
    study protection --check
    study prospective --check
    study curves --check
    study reviews.turnover
    study reviews.early_recount
    if [[ "$mode" == --check ]]; then
        study x1_cost --check
        study shared --check
    fi
fi
study figures --out "$cache/rendered"
echo "Offline $mode complete. Rendered figures are in $cache/rendered"
