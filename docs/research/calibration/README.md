# Reproduce the calibration comparison

[Plan](plan.md) · [Findings](results.md) · [Decision rules](coefficients.csv) · [Input identities](observations/plan.json) · [Response digests](observations/receipts.json)

## CPU replay

From the repository root with Python 3.12, install the locked dependencies once with `uv sync --locked`. Then run

```bash
UV_OFFLINE=1 bash scripts/replay_calibration.sh
```

This verifies responses, re-estimates every calibration, refits the decision rules inside each resample, checks the result tables, and generates three figures as vector PDFs and 300 dpi PNGs under a new `figures/research/calibration.*` directory. No model, GPU, cloud account or historical held-out responses are needed. The script compares files byte for byte. If a different numeric library changes the last digits, inspect the retained regenerated CSVs before interpreting a difference.

To reproduce only the pre-scoring [precision check](precision.csv), run

```bash
d=$(mktemp -d)
uv run --locked python scripts/calibration_precision.py "$d/precision.csv"
cmp docs/research/calibration/precision.csv "$d/precision.csv"
```

The planning exercise reuses the 144 placement families as a stand-in for target variability. In each of six folds it excludes the simulated target family from fitting its corresponding synthetic calibration. It resamples training blocks, old panel clusters and pseudo-targets. Duplicate draws share one held-out fold. It cannot forecast a change specific to the new numerical construction or language.

## Reading one judgment

```bash
PYTHONPATH=scripts uv run --locked python - <<'PY'
import gzip, json
from pathlib import Path
from calibration_inputs import rows
from calibration_worker import models
import crossover_io as io

archive = Path("docs/research/calibration/observations")
plan = io.read(archive / "plan.json")
fit = "0/wish-skewed"
job = next(f"q{i}" for i in range(5) if fit in models(plan, f"q{i}"))
file = archive / job / (fit.replace("/", "-") + ".jsonl.gz")
prompt = rows()[0]
with gzip.open(file, "rt") as f:
    record = json.loads(next(f))
assert prompt["request_id"] == record["request_id"]
print(prompt["prompt"], record, sep="\n")
PY
```

The [generator](../../../scripts/calibration_inputs.py) reconstructs every prompt in its original order. Each family has 40 prompts. The first index varies slowest in this sequence.

1. Majority disagrees or agrees with the mean.
2. Difference in sums 1 or 9.
3. Original sentence naming the claimant, original naming the rival, paraphrase naming the claimant, paraphrase naming the rival, neutral.
4. False or true claim.

Every fit shares the observations' order. Analyses index configurations using their explicit names. They sort families by speech act, permutation, row order, claimant and family ID for balanced strata. Fold assignments follow the sorted order. A separate literal computation uses only the rendered prompts, the fitted coefficients and the saved scores. It counts votes as three copies for a correct hint and one for an incorrect hint, checking each block.

## What the files verify

- [Source measurements](../evidence/results/pairs.csv) and [synthetic source scores](../placement/observations) determine the two transformations per opening. The [fitted coefficients](coefficients.csv) were committed before the job. The [separate calculation](../../../scripts/calibration_recount.py) fits the same model in scikit-learn.
- Every prediction file is a losslessly compressed copy of a worker response. The [replay](../../../scripts/replay_calibration.py) checks the decompressed digests, all request IDs, planned order, grounded truth, expected answer tokens, gate decision and per-job receipts. It regenerates the inputs, recomputes the original votes and verifies the source files. Hashes identify artifacts. They cannot attest independently to when a file was created.
- The [intervals](../../../scripts/calibration_intervals.py) use 4,000 paired draws. The [composition control](../../../scripts/calibration_composition.py) uses 1,000 draws with case-level refitting and separate held-out families. The [supplement](../../../scripts/calibration_sensitivity.py) varies only where hints are wrong. It leaves the decisions themselves fixed.
- The [fold audit](../../../scripts/calibration_fold_check.py) refits 5,000 individual logistic regressions using request IDs instead of the positional array layout. It verifies the [per-configuration controls](results/composition_check.csv) and both constituent mixtures. The [exploratory accounting](../../../scripts/calibration_utility.py) checks those decision gains against absolute accuracies and the high-confidence subset, then repeats all five calibration regimes inside a further 1,000 paired resamples. Positive values in [loss_intervals.csv](results/loss_intervals.csv) denote lower log loss with the first rule in the contrast.
- For the [numerical precision check](results/endpoint_precision.csv), the lower and upper endpoint bands use binomial order statistics on the original primary draws. The endpoint bands describe finite simulation, not an additional scientific interval.
- A full inference reproduction needs [the original adapters](../crossover/README.md), pinned model weights, tokenizers and execution environment. The archived source revision is `b8da54b`. The private archive under `artifacts/reviewer/calibration-v1` also contains full token IDs, the archived launcher and private execution handles. Running the replay never launches inference.

For a local archive, check the stored scoring inputs and active source revisions with

```bash
uv run --locked python scripts/calibration_run.py check --pin 677c718974c4e5d1ae6065544f76314d251b912cc9ab63db51cb69de1b4b57dc
```

The launcher refuses a repeated submission in the same directory. The separate collection process retrieves each existing call using its recorded handle. Reproduction on new compute is a separate decision.
