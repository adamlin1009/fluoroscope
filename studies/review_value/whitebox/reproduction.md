# Reproducing the internal-state study

The [plan](plan.md) names the estimand, input restrictions and predeclared
screen. This analysis uses only the earlier Qwen3-8B development archive. It
does not measure the gains from a review policy or use any case from the new
transfer study. The [comparison to previous work](../literature.md#when-the-hidden-states-help-what-have-we-learned)
covers previous probes inside unanimous answers and similarity across chains.

## Public path

Run from the repository root using Python 3.12. The aggregate verifier uses
only the standard library. It requires the frozen study files and released
aggregate tables, without the private archive.

```sh
shasum -a 256 -c studies/review_value/whitebox/frozen.sha256
shasum -a 256 -c studies/review_value/whitebox/release.sha256
python3.12 -m studies.review_value.whitebox.verify
```

Use the repository environment for the full synthetic suite, including a
small randomly initialized Qwen3 model on CPU. The separate earlier study
environment has the pinned tokenizer and SciPy but omits Torch, so it skips
the two model tests. No download, network request or paid inference is part
of these checks once the Python environments are installed.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
uv run --locked python -m pytest -p no:cacheprovider -q studies/review_value/tests/test_whitebox*.py
uv run --locked python -m studies.review_value.tests.test_whitebox_analysis
FIG=$(mktemp -d)
uv run --locked python -m studies.review_value.whitebox.plot --out "$FIG"
```

The optional full-size rehearsal uses 2,640 invented cases and 10,000
resamples. It exercises model fitting, the screening rule and 315 direct
recounts of losses, rank statistics and contrasts. It does not simulate the
scientific outcome. The [CPU worker test](../tests/test_whitebox_worker.py)
checks token boundaries, causal isolation, logits, recovery, wrong identity,
nonfinite arrays and corruption. The [analysis checks](../tests/test_whitebox_analysis.py)
include a primal calculation of the random-direction coefficients, source
links through excluded rows, slot permutation invariance, holdout-label and
feature perturbations, and an artificial signal which fails the specificity
test when duplicated before the drafts. The [public test](../tests/test_whitebox_public.py)
checks numerical consistency even after the digest of a deliberately changed
aggregate is recomputed.

## Private path

The raw archive is not distributed. Exact scoring needs the closed writer
run, its first 1,700 TabFact and 1,200 BoolQ input records, pinned tokenizer,
previously joined verdict files, plus the new replay's compressed token
payload, preflight receipt, completed block receipts and activation arrays.
The isolate has no gold field, corpus ID, review outcome, sample order, source
ID, response string or continuation past the prefix. It receives the token
IDs of each distinct prefix and the start of the generated text, plus
software and integrity hashes. The same question is recognizable through
exact equality of its input tokens. The worker never decodes a model output.

The following is the local path after a completed replay. Use the pinned
[earlier Python environment](../../draft_eval/pyproject.toml), the environment
variables above and a fresh destination for the validation file and aggregates.
The verification step compares the existing archived inputs and receipts.
It never repairs a mismatch or launches a worker.

```sh
P=artifacts/reviewer/draft_eval/venv/bin/python
R=artifacts/reviewer/review_value/replay
D=$(mktemp -d)
"$P" -m studies.review_value.whitebox.prepare verify "$R"
"$P" -m studies.review_value.whitebox.score "$R" "$D/validation" "$D/results"
"$P" -m studies.review_value.whitebox.recount "$D/validation/validation.npz"
```

The [private recount](recount.py) checks the validation digest against
the released receipt. If the local floating-point environment changed,
the original validation file may be required. It re-expands each sampled
source's multiplicity onto individual records, checks the split independently
and compares all 630 Brier points and interval endpoints. For the separate
[rounding sensitivity](numerical.md), use the verified original validation
file and run the command below. It requires no further model inference.

```sh
"$P" -m studies.review_value.whitebox.numerical "$R" "$D/validation/validation.npz" --out "$D/numerical.json"
```

Only the [coordinator](../../review_or_resample/engine/replay_local.py) can
dispatch the prescribed paid job. The [isolated function](../../review_or_resample/engine/whitebox_jobs.py)
uses immutable model inputs, a bounded worker and durable output blocks.
The only study code needed on its GPU besides the function definition is
[worker.py](worker.py). If a verified block exists, recovery checks and retains
it. The isolated worker committed all its arrays but could not return
the large object through its blocked network. The [recovery script](../../review_or_resample/engine/restore_replay.py)
read the immutable blocks from the Volume and performed no inference.
The completed job receipt and the worker's array digest together bind
every replay block to the exact payload, execution environment and batch.
Replaying with a changed model, image or implementation is a new run.

## Numerical details

The writer generated the original three samples with vLLM. The new measurement
uses one causal forward pass per distinct prefix with Hugging Face Transformers
and Torch scaled dot-product attention. It does not generate another sample.
Each decoder hook gathers only four residual streams. The worker computes
cosine distance as half the squared distance between unit vectors, which
avoids subtracting nearly equal numbers. Root mean squared differences remain
in the units of the residual stream. The worker saves raw BF16 bits for
blocks 18 and 36 at the answer boundary and for block 36 at the prompt end.
The host rechecks all available pairwise distances there in double precision.
Full-vocabulary entropy includes every output token. The intermediate lens
uses only the two rows of the final output matrix after final RMS normalization.
The final margin uses the full-head logits directly.

All three pairwise comparisons, including zero-distance repeats, get equal
weight per source. A confidence feature block summarizes individual logits,
the margin, its magnitude and support for the emitted vote, YES and chosen
probabilities, valid-token mass, both entropies, maximum probability,
opposition, ties and preference conflicts. No rescaled temperature or nucleus
filter is applied to the recorded replay logits.

The [feature builder](features.py) hashes lowercased word unigrams and bigrams
to 4,096 signed buckets. The task body, query and draft use separate
namespaces. Normalize each resulting document to unit norm, average the three
draft vectors, and add body and query. A second block records vote and
length summaries, repetition and overlap. Variation adds means and maxima
over the three pairs at three sites, plus the standard deviation, range and
strict sign conflict of the three margins at every layer. The geometry
model can use variation without the mean hidden state. Correlated features
may change the effective shrinkage of a linear ridge model.

The [readout](probes.py) uses the training-centered Gram matrix for each
block. Kernel addition equals concatenation of the corresponding scaled
columns. The fixed training penalty of 8 avoids fitting a tuning curve to
these two tasks. A rank-one update produces exactly the same coefficients
as adding each random direction and refitting. Full shuffled fits preserve
the number of errors in each training task. A single-direction control
does not match the 4,096 available state coordinates in capacity. These
controls check failure modes without supplying a calibrated hypothesis test.

[Scoring](score.py) verifies the existing release and alignment again before
using either signed file. It consumes only source identity, writer votes and
the closed reference. Source links and exact prompt tokens determine the
development split before filtering. Every paired percentile interval uses
one common multinomial count per held-out source component within corpus and
refits no predictor. Equal-task means combine paired bootstrap statistics,
including AUROC point estimates evaluated within task. A missing denominator
is never filled.

The [pre-score digest list](frozen.sha256) fixes the analysis. The later
public verifier and plot renderer consume its aggregates. Their checks
include weighted agreement across nested strata, exact Brier contrasts,
eligibility accounting, all 36 prompt controls per stratum, the independent
screening decision and a terminal-margin tolerance of 2 × 10⁻⁷ for the
difference between FP32 device subtraction and host FP64 subtraction.
The numerical tolerance for independent aggregate identities and the
synthetic holdout-label check is 10⁻¹². A CPU repeat had a maximum difference
of 3.33 × 10⁻¹⁶ in that synthetic check. Checksum equality is required for
recorded inputs. Recomputing new fits under a different linear algebra
library can change trailing digits and thus file hashes.


## Execution record

The plan was hashed at 04:44 UTC on 27 December 2026 before individual
writer trace access for this study. The [analysis and synthetic checks](frozen.sha256)
were hashed at 04:53:31 UTC while the worker was active. The worker finished
at 04:54:33 UTC. The result transport required a recovery of completed blocks.
The technical checks and label-free feature construction finished before
the local scoring entry point used the previous joined outcomes at 04:57:10
UTC. The held-out conflict count table is a supplementary descriptive
tabulation specified during implementation, before scoring. It does not
contribute a screening condition.

The full-size synthetic timing was 2.49 seconds with 1,028,636,672 bytes
peak resident memory. The 17 final offline tests, including the later
public verification and rounding diagnostic, completed in 6.41 seconds
with 511,688,704 bytes peak resident memory. A second local execution of
the frozen analysis in a fresh destination took 9.89 seconds. It matched
the private validation file, all seven original aggregate tables and the
scoring receipt byte for byte. Its 630 independent checks matched to
3.24 × 10⁻¹⁶ or better. A separate render matched the PDF and 300 dpi PNG
byte for byte. The PDF contains embedded TrueType fonts and no raster images.
The [release digest list](release.sha256) includes these files, the
assessment and post-score diagnostics. It is distinct from the pre-score
analysis freeze.
