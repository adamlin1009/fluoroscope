# Reproducibility review of the routing comparison

**27 December 2026 UTC, before prospective scoring.** I found no discrepancy on the invented joins. The [independent recount](../audit_routing.py) and [production estimator](../evaluation/__init__.py) agreed on 14,387 aggregate checks in a six-corpus fixture with 10,000 paired resamples. The largest absolute difference was 2.13 × 10⁻¹⁴. This checks the calculation. Evidence about transfer requires the sealed predictions and local reference join. I used no study cases, keys or predictions in this review.

## What was checked

- **Information available at routing time.** The [feature extractor](../predictor/features.py) accepts the rendered task, three texts and three verdicts. Invented fixtures rejected extra keys and later slots, and gave identical features under all six joint slot permutations. I checked the one-line verdict case against the [writer parser](../../drafts/prompts.py). A valid writer must supply alphabetic text before its final verdict line. The [runtime](../predictor/runtime.py) rounds scores to 12 decimal places. The audit uses exact equality of the delivered scores, including ties from clipping, with no further rounding. [Fitting](../predictor/fit.py) estimates the text basis and scaling within training indices. This source review cannot verify which inputs produced an individual score.
- **One policy decision per input.** The audit uses only slots 1–3, keeping repeats. For each valid triple it counts correct, wrong and deferred panels over six permutations. Every missing required reader vote defers that assignment, even if the two others agree. An invalid writer triple always defers and incurs writer costs. It remains in the denominator and consumes no review capacity. The change in correct yield equals corrections minus spoils minus correct answers lost to deferral. Turning an error into a deferral contributes zero to this change.
- **Exact capacity.** Within each writer and task the point recount allocates integer hundredths of an input to descending score blocks. At 10%, 13 valid triples give 1.3 expected reviews. If the first ranks alone and three tie for second, each tied case gets probability 0.1. The bootstrap separately interpolates cumulative signed changes in correctness at the ends of tied blocks. A literal expansion of every ordered draw of three unequal sources checked all six budgets, including resamples with no valid triple.
- **Paired uncertainty.** Both programs use NumPy's generator with seed 730109. They visit tasks and source IDs in sorted order, resampling whole sources by multinomial counts inside each task and each synthetic family. All worlds, assignments and writers for a source stay together. The audit refits every cutoff on each resample, takes within-task contrasts, then weights OLMo on RuleTaker, SciTail and SEM-TAB-FACTS equally before taking percentiles. Other cells do not enter the primary. An absent transfer task leaves the primary undefined. Separate checks cover paired writer differences, equal-writer averages, the primary standard deviation and omission of each transfer task. For the natural disagreement policy the audit re-estimates the random comparator's rate from the resampled counts of splits and valid starts.
- **Work.** The recount charges three original writer chains and, when selected, three review chains. It averages the longest review chain *inside* each assignment for parallel latency and sums all attempts for serial service. Both learned rankings pay feature extraction and scoring on every valid input. The replay checks attempts, nominal dispatches, retries, prompt and output tokens, cached tokens, service, latency and amortized dollars. These prices assume the supplied ledger and CPU rate. Queueing, batch wait, cold starts and changes in cache behavior would need separate measurements.

## Limits on interpretation

1. **A quota needs a batch.** Exact top-decile allocation requires the other valid scores, task membership and the writer. A streaming threshold or an unknown task mix could change both cost and accuracy. Randomly rounding a fractional quota and then drawing uniformly inside the boundary tie implements the expected policy. A realized batch can differ from its expectation. The sum of the smaller of the two inclusion probabilities measures common mass under coupled randomization. Independent tie draws instead give the sum of their products.
2. **Higher risk need not imply higher benefit.** A panel can reproduce an error or lose a correct answer. A value ranking can beat risk while both lose to stopping. Include the disagreement, random, majority and simple low-cost baselines. Equal review volume fixes nominal dispatches, while retries, lengths and processing costs can differ. This comparison alone gives no claim of equal spend or of a deployed cost advantage.
3. **Sparse differences can be fragile.** Report the number of contributing sources and the separate wrong and deferred outcomes. The audit bounds the contrast over common binary completions of missing reviews. Those completions are a sensitivity calculation. They cannot identify a constrained re-generation policy. The paired percentile interval conditions on the fixed fits, recorded drafts, panel and task set. It omits refitting and generalization to an unobserved distribution of tasks. Few events or a large tied block near the quota can make percentile coverage unreliable.
4. **Numerical precision is separate from source uncertainty.** The audit reports pointwise Monte Carlo bands for the two primary percentile cutoffs using the same resamples. At 10,000 draws the one-based ranks are 220–282 for the lower cutoff and 9,719–9,781 for the upper. The binomial tails at probability 0.025 are each below 0.025, with the upper ranks obtained by symmetry. Ties can make these bands conservative. A band crossing zero warns of simulation sensitivity. It leaves the registered endpoints and decision unchanged.

## Replay and remaining checks

The [tests](../tests/test_audit_routing.py) use invented records only. They include a second, randomized comparison against the public analysis interface, corruption checks and exact integer verification of the order-statistic ranks. Run from the repository root with the study's Python 3.12 environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q studies/review_value/tests/test_audit_routing.py
python - <<'PY'
from studies.review_value.audit_routing import audit
from studies.review_value.evaluation import analyze
from studies.review_value.tests.test_audit_routing import _suite

rows = _suite()
check = audit(rows, analyze(rows))
print(check["checks"], check["max_abs_difference"])
PY
```

After the prediction and join gates, call `audit(rows, production, reps=10000)` from `studies.review_value.audit_routing` on the same local joined rows and full-precision production dictionary. It raises on a missing or discrepant checked field. The comparison uses absolute tolerance 10⁻¹⁰ or relative tolerance 10⁻¹¹. Only aggregate evidence is returned.

The check covers the natural panel for value, risk, disagreement and random rankings at 1, 5, 10, 20, 50 and 100% of valid inputs. It verifies selected point estimates and percentile summaries, without comparing every saved resample. It does not authenticate input provenance, adjudicate references, detect an entire source missing from both inputs, check all secondary model variants or validate a cloud invoice. Before interpretation, verify roster equality and writer pairing against the frozen manifest, the fitted model and score digests against the pre-join seal, and dispatched chains against the trace ledger. Preserve any discrepancy.
