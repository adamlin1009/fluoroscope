# Learning when review helps

## Protocol recorded before fitting, 2026-12-27 UTC

Use only the 1,700 TabFact and 1,200 BoolQ cases in the earlier [released evaluation](../draft_eval/assessment.md). Its published results informed this design. This is development work. No pilot key, reserve case beyond either prefix or prospective outcome enters this exercise. Check joined digests, roster and task hashes, original writer blocks, vote alignment and every published adaptive-count cell before fitting. Exclude the three invalid writer triples from supervised training. Keep disagreements, unanimities, repeats and missing reviewer votes. Verify the fraction of valid majority errors that are unanimous.

One target per valid case. Use an indicator of writer-majority error for **risk**. For **value** use expected review correctness minus writer correctness, assigning zero correctness to deferral. Enumerate all six one-to-one reviewer assignments. Any missing required verdict makes the entire assignment defer, with its original probability. Fit both targets directly. In a separate model, estimate the joint six-cell probability of writer correct or wrong and review correct, wrong or deferred. Derive correction, spoilage, loss to deferral, review wrong, review deferred and a component-based net value from that joint distribution. No assignment is treated as a separate case.

### Inputs and models

Use only the rendered task, three delivered writer drafts and their three verdicts. No response from a reviewer, additional draw, reference, disposition metadata, ID, rank, held-out feature distribution, source tag or model name. Use symmetric functions of the three slots. Exclude the terminal verdict line when measuring reasons. Predeclare these feature families.

- Vote split, majority sign and their interaction.
- Length, format, repetition, lexical diversity, pairwise word and character similarity, negation and antonym conflict, numerical conflict, uncertainty and explicit support or contradiction language.
- Source and query size, structure and wording, overlap of the reasons with the evidence and the query, out-of-source quantities and position of cited words. Include contrasts between minority and majority reasons where defined.
- Cosines among reasons, source and query in a latent semantic analysis (LSA) space learned from the training folds. Hash lowercased tokens to 2,048 unsigned buckets. Use smoothed TF-IDF and a seeded, 32-dimensional truncated SVD with five power iterations. This captures co-occurrence imperfectly and can conflate unrelated words. No private vocabulary or example text in the released coefficients. Token probabilities are unavailable in this archive. Any new writer uncertainty scores stay separate.

Primary comparison uses the same features, folds, mean squared error loss, standardization, penalty grid and model class for both direct scores. Use linear ridge regression with an unpenalized intercept. Within training data center and scale each nonconstant column and clip standardized values at ±5. Zero out constant columns. Minimize mean squared error plus λ times summed squared slopes, λ in {0.003, 0.03, 0.3, 3, 30}. Clip risk predictions to [0, 1] and value to [−1, 1]. Choose λ separately per target by minimum mean clipped squared error over held-out training cases, breaking ties toward more shrinkage. No decision threshold or observed policy gain enters tuning.

Secondary fits only, irrespective of which class wins in development.

- Retune ridge on votes alone, without votes (also remove all features referencing majority or minority), without LSA, and without the task (retain draft-to-draft LSA). LSA is fitted once per split on training text only. The last ablation removes task input at prediction time.
- Compare small squared-error gradient boosting on the same full features for each target. Use 48 trees, learning rate 0.06, minimum 60 observations per leaf, depth 1 or 2 selected by the same inner loss, preferring shallower ties. Seed 730109. With 200 disagreements and sparse transitions, an additional neural model would add weakly identified choices. Omit it.
- Fit a six-class softmax with a shared L2 penalty on slopes. Minimize mean cross-entropy against fractional transition counts plus half λ times summed squared slopes, λ in {0.003, 0.03, 0.3, 3}. Select by held-out cross-entropy, with stronger shrinkage breaking ties. Its implied net gain is correction minus spoilage minus loss of a correct answer to deferral.

### Validation, diagnostics and release

Close the original [source links](../drafts/source_links.json) transitively before excluding invalid cases. Assign whole connected components by seeded hash and size to balance corpus counts without using targets. Use five outer folds and four inner folds within each outer training set. Refit every learned feature transform inside the relevant fold. Hold out each entire corpus in turn as a separate transfer diagnostic, using four inner folds on the other. For deployment repeat tuning on the full development pool by five-fold validation and refit on all valid triples. Give each case unit weight. Fix model family and budget before observing fits. Seed 730109 throughout.

Report out-of-fold prediction means, calibration by equal-count score bins, losses, risk AUROC and mean predicted versus observed gain at 10% review volume. Use exact fractional ties and choose the top 10% within corpus on the pooled out-of-fold scores. Also assess ranking within each unanimity and disagreement stratum. Report both gain per valid case and per selected case, plus gain per original input for the overall policies. The latter leaves invalid triples deferred. Include random review and disagreement with random tie-breaking at the same volume. These are descriptive development diagnostics without inference or threshold selection. Save per-case inputs, assignments, folds and scores privately. Publish aggregate diagnostics, full-data fitted parameters, a schema-restricted prediction function and a timing measurement on the old inputs (single-threaded CPU, extraction and scoring separately). Do not recalibrate on the prospective sets.

### Amendment at 04:43 UTC before any fit

The archive integrity check just matched all 73 published transition cells. In response to the close precedent [Signed Rescue Routing, §§4–5](https://arxiv.org/pdf/2609.07786), add three secondary comparisons with no change to either primary score. The reference system escalates a single model to another model. Here integrate over reader assignments and include format failures.

1. Fit independent L2 logistic heads on the full standardized features for (a) wrong writer to correct review and (b) correct writer to either wrong or deferred review. Use their fractional labels. For each head give positive mass weight (1−p)/p where p is the event mean on the current training fold. Minimize class-balanced mean cross-entropy plus half λ times summed squared slopes. Select λ separately by class-balanced inner loss using the corresponding training weights, with the softmax grid and tie rule. A training fold with a constant event uses that constant. **SRR** ranks by the first weighted sigmoid minus the second. Also report an adjusted difference subtracting log weight from each logit before applying its sigmoid. This removes the idealized class tilt and does not guarantee calibration.
2. Use the weighted positive head alone as **rescue only**. Neither raw weighted score is a calibrated probability. The six-cell model remains distinct.
3. Retune matched ridge on the rendered **question alone**, including its evidence and excluding every feature that depends on generated drafts or votes. As in the other ablations, only training folds inform the LSA basis.

**04:43 UTC, further control before fitting.** Use the selected value penalty for two additional unbounded ridge scores, writer error and panel failure (wrong or deferred). Check to 1e−10 that subtracting the latter from the former reproduces the raw direct value fit. The identity follows from linearity of ridge at fixed penalty and design, including the intercept. Compare raw risk at that penalty against raw value at 10%. This isolates the training target from differences in clipping or shrinkage. Raw scores need not belong to the probability scale.

## Development results, 04:46–04:49 UTC

**Neither ranking won consistently.** At the same 10% quota, targeting high writer risk earned more correct decisions on TabFact. Targeting predicted review value earned more on BoolQ. The value advantage on BoolQ nearly disappeared when training solely on TabFact. The original development results gave little assurance about transfer to another writer.

[Archive check](predictor/validation/counts.json) · [Tuning losses](predictor/validation/tuning.json) · [Prediction accuracy](predictor/validation/estimation.csv) · [Calibration deciles](predictor/validation/calibration.csv) · [Routing and transitions](predictor/validation/routing.csv)

### What the old errors establish

The signed joins, task digests, writer deliveries and 42 TabFact and 31 BoolQ published transition cells matched. Of 2,897 valid triples, 200 were disputed. Two pairs of valid sources were linked, leaving 2,895 connected components. The **fraction of majority errors that were unanimous** was 232/320 = 72.5% on TabFact and 124/144 = 86.1% on BoolQ. Unanimous triples were common. The reverse conditional, the error rate *given unanimity*, was 232/1,533 = 15.1% and 124/1,164 = 10.7%. Only part of this error mass was repairable. Over all unanimous decisions, reviewing lost 1.24 and 1.66 correct decisions per 100, respectively, after accounting for corrections, spoils and losses to deferral.

Prediction-time information is identical for the two direct models. **Historical supervision differs.** Risk requires the reference and three writer votes. Value additionally uses every assigned panel result. On the valid triples that required 26,073 original reviewer requests plus 639 retries, 12,842,573 logical input and 506,425 generated tokens. The [earlier policy totals](../draft_eval/report/tables/policies.csv) give these counts by multiplying each task's distributed-minus-writer work per input by three times its full roster size. Each of the nine reviews is included in two of the six assignments. The original acquisition already paid this cost. No new inference was needed for fitting.

### Yield under a 10% review quota

Entries are the change in correct decisions over keeping writer majority, in **percentage points of all original inputs**. Nested estimates pool held-out scores across the five outer folds within each task. Transfer estimates fit on the other entire task, including tuning. One decision per input, with fractional selection at ties, 169.8 expected reviews on tables and 119.9 on passages. No confidence claim or adjustment to the prospective comparison follows from this development table.

| Ranking | Nested TabFact | Nested BoolQ | To TabFact | To BoolQ |
|---|---:|---:|---:|---:|
| Random | −0.016 | −0.117 | −0.016 | −0.117 |
| Disagreements first | +0.957 | +0.327 | +0.957 | +0.327 |
| **Risk** | **+1.002** | **+0.361** | **+0.833** | **+0.194** |
| **Value** | **+0.745** | **+0.556** | **+0.225** | **+0.222** |
| Risk, raw at value penalty | +0.949 | +0.458 | +0.833 | +0.319 |
| Value, raw | +0.745 | +0.556 | +0.225 | +0.222 |
| Risk, boosted | +0.961 | +0.472 | −0.078 | +0.500 |
| Value, boosted | +0.794 | +0.222 | +0.007 | +0.459 |
| Joint transition value | +0.627 | +0.056 | +0.392 | +0.083 |
| Weighted rescue alone | +0.980 | +0.333 | +0.520 | +0.486 |
| Weighted rescue minus loss (SRR) | +0.667 | +0.333 | +0.284 | +0.125 |
| Adjusted SRR | +1.010 | +0.306 | +0.373 | −0.167 |
| Risk, task alone | −0.069 | −0.194 | +0.118 | −0.042 |
| Value, task alone | −0.108 | −0.319 | −0.098 | −0.222 |

A direct interpretation of the nested results comes from looking inside the quota. On tables, the risk rule chose 154.8 disputed cases and the value rule chose 134. Per 100 selected cases the risk rule rescued 21.42, spoiled 10.80 and lost 0.59 to deferral. For value the corresponding rates were 18.16, 10.11 and 0.59. On passages the risk and value rules chose 35 and 34 disputes, respectively. Rescue rates there were close at 9.73 and 9.59. Losses to deferral were 2.50 and 1.11. A gain from avoiding a failed answer need not transfer to an interface with different formatting behavior.

The [ablation rows](predictor/validation/routing.csv) show the strong role of votes. Vote-only value earned +0.955 and +0.214 points in nested validation. Removing all explicit vote features left −0.186 and −0.014. Keeping the rest but removing LSA gave +0.647 and +0.231. This sensitivity is descriptive. The models can still read cues about votes in the reasons. Separate folds may give the same vote pattern slightly different predicted levels, so pooling out-of-fold scores can additionally rank folds within a tied pattern.

### Calibration and selection within strata

Risk AUROC was 0.679 and 0.636 in nested validation, 0.620 and 0.531 under task transfer. Nested mean predicted error rates were 19.03% and 11.91%, against observed rates of 18.85% and 12.01%. Mean signed value errors were +0.107 and −0.094 points. **Mean agreement hid miscalibration where the review decision mattered.** In the highest predicted value decile the mean predicted gains were 3.91 and 1.20 points per selected case. Observed gains were 7.46 and 5.56. The transfer calibration slopes of signed value were 0.32 and 0.13, using observed gain regressed on predicted gain with an intercept.

Here the quota restarts within each stratum. Entries are **observed gain per 100 selected cases**, a different denominator from the overall table. Fractional ties retain expected counts.

| Nested stratum | Cases selected | Random | Risk | Value |
|---|---:|---:|---:|---:|
| TabFact unanimous | 153.3 | −1.24 | +1.74 | −1.09 |
| BoolQ unanimous | 116.4 | −1.66 | −0.86 | +1.23 |
| TabFact disputed | 16.5 | +9.90 | −11.62 | +5.05 |
| BoolQ disputed | 3.5 | +15.24 | +61.90 | −19.05 |

The two tiny dispute selections are particularly unstable. Even within unanimous cases, finding writer errors and earning a gain were different outcomes. Risk ranking raised the error rate of selected unanimous BoolQ triples to 15.46%, yet lost correct decisions to review. A fixed quota can force review despite negative predicted gains.

### Frozen scoring interface

[Feature extraction](predictor/features.py) · [Fit](predictor/fit.py) · [Scorer](predictor/runtime.py) · [Coefficients](predictor/coefficients.json) · [Numerical projection](predictor/projection.npz)

Use Python 3.12 with NumPy and SciPy at the versions in [the timing record](predictor/validation/timing.json). Call from the repository root. This example uses invented data.

```python
from studies.review_value.predictor import predict

scores = predict(
    [
        {
            "task": "Use the note.\n\nThe bus departs at noon.\n\nQuestion: Is departure at noon?",
            "texts": [
                "Noon is stated.\nVERDICT YES",
                "The bus leaves at noon.\nVERDICT YES",
                "The time is unclear.\nVERDICT NO",
            ],
            "drafts": [1, 1, 0],
        }
    ]
)
```

Supply valid triples only. Take original delivered slots 0, 1 and 2 together. Keep invalid triples outside this API and assign deferral to them. The matching [writer parser](../drafts/prompts.py) requires an alphabetic reason before the final verdict. The feature helper strips the terminal verdict of multiline deliveries. It accepts bare one-line reason strings in fabricated fixtures. The task parser uses the final question, claim, statement or hypothesis marker. A trailing instruction after a synthetic claim remains part of the query. Cases use no batch statistics. The scorer orders the text and verdict pairs canonically, returns one score dictionary per input in input order and rounds every score to 12 decimal places before any ranking.

| Keys | Meaning |
|---|---|
| `risk`, `value` | Direct clipped predictions using 86 features and the full-data penalties 0.3 and 3. |
| `risk_same_penalty`, `panel_failure_raw`, `value_raw` | Unbounded matched ridge scores. The first minus the second equals the third to numerical tolerance. |
| `correction`, `harm`, `lost` | Joint model probabilities of wrong to correct, correct to wrong and correct to deferred. |
| `wrong`, `defer`, `component_value` | Joint model review outcomes regardless of writer status, then its signed value. The latter need not equal the separately fitted direct prediction. |
| `rescue_only`, `srr`, `srr_adjusted` | Weighted rescue score, signed weighted score and signed difference adjusted for training prevalence. |
| `lexical`, `semantic` | Mean pairwise word-set Jaccard distance and mean (1 − cosine)/2 in LSA space. Rank larger distances first. |
| `risk_` and `value_` followed by a suffix | `votes` (3 features), `no_vote` (69), `no_semantic` (79), `no_source` (44), `question` (14) or `boost` (86). |

Hashed TF-IDF uses five documents per training case, namely the three stripped reasons, the source and the query. The logarithmic smoothed inverse-document frequency is 1 + log((1 + number of documents)/(1 + number containing the bucket)). Normalize each resulting count vector to unit length where nonempty. Use unit-normalized projections for cosines, with zero distance between two empty vectors. The numerical projection contains only floating-point arrays. Hashing avoids storing a vocabulary. It provides no formal privacy guarantee. Negation and opposition indicators are lexical heuristics, and similarity is a co-occurrence proxy. None certifies a logical contradiction or checks the facts.

### Reconstruction and verification

At 04:42 UTC the initial development plan had SHA-256 `18c5c08822bab46458b284bff42d27d610d7bc869b8ed3a75b9bcc4b2dcc3c4a`. The complete prefit protocol through the common-penalty control, including the termination newline, had SHA-256 `3c17a44ce79f3dc54b35f538d13c62e0a83db34ca8e28591078a362c8983a70a`. These were local records. The subsequent release freeze covers the complete file. The first private run took 37.85 seconds. A lint check flagged two loop bindings, which were made explicit. Removed duplicate words in two static sets without changing their contents. The second run took 40.15 seconds. All 18 non-timing files matched byte for byte across both runs, including out-of-fold scores and assignments. The second timing record includes hashes of the fit code.

A warm single-threaded batch of 2,897 triples required 1.1144 CPU seconds for feature extraction and 0.0062 CPU seconds for all model scores. That is approximately 385 and 2 microseconds per valid triple. Wall times were 1.1197 and 0.0062 seconds. These measurements exclude startup, model loading, construction of return dictionaries and language-model work. They describe this batch on the development machine.

Run the public fabricated and aggregate checks from the root environment. The training tests also require scikit-learn. Running only `test_predictor.py` omits that dependency.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked python -m pytest -q studies/review_value/tests/test_predictor*.py
```

For an authorized replay from the intact private archive, choose an unused run name. The [archive reader](predictor/archive.py) has no key-loading function. It stops on missing or changed signed files. The following commands write only to a new private directory.

```bash
uv run --locked python -m studies.review_value.predictor.train replay01
uv run --locked python -m studies.review_value.predictor.report replay01
R=artifacts/reviewer/review_value/development/replay01
P=studies/review_value/predictor
for file in coefficients.json projection.npz; do
  cmp "$R/$file" "$P/$file"
done
for file in counts.json tuning.json calibration.csv estimation.csv routing.csv; do
  cmp "$R/$file" "$P/validation/$file"
done
```

The report's route rows use the direct value model for `predicted_direct_gain` on every selected subset. The event calibration table uses each named model's own score. Ties cross decile boundaries fractionally. Blanks in the estimation table denote undefined slopes or inapplicable AUROC. Public tables do not identify sources, permit retraining without the archive or verify how the underlying model outputs were generated.
