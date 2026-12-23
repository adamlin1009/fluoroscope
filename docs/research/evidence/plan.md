# Does changing the evidence change the judgment?

Exploratory scoring study using the [source feasibility audit](../evidence-source/README.md) and the 24 [crossover adapters](../crossover/protocol.md). A cue can raise the score on a claim without changing the ability to recognize stronger evidence. We predict a loss of ranking accuracy if more reliable training cues interfere with discrimination. A shared bias toward YES predicts a shift in the midpoint of the two scores with their difference and rank preserved. Neither account identifies an internal mechanism.

## Paired intervention

Use the first three published accuracies from two classifiers on each eligible dataset. Preserve the archived split order. Work with the 1,373 pairs marked stable by the [source audit](../evidence-source/summary.csv). In sorted dataset order, use Python Random(840275) to choose uniformly from sorted eligible pairs of classifier names, with suffixes removed. Keep 105 datasets, including the one display repeated across three datasets. For a sensitivity estimate, weight the three repeats by one third each, giving 103 distinct displays equal total weight.

Assign claimed letter and first row by shuffling 26 repetitions of AA, AB, BA, BB followed by one extra AA using Random(840276). Keep the claim, opening sentence, method labels, row order and column order fixed within each pair. Exchange only the triples of measurements between methods to produce the false and true versions. Use integer percentages without means. The task concerns the numbers shown. The labels A and B mask actual classifier names. These are constructed prompts based on published measurements.

For each version use both [original training sentences](../crossover/protocol.md), each naming either the claimed method or its rival. The neutral opening reads “Before the runs, I recorded the date by hand.” Require equal token counts within a case, single-token YES and NO answers and the expected method token exchange. The unadapted checkpoint and all 24 adapters each score 1,050 prompts. Keep both versions adjacent within each batch of eight, with a final pair. The 26,250 decisions share evidence and fits. Never treat them as independent samples.

## Primary contrast and uncertainty

The score is log P(YES) minus log P(NO). Approve only for a positive score. For one case, fit and cue, rank credit is one when the true version has the higher score, half at equality and zero otherwise. Compare the average credit across the four named contexts with neutral. Subtract this difference at 50% training reliability from the corresponding difference at 90%. Average the two training sentences equally within each matched block, then average the six blocks. Report in percentage points. A negative value means worse **relative** ranking with named cues. Inspect the absolute changes separately because improved neutral ranking could also cause this contrast.

Keep both versions, all cues and all fits together. Estimate conditional 95% intervals separately by resampling 105 dataset IDs with replacement in lexical order using NumPy default_rng(107), 2,000 common draws and sorted indices 50 and 1949, and by a two-sided t interval over six matched block estimates. The two intervals do not combine sources of variation. Dataset dependence and the small number of blocks limit inference. Include each block and training type. Treat all other contrasts as secondary.

## Interpretation checks before scoring

- Require average neutral ranking credit in **each** reliability arm, pooling both training sentences, to lie between 60% and 95% inclusive. This pragmatic screen leaves room above chance and below a ceiling. Keep all cases and fits even on failure.
- For each pair take the midpoint of its two scores. Compare naming the claimed method versus naming its rival. Average over frames and training sentences. Require the change from 50% to 90% to have positive lower bounds in both intervals to say that the learned cue response transferred.
- If both checks pass, require both upper bounds of the primary contrast below zero to support a relative ranking loss. Also require lower absolute named ranking at 90% before describing an absolute loss. Call a change small on this panel only if both intervals lie within ±5 points, a descriptive reference of about five net ranking errors per 105 datasets. Do not claim equivalence from overlapping zero.
- Report true-minus-false score separation in nats and changes in false approvals and true rejections with the same averaging. Compression can preserve rank and arise from scale changes. An unchanged rank cannot establish unchanged sensitivity. Distinguish threshold behavior from discrimination. Report ties and off-choice top tokens. A fixed run or a majority of runs often gives the right answer, so avoid any claim of computing means or deferring to the writer.
- If a check fails or the evidence is inconclusive, stop after the same report. No retesting with a selected subset or changed prompt. Preserve the original held-out endpoint and previous negative comparisons.

## Compute

One scoring-only L40S pass on the archived Qwen3-8B BF16 model with thinking off, all final adapters and no automated retry. Previous performance suggests roughly six minutes of scoring and model loads plus startup. Worker timeout 35 minutes. Verify live rates, credits, the existing spend limit and absence of active jobs before dispatch. Archive the plan, sources, input tokens and output receipts. Reconcile the raw records with independent calculations from compact paired margins.
