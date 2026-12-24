# Does moving the same evidence change a verdict?

**Prospective development replication, 24 December 2026 UTC.** The [selection pilot](../selection/results.md) suggested poor ranking when the claimed method appeared first and won on the right. Different families had different row positions there. This comparison uses **all four layouts of each labeled table**. The unadapted checkpoints are Qwen3-8B, Gemma 2 9B IT and Llama 3.1 8B Instruct. The latter two are Unsloth distributions. [Model identities](models.json). This tests a possible pre-existing failure across checkpoints. Replication of the training effect would require separate matched training.

## Intervention

Use Python 3.12 Random(840282). Shuffle 16 copies of the four claimed-letter × target-benchmark combinations in product order. For each family sample four different integers from 55 to 95 inclusive. Reject a four-value set used by any earlier family in this study or by the 32-family pilot. Sort the first two numbers and the last two separately. Independently assign each pair's high value to method A or B. Include all three pilot introductions with equal weight. Hold the target, claim and method names fixed within each paired comparison.

- **Row exchange** moves each method name with its two values. **Column exchange** moves each benchmark name with both values. Both preserve the correct answer. Count a failure when the forced verdict changes. Measure each edge once. Within a group of four layouts, also record whether any verdict differs.
- **Header exchange** changes which numerical pair belongs to each benchmark while keeping the numerical grid fixed. Truth reverses when different methods win the columns. When one method wins both columns, truth stays fixed. Analyze this agreement condition separately.
- Score all 64 families × three introductions × four winner combinations × two assignments of numerical pairs to benchmarks × two row orders × two column orders = 6,144 prompts per model. Each fixed grid of winners and cue gives one batch of eight. Require template parity for both completions, identical token lengths within a model and audited edits. Score log P(YES) minus log P(NO) at the native chat boundary. Use YES only above zero. Report ties and top tokens outside the choices. Use BF16, no thinking for Qwen, no generation and no model tuning.

## Predictions and interpretation

For conflicts compare the true version's score against the false version in a header exchange. A higher score earns one point, a tie half. Within each model, define FL, FR, SL and SR as average credit for the claimed method appearing first (F) or second (S) and winning the left (L) or right (R) physical column. Each cell has 384 paired comparisons. The primary interaction is

    D = (FL − FR) − (SL − SR).

Predict D > 0 and FL > FR. A general tendency to score the left winner higher equally in both rows would cancel in D. Call the pilot direction reproduced in a checkpoint if both lower 95% bounds are above zero. Only describe a shared direction across all three if each meets both criteria. Report every estimate even on failure. A reversal challenges shared direction. An interval spanning zero leaves that checkpoint unresolved. This chosen conjunction tests a shared directional prediction. Separate descriptive intervals are not simultaneous confidence bands.

For actual harm, report verdict changes under row and column exchange, by conflict versus agreement, and the fraction of four-layout groups with any flip. Predict higher any-flip risk on conflicts. A rank effect alone cannot establish a verdict change. Count false approvals and true rejections at the same cutoff. If a model is near chance on agreements, interpret its results as task failure. Flag this when agreement accuracy is below 80%. Do not drop it or retry with another template.

Use NumPy default_rng(107) to draw indices with integers(16, size=(10000,4,16)), using sorted family IDs within each sorted claimant × target stratum. Share paired resamples across all versions and models. Use linear 2.5% and 97.5% quantiles. These intervals concern families under this generator conditional on the chosen models. Introductions, layouts and derived questions share data. Results cannot identify internal algorithms, a universal property of model families or a causal effect of fine-tuning. Never interpret one layout's high rank as proof of correct reasoning.

## Execution and stopping

Use one serial L40S, batch eight. Verify all model weights, inputs and token hashes against offline records. Fetch public pinned alternative checkpoints to ephemeral worker storage. Use the earlier Qwen volume read-only. Preserve the raw trials and separate receipts. No additional training, held-out data or new prompts after inspection. Stop for any integrity failure, budget or time limit. Only interpret after a complete independent replay. No automatic retries or expansion.
