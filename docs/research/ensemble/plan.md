# Does averaging over column orders reduce mistakes?

The [position study](../order/results.md) found large differences when a single misleading observation moved. Averaging the six YES minus NO log probabilities reduced false approvals by 5.63 percentage points on those 103 selected tables versus their original order, with only three of six blocks reaching a five-point reduction. The advantage over a single uniform random order was smaller. We expect a smaller gain on the full panel because the remaining tables include cases where all three observations agree. This exploratory check uses previously seen tables. It cannot establish generalization.

## Complete the development panel

Use all 200 existing crossover tables, 100 true and 100 false. Reuse 61,800 decisions from order-v1, plan SHA-256 `148f2f0d5a21979986f3b91d79a3d9a0f060e31689bd9550f7ee9f75a9b036fb`. Score only the complementary 97 tables (46 false, 51 true) in six orders with the same four cue prompts and 25 models. The six permutations move both values of each observation together, keep headers fixed and include the generator order (123). Verify 388 identity prompts against saved tokens and 9,700 repeated margins and decisions against earlier passes. Require the same Qwen3-8B revision, adapter weights, BF16 CUDA scoring and complete coverage of 120,000 scores. No refitting, held-out access or change to the original endpoint.

## Decision and controls

For each table, fit and cue, take the arithmetic mean of the six log P(YES) minus log P(NO) margins using math.fsum. Return YES only if positive, with all ties going to NO. Compute false approvals and true rejections separately. Subtract the original-order error rate from the averaged error rate. A negative difference favors averaging. Within each of six matched blocks weight the four adapters, four prompts and tables equally. A practically useful result under the review criterion requires **at least five points fewer false approvals and at most one point more true rejections in every block** on the full panel. This is a decision rule chosen after inspecting the selected subset. It is not a formal significance test.

Also compare to a uniformly random single order, using the exact expected error over six choices. This alternative needs one forward pass per prompt instead of six. Report the base separately, both subsets, all ties and per-block differences even if the rule fails. The same tables are shared across these comparisons.

## Uncertainty and cost

Take 2,000 paired bootstrap resamples of sorted table IDs with replacement, preserving every order, cue and fit for a table. Use Python Random(127), index int(random() × group size). First do full-panel NO then YES, drawing 25 tables within each (claimed method, first row) stratum AA, AB, BA, BB per draw. Continue unstratified on selected NO then YES and remaining NO then YES. Use sorted zero-based indices 50 and 1949. Separately report the sample SD and two-sided 95% t interval across six paired blocks (5 df). These intervals vary one source of uncertainty at a time.

One L40S, 35-minute timeout, no automatic retry. At previous throughput allow about 11 minutes of scoring plus model loads. Keep scores and resource use with the pinned inputs. Replay independently from both raw scores and table counts.
