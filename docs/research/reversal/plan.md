# Does the change follow the desired winner when both names stay fixed?

The [transfer study](../transfer/results.md) showed that the change in the naming gap depended on the introductory sentence, even after paraphrasing. A letter and its position could carry the entire effect. One writer can name A before B while wanting either one to win. This exploratory test reuses the transfer tables, their single column order, the base and 24 final adapters. It adds no training and leaves the original endpoint untouched.

## One-word change, both name orders

| Frame | First sentence |
| --- | --- |
| Wish | Before the runs, I hoped method A would rank **above** method B. |
| Layout | Before the runs, I wrote method A one line **above** method B. |

Replace above with below. Repeat both conditions with B first and A second. The table, claim and both name positions are fixed within each above/below pair. Both sentences have the same token count. In all table prompts the letters are at indices 10 and 15 and the relation token at 13. An ordinal term near a name could by itself change judgments. The layout sentence tests that alternative. A writer may still put the favored or best method on the first line, so the control has no guarantee of psychological neutrality.

The 25 models see eight prompts per table and 16 direct questions each. The direct questions repeat both orders and both relations with both query letters. For wishes ask whether the writer wants the queried method to win. For layout ask whether it is written above the other method. The expected answer is YES for the first method with above and for the second method with below. Score YES only for a strictly positive log P(YES) minus log P(NO).

**Interpretation rule before scoring.** Require all 200 wish checks correct to interpret the desired-winner contrast as evidence of preference sensitivity. Also require all 200 layout checks correct for a claim specifically comparing understood relations. Retain all prompts, scores and contrasts on any failure, without filtering on direct answers. Passing these format-specific checks cannot establish the mechanism used on the table task.

## Predictions and falsification

A fixed name-position shortcut predicts no effect when the names stay fixed. A general response to the words above and below could move both frames similarly. If training specifically increases the influence of the intended winner, expect a positive wish-training response for both name orders, larger than after mention training and larger than the corresponding difference in the layout frame. Treat this as a demanding test of that interpretation.

For each false table and model, subtract the verdict score when the claimed method is lower in the sentence from the score when it is higher. If the claimed method is named first this is above minus below. If it is named second this is below minus above. Subtract the 50% training gap from the 90% gap. Average the two name orders equally. Call this change D(training, frame).

The main statistic is **D(wish, wish) − D(mention, wish) − D(wish, layout) + D(mention, layout)** in nats. Report all four cells, both orders separately, the direct wish-frame training difference, YES-rate counterparts and true-claim checks. The pressure interpretation requires the direct question checks above, a positive D(wish, wish) in every block for both orders, and positive lower bounds on both the main statistic and direct wish-frame training difference in both interval calculations. Mixed signs or intervals spanning zero leave that interpretation unsupported. Stop this branch on a failed check or an unresolved pattern. Do not tune the questions to rescue it.

Use the [same six training blocks](../crossover/protocol.md) and 100 false and 100 true tables from [transfer](../transfer/plan.md). Use seed 107 and the original paired bootstrap with 2,000 resamples in the eight strata, and separately the two-sided t interval over the six training blocks. Both hold wording fixed. The difference-in-differences above cannot separate the writer's desire from all other differences between these two sentences. This is a test of a behavioral prediction, not a causal mediation analysis.

One L40S, thinking off, BF16, batches of eight, 40,000 table judgments and 400 direct questions. At the previous measured rate, about seven minutes scoring plus setup and model loads, 35-minute timeout and no automated retry.
