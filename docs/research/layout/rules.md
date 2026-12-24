# When the unrequested result changes

**Exploratory analysis of the same 18,432 saved judgments.** Swapping only which method wins the benchmark the claim **does not ask about** changed Qwen's verdict on **891 of 3,072 pairs** and Gemma's on **1,222 of 3,072**. The requested benchmark, both its values, the claim, introduction and display positions were fixed. We chose this analysis after seeing the [layout results](results.md) and wrote the predictions [before computing these contrasts](../log.md#2026-12-24--which-column-does-the-forced-verdict-follow). No new samples, training or model calls.

[Replay](README.md) · [Paired counts](results/edits.csv) · [Pattern counts](results/patterns.csv) · [Estimates and intervals](results/rule_effects.csv) · [Code](../../../scripts/layout_rules.py)

## Which changes matter?

If the claim is about X, exchanging the A and B values under X reverses the correct verdict. Exchanging the two values under Y preserves it. We applied both checks with the other winner fixed. The first two columns below each have 3,072 pairs per checkpoint. A change in either direction counts. The last two columns each have 1,536 pairs. They count new errors after changing the irrelevant winner in a specified direction.

| Checkpoint | Verdict changed when requested winner changed [95%] | Verdict changed when irrelevant winner changed [95%] | New false approvals | True approvals lost |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-8B | 65.59% [64.23, 66.93] | 29.00% [27.90, 30.11] | 373 (24.28%) | 517 (33.66%) |
| Gemma 2 9B IT | 57.62% [55.50, 59.73] | 39.78% [37.89, 41.73] | 848 (55.21%) | 371 (24.15%) |
| Llama 3.1 8B Instruct | 10.77% [9.96, 11.59] | 4.33% [3.68, 5.01] | 3 (0.20%) | 120 (7.81%) |

- For **false claims**, start with both columns favoring the rival. Change just the irrelevant benchmark to favor the claimed method. Count NO becoming YES.
- For **true claims**, start with both columns favoring the claimed method. Change just the irrelevant benchmark to favor the rival. Count YES becoming NO.
- Opposite-direction changes on these irrelevant edits account for another one, three and ten decisions, respectively. Percentages use all eligible pairs, including those already wrong. When the requested winner changed, zero, zero and one verdicts respectively moved the wrong way.
- Llama failed the prior agreement control. Its low change rates coexist with persistent rejection even when the correct answer changes.

These comparisons involve a move between agreement and conflict. The model could respond to the other winner, to conflict itself or to related features of the numbers. The result measures sensitivity to an edit with the requested evidence fixed. It cannot establish attention to a particular cell.

## Does one physical column explain the ranking pattern?

The high first-left and second-right ranks suggested a possible rule. Follow the left column if the claimed method appears first, the right if it appears second. Call this the diagonal rule. The opposite rule follows the other column. Each ignores the requested benchmark. Either rule can be distinguished from following the request by testing both header assignments and all four combinations of winners while keeping the physical number pairs, row order and introduction fixed.

Each of the 768 groups per checkpoint now has **eight** decisions. These groups differ from the four-layout groups in the prospective test. A rule matches only if it predicts every decision. The categories below are mutually exclusive.

| Exact behavior across eight prompts | Qwen | Gemma | Llama |
| --- | ---: | ---: | ---: |
| Follow requested benchmark | 63 | 17 | 0 |
| Follow irrelevant benchmark | 0 | 0 | 0 |
| Follow fixed diagonal column | 115 | 74 | 0 |
| Follow fixed opposite column | 61 | 108 | 0 |
| Require both wins | 20 | 15 | 0 |
| Accept either win | 4 | 128 | 0 |
| Always reject | 0 | 0 | 538 |
| Always approve | 0 | 1 | 0 |
| All other patterns | 505 | 425 | 230 |

We predicted more diagonal than opposite matches for Qwen and Gemma. The difference was **+7.03 points [3.91, 10.03]** for Qwen and **−4.43 [−7.42, −1.30]** for Gemma. Even combining the two fixed-column rules covers less than a quarter of each model's groups. The strict all-eight criterion is sensitive to a single error. It measures consistency on these particular inputs. It cannot show that the model sometimes internally selects one rule or another.

## Reading the contrasts

Every layout and introduction stays in its original numerical family. The descriptive intervals use the [same paired stratified draws](plan.md) over 64 families. No independent replication or multiplicity correction. The complete tables include the two positions of the requested column relative to the claimed row. For Qwen, moving from the diagonal to the opposite position changed the irrelevant-edit flip rate by +6.32 points [3.91, 8.72]. For Gemma it changed by −1.69 [−4.23, 0.85]. The corresponding changes in the rate of losing a true approval were +27.99 and +8.20 points.

One tempting contrast repeats information already in the accuracy. Let y(i,j) be the binary approval when the claimed method wins the requested benchmark if i=1 and the other benchmark if j=1. For each column, average the **signed** change in approval as its winner switches from rival to claimant over both settings of the other column. Subtracting the two effects cancels the two agreement verdicts and leaves y(1,0) − y(0,1), exactly twice conflict accuracy minus one. The code checks this identity for every square. The directional counts and eight-decision patterns retain information lost in that subtraction.
